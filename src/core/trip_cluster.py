"""Pass 1 Multi-Home spatiotemporal clustering & Trip Session segmentation for Travel Photos."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from typing import Any


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts[:19])
    except ValueError:
        return None


def compute_homes_and_trips(
    photos_meta: list[dict[str, Any]], travel_cfg: dict[str, Any]
) -> dict[str, Any]:
    """
    Identify multiple Resident Locations (homes/workplaces/hometowns) via cross-month/day grid density,
    segment away-from-home sequences into Trip Sessions, and propagate ONLY to camera-EXIF photos
    inside each trip window (never infecting same-day home screenshots!).
    """
    grid_km = float(travel_cfg.get("grid_size_km", 15.0))
    min_months = int(travel_cfg.get("min_distinct_months_for_home", 2))
    min_days = int(travel_cfg.get("min_distinct_days_for_home", 6))
    min_travel_km = float(travel_cfg.get("min_travel_distance_km", 60.0))
    max_gap_hours = float(travel_cfg.get("trip_session_max_gap_hours", 36.0))

    # 1 degree latitude ~ 111 km
    lat_step = max(0.05, grid_km / 111.0)
    lon_step = max(0.05, grid_km / 95.0)

    grid_months: dict[tuple[int, int], set[str]] = defaultdict(set)
    grid_days: dict[tuple[int, int], set[str]] = defaultdict(set)
    grid_coords: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)

    for p in photos_meta:
        lat = p.get("gps_lat")
        lon = p.get("gps_lon")
        if lat is None or lon is None:
            continue
        dt = _parse_iso(p.get("taken_at"))
        cell = (int(round(lat / lat_step)), int(round(lon / lon_step)))
        grid_coords[cell].append((float(lat), float(lon)))
        if dt:
            grid_months[cell].add(dt.strftime("%Y-%m"))
            grid_days[cell].add(dt.strftime("%Y-%m-%d"))

    homes: list[dict[str, Any]] = []
    for manual in travel_cfg.get("manual_home_locations", []):
        homes.append(
            {
                "name": manual.get("name", "manual_home"),
                "lat": float(manual["lat"]),
                "lon": float(manual["lon"]),
                "radius_km": float(manual.get("radius_km", min_travel_km)),
                "source": "manual",
            }
        )

    for cell, coords in grid_coords.items():
        n_months = len(grid_months[cell])
        n_days = len(grid_days[cell])
        if n_months >= min_months or n_days >= min_days:
            avg_lat = sum(c[0] for c in coords) / len(coords)
            avg_lon = sum(c[1] for c in coords) / len(coords)
            homes.append(
                {
                    "name": f"auto_home_{cell[0]}_{cell[1]}",
                    "lat": round(avg_lat, 5),
                    "lon": round(avg_lon, 5),
                    "radius_km": min_travel_km,
                    "distinct_months": n_months,
                    "distinct_days": n_days,
                    "photo_count": len(coords),
                    "source": "auto_multi_home",
                }
            )

    # Fallback when small test library has GPS photos across fewer than min_months, pick dominant cluster if >=5 photos & >=3 days
    if not homes and grid_coords:
        top_cell = max(grid_coords.keys(), key=lambda c: (len(grid_days[c]), len(grid_coords[c])))
        if len(grid_days[top_cell]) >= 3:
            coords = grid_coords[top_cell]
            homes.append(
                {
                    "name": "auto_primary_home",
                    "lat": round(sum(c[0] for c in coords) / len(coords), 5),
                    "lon": round(sum(c[1] for c in coords) / len(coords), 5),
                    "radius_km": min_travel_km,
                    "distinct_months": len(grid_months[top_cell]),
                    "distinct_days": len(grid_days[top_cell]),
                    "photo_count": len(coords),
                    "source": "auto_fallback_dominant",
                }
            )

    if not homes:
        return {"homes": [], "trips": [], "photo_to_trip": {}}

    def min_dist_to_homes(lat: float, lon: float) -> tuple[float, bool]:
        best_dist = float("inf")
        is_away = True
        for h in homes:
            d = haversine_km(lat, lon, h["lat"], h["lon"])
            if d < best_dist:
                best_dist = d
            if d <= float(h.get("radius_km", min_travel_km)):
                is_away = False
        return best_dist, is_away

    # Sort GPS-valid photos chronologically to segment Trip Sessions
    timed_gps_photos: list[tuple[datetime, dict[str, Any], float, bool]] = []
    untimed_away_photos: list[tuple[dict[str, Any], float]] = []
    for p in photos_meta:
        lat, lon = p.get("gps_lat"), p.get("gps_lon")
        if lat is None or lon is None:
            continue
        dist, is_away = min_dist_to_homes(float(lat), float(lon))
        exif_obj = {}
        if p.get("exif_json"):
            try:
                exif_obj = json.loads(p["exif_json"])
            except Exception:
                exif_obj = {}
        dt = _parse_iso(p.get("taken_at")) if exif_obj.get("time_source") != "none" else None
        if dt is not None:
            timed_gps_photos.append((dt, p, dist, is_away))
        elif is_away:
            untimed_away_photos.append((p, dist))

    timed_gps_photos.sort(key=lambda x: x[0])

    raw_sessions: list[list[tuple[datetime, dict[str, Any], float]]] = []
    cur_session: list[tuple[datetime, dict[str, Any], float]] = []

    for dt, p, dist, is_away in timed_gps_photos:
        if not is_away:
            # Returned to a Resident Location -> strictly close any open Trip Session!
            if cur_session:
                raw_sessions.append(cur_session)
                cur_session = []
            continue

        if not cur_session:
            cur_session = [(dt, p, dist)]
        else:
            prev_dt = cur_session[-1][0]
            prev_p = cur_session[-1][1]
            gap_h = (dt - prev_dt).total_seconds() / 3600.0
            same_dest = (
                haversine_km(
                    float(prev_p["gps_lat"]),
                    float(prev_p["gps_lon"]),
                    float(p["gps_lat"]),
                    float(p["gps_lon"]),
                )
                <= 120.0
            )
            effective_max_gap = max(max_gap_hours, 96.0) if same_dest else max_gap_hours
            if gap_h <= effective_max_gap:
                cur_session.append((dt, p, dist))
            else:
                raw_sessions.append(cur_session)
                cur_session = [(dt, p, dist)]

    if cur_session:
        raw_sessions.append(cur_session)

    trips: list[dict[str, Any]] = []
    photo_to_trip: dict[str, str] = {}
    session_windows: list[tuple[datetime, datetime, str]] = []

    for sess in raw_sessions:
        start_dt = sess[0][0]
        end_dt = sess[-1][0]
        avg_lat = sum(float(item[1]["gps_lat"]) for item in sess) / len(sess)
        avg_lon = sum(float(item[1]["gps_lon"]) for item in sess) / len(sess)
        max_dist = max(item[2] for item in sess)
        raw_key = f"{start_dt.isoformat()}_{avg_lat:.2f}_{avg_lon:.2f}"
        trip_id = "trip_" + hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]

        for _, p, _ in sess:
            photo_to_trip[p["photo_id"]] = trip_id

        trips.append(
            {
                "trip_id": trip_id,
                "start_at": start_dt.isoformat(timespec="seconds"),
                "end_at": end_dt.isoformat(timespec="seconds"),
                "center_lat": round(avg_lat, 5),
                "center_lon": round(avg_lon, 5),
                "dist_from_home_km": round(max_dist, 1),
                "photo_count": len(sess),
            }
        )
        session_windows.append((start_dt, end_dt, trip_id))

    # Propagate trip_id ONLY to non-GPS camera photos (has_camera_exif == 1) strictly inside [start_dt, end_dt]!
    # Screenshots / non-camera downloads on the departure morning or during the trip are NEVER auto-infected!
    trip_counts = {t["trip_id"]: t["photo_count"] for t in trips}
    for p in photos_meta:
        pid = p["photo_id"]
        if pid in photo_to_trip:
            continue
        if p.get("gps_lat") is not None and p.get("gps_lon") is not None:
            continue
        if not int(p.get("has_camera_exif") or 0):
            continue
        exif_obj = {}
        if p.get("exif_json"):
            try:
                exif_obj = json.loads(p["exif_json"])
            except Exception:
                exif_obj = {}
        if exif_obj.get("time_source") != "exif":
            continue
        dt = _parse_iso(p.get("taken_at"))
        if dt is None:
            continue
        for s_dt, e_dt, tid in session_windows:
            if s_dt <= dt <= e_dt:
                photo_to_trip[pid] = tid
                trip_counts[tid] = trip_counts.get(tid, 0) + 1
                break

    for p, dist in untimed_away_photos:
        tid = f"trip_gps_{p['photo_id'][:8]}"
        photo_to_trip[p["photo_id"]] = tid
        trips.append(
            {
                "trip_id": tid,
                "start_at": p.get("taken_at") or "",
                "end_at": p.get("taken_at") or "",
                "center_lat": float(p["gps_lat"]),
                "center_lon": float(p["gps_lon"]),
                "dist_from_home_km": round(dist, 1),
                "photo_count": 1,
            }
        )

    for t in trips:
        if t["trip_id"] in trip_counts:
            t["photo_count"] = trip_counts[t["trip_id"]]

    return {
        "homes": homes,
        "trips": trips,
        "photo_to_trip": photo_to_trip,
    }
