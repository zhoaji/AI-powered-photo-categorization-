"""EXIF extraction, GPS sanitization, and screenshot heuristic rules."""

from __future__ import annotations

from datetime import datetime
import io
from pathlib import Path
import re
from typing import Any

import exifread
from PIL import Image

SCREENSHOT_NAME_RE = re.compile(
    r"(screenshot|screen_shot|screen-shot|截屏|截图|screenrecord|snipaste|微信截图|mmexport.*png)",
    re.IGNORECASE,
)


def _ratio_to_float(val: Any) -> float:
    if hasattr(val, "num") and hasattr(val, "den"):
        return float(val.num) / float(val.den) if val.den != 0 else 0.0
    return float(val)


def _dms_to_decimal(dms_values: Any, ref: str) -> float | None:
    try:
        vals = dms_values.values if hasattr(dms_values, "values") else dms_values
        if len(vals) < 3:
            return None
        deg = _ratio_to_float(vals[0])
        minutes = _ratio_to_float(vals[1])
        seconds = _ratio_to_float(vals[2])
        dec = deg + (minutes / 60.0) + (seconds / 3600.0)
        if ref.strip().upper() in ("S", "W"):
            dec = -dec
        return dec
    except Exception:
        return None


def _sanitize_gps(lat: float | None, lon: float | None) -> tuple[float | None, float | None]:
    if lat is None or lon is None:
        return None, None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None, None
    # Filter (0, 0) Null Island malformed camera GPS
    if abs(lat) < 1e-4 and abs(lon) < 1e-4:
        return None, None
    return round(lat, 6), round(lon, 6)


def _parse_exif_datetime(raw: str | None) -> str | None:
    if not raw:
        return None
    text = str(raw).strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(text[:19], fmt)
            return dt.isoformat(timespec="seconds")
        except ValueError:
            continue
    return None


def _extract_orientation_from_tags(tags: dict[str, Any]) -> int:
    ori_tag = tags.get("Image Orientation")
    if ori_tag is not None:
        vals = getattr(ori_tag, "values", None)
        if vals:
            try:
                v = int(vals[0])
                if 1 <= v <= 8:
                    return v
            except Exception:
                pass
    return 1


def extract_exif_metadata_from_bytes(
    raw_bytes: bytes,
    file_path: str | Path,
    mtime: float | None = None,
) -> dict[str, Any]:
    """Zero-disk-reread EXIF, orientation, sanitized GPS, and timestamp parser from in-memory file bytes."""
    path = Path(file_path)
    ext = path.suffix.lower()
    tags: dict[str, Any] = {}
    if raw_bytes:
        try:
            tags = exifread.process_file(io.BytesIO(raw_bytes), details=False)
        except Exception:
            tags = {}

    orientation = _extract_orientation_from_tags(tags)
    make = str(tags.get("Image Make", "")).strip()
    model = str(tags.get("Image Model", "")).strip()
    software = str(tags.get("Image Software", "")).strip()
    exposure = str(tags.get("EXIF ExposureTime", "")).strip()
    fnumber = str(tags.get("EXIF FNumber", "")).strip()
    iso = str(tags.get("EXIF ISOSpeedRatings", "")).strip()
    lens = str(tags.get("EXIF LensModel", "")).strip()

    dt_raw = (
        tags.get("EXIF DateTimeOriginal")
        or tags.get("EXIF DateTimeDigitized")
        or tags.get("Image DateTime")
    )
    taken_at = _parse_exif_datetime(str(dt_raw) if dt_raw else None)

    lat = None
    lon = None
    if "GPS GPSLatitude" in tags and "GPS GPSLongitude" in tags:
        lat_ref = str(tags.get("GPS GPSLatitudeRef", "N"))
        lon_ref = str(tags.get("GPS GPSLongitudeRef", "E"))
        lat = _dms_to_decimal(tags["GPS GPSLatitude"], lat_ref)
        lon = _dms_to_decimal(tags["GPS GPSLongitude"], lon_ref)

    # Fallback for HEIC/WebP/PNG where exifread might not parse ISO BMFF container EXIF directly
    if (
        raw_bytes
        and (not make and not model or orientation == 1)
        and ext in (".heic", ".heif", ".webp", ".png")
    ):
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                pil_exif = img.getexif()
                if pil_exif:
                    if orientation == 1:
                        ori_v = int(pil_exif.get(274, 1) or 1)
                        if 1 <= ori_v <= 8:
                            orientation = ori_v
                    make = make or str(pil_exif.get(271, "")).strip()
                    model = model or str(pil_exif.get(272, "")).strip()
                    software = software or str(pil_exif.get(305, "")).strip()
                    if not taken_at:
                        taken_at = _parse_exif_datetime(
                            str(pil_exif.get(36867) or pil_exif.get(306) or "")
                        )
        except Exception:
            pass

    lat, lon = _sanitize_gps(lat, lon)
    has_camera_exif = bool((make or model) or (exposure and (fnumber or iso)) or lens)
    user_comment = str(tags.get("EXIF UserComment", "")).strip()
    is_exif_marked_screenshot = (
        "screenshot" in user_comment.lower() or "screenshot" in software.lower()
    )
    if is_exif_marked_screenshot and not exposure:
        has_camera_exif = False

    if not taken_at:
        try:
            ts = mtime if mtime is not None else path.stat().st_mtime
            mtime_dt = datetime.fromtimestamp(ts)
            taken_at = mtime_dt.isoformat(timespec="seconds")
            time_source = "file_mtime"
        except Exception:
            time_source = "none"
    else:
        time_source = "exif"

    return {
        "orientation": orientation,
        "make": make,
        "model": model,
        "software": software,
        "exposure": exposure,
        "fnumber": fnumber,
        "iso": iso,
        "lens": lens,
        "user_comment": user_comment,
        "is_exif_marked_screenshot": is_exif_marked_screenshot,
        "has_camera_exif": has_camera_exif,
        "taken_at": taken_at,
        "time_source": time_source,
        "gps_lat": lat,
        "gps_lon": lon,
    }


def extract_exif_metadata(file_path: str | Path) -> dict[str, Any]:
    """Extract camera EXIF, orientation, sanitized GPS, and timestamp from JPEG/HEIC/TIFF/RAW/PNG."""
    path = Path(file_path)
    raw_bytes = b""
    mtime: float | None = None
    try:
        st = path.stat()
        mtime = st.st_mtime
        # Read first 2 MiB for standalone EXIF extraction if file is very large (e.g. 60MB RAW), else full bytes
        with path.open("rb") as f:
            raw_bytes = f.read(2 * 1024 * 1024) if st.st_size > 2 * 1024 * 1024 else f.read()
    except Exception:
        pass
    return extract_exif_metadata_from_bytes(raw_bytes, path, mtime=mtime)


def evaluate_screenshot_metadata_prior(
    *,
    filename: str,
    folder_hint: str,
    mime_type: str,
    width: int,
    height: int,
    has_camera_exif: bool,
    exif_dict: dict[str, Any],
    common_widths: list[int],
) -> dict[str, Any]:
    """Compute metadata-based screenshot prior score in [0, 1] without misclassifying WeChat photos."""
    reasons: list[str] = []

    if exif_dict.get("is_exif_marked_screenshot"):
        return {
            "prior_score": 0.96,
            "hard_match": True,
            "reasons": ["exif_marked_screenshot"],
        }

    if has_camera_exif:
        return {
            "prior_score": 0.02,
            "hard_match": False,
            "reasons": ["has_real_camera_exif"],
        }

    score = 0.0
    if SCREENSHOT_NAME_RE.search(filename) or SCREENSHOT_NAME_RE.search(folder_hint):
        score += 0.78
        reasons.append("filename_or_folder_matches_screenshot")

    is_png = "png" in (mime_type or "").lower() or filename.lower().endswith(".png")
    if is_png:
        score += 0.30
        reasons.append("png_without_camera_exif")

    short_side = min(width, height)
    long_side = max(width, height)
    ratio = long_side / max(1, short_side)

    # Exact mobile screen dimensions (e.g. 1179x2556, 1080x2400, 1290x2796)
    hit_width = any(abs(short_side - w) <= 2 for w in common_widths)
    if hit_width and (1.72 <= ratio <= 2.35):
        score += 0.32
        reasons.append(f"exact_mobile_screen_resolution({width}x{height})")
    elif hit_width and ratio > 2.35 and height > width:
        # Classic vertical mobile stitched long screenshot!
        score += 0.65
        reasons.append(f"vertical_long_screenshot_geometry({width}x{height},ratio={ratio:.2f})")
    elif ratio > 2.8 and height > width:
        score += 0.45
        reasons.append(f"extreme_vertical_aspect_ratio({ratio:.2f})")

    # Note: A normal WeChat-saved JPG photo (e.g. 1080x1440 4:3 or 1280x960) with no EXIF
    # gets score = 0.0 here! It will NOT be falsely flagged as a screenshot unless visual UI + OCR confirm!
    score = min(0.98, score)
    return {
        "prior_score": round(score, 4),
        "hard_match": score >= 0.85,
        "reasons": reasons,
    }
