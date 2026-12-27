"""Two-Stage Hybrid Duplicate Photo Detection & 3-Strategy Resolution Engine.

Detects:
1. Exact Byte-Identical Duplicates (`exact_files`):
   Multiple active disk files sharing the exact same BLAKE3 content hash (`photo_id`).
2. Perceptual & Near-Identical Visual Duplicates (`visual_similar`):
   Combines mean-centered SigLIP 2 embedding cosine similarity (semantic pre-filter) with
   16x16 spatial RGB structural correlation + 64-bit perceptual dHash on cached thumbnails.
   Accurately catches re-saved/compressed/WeChat-forwarded copies and 1-second burst duplicates
   while rejecting unrelated same-category photos.

Provides 3 Merge / Cleanup Resolution Strategies:
- `smart_merge_trash` (Mode 1 - Recommended):
  Merges all tags, GPS/location, and timestamps onto the chosen primary photo, and moves
  redundant photos to the Recycle Bin (or unlinks redundant same-hash paths). 100% non-destructive on disk.
- `unlink_library_only` (Mode 2):
  Merges metadata onto the primary photo and hides/unlinks redundant entries from the library
  (`is_ignored = 1`) without cluttering the Recycle Bin or modifying disk files.
- `delete_disk_duplicates` (Mode 3):
  Merges metadata onto the primary photo and permanently deletes redundant duplicate files on disk
  to reclaim storage space (with strict keep-path protection).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.core.db import PhotoDatabase, classify_format_group, utc_now_iso
from src.core.scanner import compute_blake3, is_unscanned_photo_id
from src.core.vector_store import VectorStore

# Lightweight in-memory LRU cache: (thumb_path, mtime_ns) -> (rgb16_raw, rgb16_zero_mean_unit, is_flat, dhash_bool64)
_THUMB_SIG_CACHE: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, bool, np.ndarray]] = {}


def _get_thumbnail_perceptual_sig(path_str: str) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray] | None:
    if not path_str or not os.path.isfile(path_str):
        return None
    try:
        st = os.stat(path_str)
        key = (path_str, int(st.st_mtime_ns))
        cached = _THUMB_SIG_CACHE.get(key)
        if cached is not None:
            return cached

        with Image.open(path_str) as im:
            rgb = im.convert("RGB")
            rgb16 = np.asarray(rgb.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
            centered = rgb16 - float(rgb16.mean())
            norm = float(np.linalg.norm(centered))
            is_flat = norm < 1e-3
            unit = centered / max(norm, 1e-6)

            gray9 = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.float32)
            dhash = (gray9[:, 1:] > gray9[:, :-1]).reshape(-1)

        res = (rgb16, unit, is_flat, dhash)
        if len(_THUMB_SIG_CACHE) > 4096:
            _THUMB_SIG_CACHE.clear()
        _THUMB_SIG_CACHE[key] = res
        return res
    except Exception:
        return None


def _compare_perceptual_sigs(
    sig1: tuple[np.ndarray, np.ndarray, bool, np.ndarray] | None,
    sig2: tuple[np.ndarray, np.ndarray, bool, np.ndarray] | None,
) -> tuple[float, float]:
    """Return (spatial_similarity in [-1, 1], dhash_similarity in [0, 1])."""
    if sig1 is None or sig2 is None:
        return 0.0, 0.0
    raw1, unit1, flat1, dh1 = sig1
    raw2, unit2, flat2, dh2 = sig2
    if flat1 and flat2:
        # Handle uniform solid-color images cleanly (e.g. blank screenshots or unit test fixtures)
        l1_sim = max(0.0, 1.0 - float(np.mean(np.abs(raw1 - raw2))) / 32.0)
        return l1_sim, l1_sim
    if flat1 or flat2:
        return 0.0, 0.0
    sp_ncc = float(unit1 @ unit2)
    dh_sim = 1.0 - float(np.count_nonzero(dh1 != dh2)) / 64.0
    return sp_ncc, dh_sim


def _quality_score(item: dict[str, Any]) -> float:
    pixels = float((item.get("width") or 0) * (item.get("height") or 0))
    fsize = float(item.get("file_size") or 0)
    fmt = item.get("format_group", "standard")
    fmt_bonus = {"raw": 1.30, "live": 1.22, "heic": 1.12, "standard": 1.0}.get(fmt, 1.0)
    meta_bonus = 1.0
    if item.get("has_camera_exif"):
        meta_bonus += 0.14
    if item.get("has_gps"):
        meta_bonus += 0.12
    if item.get("tag_names"):
        meta_bonus += min(0.08, 0.02 * len(item["tag_names"]))
    # Primary weight on pixel resolution + metadata completeness + file size tie-breaker
    base = max(pixels, 100_000.0) * fmt_bonus * meta_bonus + (fsize * 0.05)
    return round(base, 2)


def _promote_size_colliding_unscanned_files(
    db: PhotoDatabase,
    max_files: int = 64,
    max_budget_sec: float = 0.28,
) -> int:
    """
    Time-bounded fast content hashing ONLY for local `_unscanned_` files that share an identical byte `file_size > 0`
    with another active file in the library. Strictly capped at `max_budget_sec` / `max_files` (and skips `/gvfs`
    network shares) so opening Duplicate Cleanup never stalls SQLite or Uvicorn on huge unscanned directories!
    """
    t0 = time.monotonic()
    conn = db._get_conn()
    rows = conn.execute(
        """
        SELECT pf.file_id, pf.photo_id, pf.file_path, pf.file_size, pf.mtime,
               pf.folder_hint, pf.filename, pf.live_video_path
        FROM photo_files pf
        JOIN photos p ON p.photo_id = pf.photo_id
        WHERE pf.is_missing = 0
          AND COALESCE(pf.is_ignored, 0) = 0
          AND COALESCE(p.is_trashed, 0) = 0
          AND pf.file_size > 0
        """
    ).fetchall()

    by_size: dict[int, list[Any]] = {}
    for r in rows:
        by_size.setdefault(int(r["file_size"]), []).append(r)

    promoted = 0
    for _sz, bucket in by_size.items():
        if len(bucket) < 2:
            continue
        if (time.monotonic() - t0) >= max_budget_sec or promoted >= max_files:
            break
        if not any(is_unscanned_photo_id(r["photo_id"]) for r in bucket):
            continue
        for r in bucket:
            if (time.monotonic() - t0) >= max_budget_sec or promoted >= max_files:
                break
            old_pid = str(r["photo_id"])
            if not is_unscanned_photo_id(old_pid):
                continue
            raw_fp = str(r["file_path"] or "")
            if "/gvfs" in raw_fp:
                # Never read multi-MB files over SMB inside a quick UI GET request; user triggers Scan explicitly
                continue
            fpath = Path(raw_fp)
            if not fpath.is_file():
                continue
            try:
                real_pid = compute_blake3(fpath)
                db.promote_unscanned_photo(
                    old_photo_id=old_pid,
                    new_photo_id=real_pid,
                    file_path=str(fpath),
                    file_size=int(r["file_size"]),
                    mtime=float(r["mtime"]),
                    folder_hint=str(r["folder_hint"] or fpath.parent.name),
                    filename=str(r["filename"] or fpath.name),
                    live_video_path=r["live_video_path"],
                )
                promoted += 1
            except Exception:
                continue
    return promoted


def detect_duplicate_groups(
    db: PhotoDatabase,
    vectors: VectorStore,
    embedding_model_id: str,
    *,
    mode: str = "strict",  # "exact" | "strict" | "burst"
    thumbs_dir: Path | None = None,
    work_cache_dir: Path | None = None,
) -> dict[str, Any]:
    _promote_size_colliding_unscanned_files(db)

    conn = db._get_conn()
    thumbs_prefix = (str(thumbs_dir.resolve()) + "/") if thumbs_dir else ""
    work_prefix = (str(work_cache_dir.resolve()) + "/") if work_cache_dir else ""

    photo_rows = conn.execute(
        """
        SELECT p.photo_id, p.width, p.height, p.taken_at, p.gps_lat, p.gps_lon,
               p.has_camera_exif, p.thumb_path, p.work_img_path, p.status,
               loc.name AS loc_name
        FROM photos p
        LEFT JOIN locations loc ON loc.id = p.location_id
        WHERE COALESCE(p.is_trashed, 0) = 0
          AND EXISTS (
              SELECT 1 FROM photo_files pf
              WHERE pf.photo_id = p.photo_id AND pf.is_missing = 0 AND COALESCE(pf.is_ignored, 0) = 0
          )
        ORDER BY COALESCE(p.taken_at, p.updated_at) DESC
        """
    ).fetchall()

    unscanned_count = sum(1 for r in photo_rows if r["status"] not in ("indexed", "error"))
    ig_row = conn.execute("SELECT COUNT(*) AS cnt FROM photo_files WHERE COALESCE(is_ignored, 0) = 1").fetchone()
    ignored_files_count = int(ig_row["cnt"] or 0) if ig_row else 0

    file_rows = conn.execute(
        """
        SELECT file_id, photo_id, file_path, file_size, mtime, folder_hint, filename, live_video_path
        FROM photo_files
        WHERE is_missing = 0 AND COALESCE(is_ignored, 0) = 0
        ORDER BY file_id ASC
        """
    ).fetchall()

    files_by_pid: dict[str, list[dict[str, Any]]] = {}
    for fr in file_rows:
        files_by_pid.setdefault(fr["photo_id"], []).append(dict(fr))

    tag_rows = conn.execute(
        "SELECT photo_id, tag FROM photo_tags WHERE state = 'active' ORDER BY confidence DESC"
    ).fetchall()
    tags_by_pid: dict[str, list[str]] = {}
    for tr in tag_rows:
        tags_by_pid.setdefault(tr["photo_id"], []).append(tr["tag"])

    def _build_media_urls(pid: str, tp: str, wp: str) -> tuple[str, str]:
        t_url = (
            f"/media/thumbs/{tp[len(thumbs_prefix):]}"
            if thumbs_prefix and tp.startswith(thumbs_prefix) and os.path.isfile(tp)
            else f"/api/v1/photos/{pid}/thumbnail"
        )
        w_url = (
            f"/media/work/{wp[len(work_prefix):]}"
            if work_prefix and wp.startswith(work_prefix) and os.path.isfile(wp)
            else f"/api/v1/photos/{pid}/preview"
        )
        return t_url, w_url

    groups: list[dict[str, Any]] = []
    exact_group_cnt = 0
    similar_group_cnt = 0

    # ------------------------------------------------------------------
    # Stage 1: 100% Byte-Identical File Duplicates (same BLAKE3 photo_id, >=2 active files)
    # ------------------------------------------------------------------
    photos_by_id = {r["photo_id"]: r for r in photo_rows}
    for pid, p_files in files_by_pid.items():
        if len(p_files) < 2 or pid not in photos_by_id:
            continue
        pr = photos_by_id[pid]
        t_url, w_url = _build_media_urls(pid, pr["thumb_path"] or "", pr["work_img_path"] or "")
        t_names = tags_by_pid.get(pid, [])
        has_gps = pr["gps_lat"] is not None and pr["gps_lon"] is not None

        member_items: list[dict[str, Any]] = []
        for f in p_files:
            lv = f.get("live_video_path")
            is_live = bool(lv and os.path.isfile(lv))
            fmt_group, file_ext = classify_format_group(f["filename"] or "", is_live=is_live)
            item = {
                "item_key": f"file:{f['file_id']}",
                "photo_id": pid,
                "file_id": int(f["file_id"]),
                "file_name": f["filename"] or Path(f["file_path"]).name,
                "file_path": f["file_path"],
                "folder_hint": f["folder_hint"] or Path(f["file_path"]).parent.name,
                "file_size": int(f["file_size"] or 0),
                "width": int(pr["width"] or 0),
                "height": int(pr["height"] or 0),
                "format_group": fmt_group,
                "file_ext": file_ext.upper(),
                "is_live": is_live,
                "taken_at": pr["taken_at"] or "",
                "has_camera_exif": bool(pr["has_camera_exif"]),
                "has_gps": has_gps,
                "location_name": pr["loc_name"] or "",
                "tag_names": t_names,
                "thumbnail_url": t_url,
                "preview_url": w_url,
            }
            # Prefer shorter/cleaner path or Live-paired file as default keeper
            item["quality_score"] = _quality_score(item) - len(f["file_path"]) * 0.1
            member_items.append(item)

        member_items.sort(key=lambda x: (-x["quality_score"], x["file_id"]))
        for idx, it in enumerate(member_items):
            it["is_recommended"] = idx == 0

        reclaim = sum(it["file_size"] for it in member_items[1:])
        exact_group_cnt += 1
        groups.append(
            {
                "group_id": f"exact_{pid[:12]}",
                "group_kind": "exact_files",
                "badge_label": "完全相同文件 · 100% 字节一致",
                "similarity": 1.0,
                "recommended_keep_key": member_items[0]["item_key"],
                "reclaimable_bytes": reclaim,
                "items": member_items,
            }
        )

    # ------------------------------------------------------------------
    # Stage 2: Hybrid Semantic + Perceptual Visual Duplicates (across distinct photo_ids)
    # ------------------------------------------------------------------
    if mode != "exact" and len(photo_rows) >= 2:
        emb_map = vectors.get_all_embeddings(embedding_model_id)
        embedded_rows = [r for r in photo_rows if r["photo_id"] in emb_map]
        n_items = len(embedded_rows)

        if n_items >= 2:
            raw_mat = np.stack(
                [
                    np.asarray(emb_map[r["photo_id"]], dtype=np.float32)
                    / max(float(np.linalg.norm(emb_map[r["photo_id"]])), 1e-8)
                    for r in embedded_rows
                ],
                axis=0,
            )
            if n_items >= 6:
                mu = raw_mat.mean(axis=0, keepdims=True)
                centered = raw_mat - mu
                centered /= np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
            else:
                centered = raw_mat

            raw_sims = raw_mat @ raw_mat.T
            cen_sims = centered @ centered.T

            if mode == "burst":
                min_cen_prefilter = 0.84
                min_raw_prefilter = 0.955
                max_ar_diff = 0.14
                min_dhash = 0.76
                min_hybrid = 0.835
                min_sp_direct = 0.91
            else:  # "strict"
                min_cen_prefilter = 0.88
                min_raw_prefilter = 0.968
                max_ar_diff = 0.10
                min_dhash = 0.82
                min_hybrid = 0.895
                min_sp_direct = 0.94

            parent = list(range(n_items))
            pair_best_sim: dict[int, float] = {}

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a: int, b: int, score: float) -> None:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
                root = find(a)
                pair_best_sim[root] = max(score, pair_best_sim.get(ra, 0.0), pair_best_sim.get(rb, 0.0))

            local_sigs: dict[int, tuple[np.ndarray, np.ndarray, bool, np.ndarray] | None] = {}

            def get_sig(idx: int) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray] | None:
                if idx not in local_sigs:
                    tp = embedded_rows[idx]["thumb_path"] or embedded_rows[idx]["work_img_path"] or ""
                    local_sigs[idx] = _get_thumbnail_perceptual_sig(tp)
                return local_sigs[idx]

            # Fast upper-triangle scan using numpy vector mask
            cand_i, cand_j = np.where(
                np.triu((cen_sims >= min_cen_prefilter) | (raw_sims >= min_raw_prefilter), k=1)
            )
            for i_idx, j_idx in zip(cand_i.tolist(), cand_j.tolist()):
                r1 = embedded_rows[i_idx]
                r2 = embedded_rows[j_idx]
                ar1 = float(r1["width"] or 1) / max(float(r1["height"] or 1), 1.0)
                ar2 = float(r2["width"] or 1) / max(float(r2["height"] or 1), 1.0)
                if abs(ar1 - ar2) / max(ar1, ar2) > max_ar_diff:
                    continue

                sp_ncc, dh_sim = _compare_perceptual_sigs(get_sig(i_idx), get_sig(j_idx))
                if dh_sim < min_dhash and sp_ncc < min_sp_direct:
                    continue
                sem_val = max(float(cen_sims[i_idx, j_idx]), float(raw_sims[i_idx, j_idx]) * 0.98)
                hybrid = 0.35 * sem_val + 0.40 * sp_ncc + 0.25 * dh_sim
                if hybrid >= min_hybrid or (sp_ncc >= min_sp_direct and dh_sim >= min_dhash - 0.04):
                    union(i_idx, j_idx, min(0.999, hybrid))

            buckets: dict[int, list[int]] = {}
            for idx in range(n_items):
                buckets.setdefault(find(idx), []).append(idx)

            for root_idx, member_indices in buckets.items():
                if len(member_indices) < 2:
                    continue
                sim_val = round(float(pair_best_sim.get(root_idx, 0.92)), 4)
                member_items = []
                for m_idx in member_indices:
                    pr = embedded_rows[m_idx]
                    pid = pr["photo_id"]
                    p_files = files_by_pid.get(pid, [])
                    if not p_files:
                        continue
                    f0 = p_files[0]
                    total_fsize = sum(int(x.get("file_size") or 0) for x in p_files)
                    lv = next((x["live_video_path"] for x in p_files if x.get("live_video_path")), None)
                    is_live = bool(lv and os.path.isfile(lv))
                    fmt_group, file_ext = classify_format_group(f0["filename"] or "", is_live=is_live)
                    t_url, w_url = _build_media_urls(pid, pr["thumb_path"] or "", pr["work_img_path"] or "")
                    has_gps = pr["gps_lat"] is not None and pr["gps_lon"] is not None

                    item = {
                        "item_key": f"photo:{pid}",
                        "photo_id": pid,
                        "file_id": int(f0["file_id"]),
                        "file_name": f0["filename"] or Path(f0["file_path"]).name,
                        "file_path": f0["file_path"],
                        "all_file_paths": [x["file_path"] for x in p_files],
                        "folder_hint": f0["folder_hint"] or Path(f0["file_path"]).parent.name,
                        "file_size": total_fsize,
                        "width": int(pr["width"] or 0),
                        "height": int(pr["height"] or 0),
                        "format_group": fmt_group,
                        "file_ext": file_ext.upper(),
                        "is_live": is_live,
                        "taken_at": pr["taken_at"] or "",
                        "has_camera_exif": bool(pr["has_camera_exif"]),
                        "has_gps": has_gps,
                        "location_name": pr["loc_name"] or "",
                        "tag_names": tags_by_pid.get(pid, []),
                        "thumbnail_url": t_url,
                        "preview_url": w_url,
                    }
                    item["quality_score"] = _quality_score(item)
                    member_items.append(item)

                if len(member_items) < 2:
                    continue
                member_items.sort(key=lambda x: (-x["quality_score"], x["photo_id"]))
                for idx, it in enumerate(member_items):
                    it["is_recommended"] = idx == 0

                reclaim = sum(it["file_size"] for it in member_items[1:])
                similar_group_cnt += 1
                pct = round(sim_val * 100, 1)
                lbl = f"高度相似副本 · {pct}%" if sim_val >= 0.90 else f"连拍近似照片 · {pct}%"
                groups.append(
                    {
                        "group_id": f"sim_{member_items[0]['photo_id'][:12]}",
                        "group_kind": "visual_similar",
                        "badge_label": lbl,
                        "similarity": sim_val,
                        "recommended_keep_key": member_items[0]["item_key"],
                        "reclaimable_bytes": reclaim,
                        "items": member_items,
                    }
                )

    # Sort exact duplicates first, then highest similarity & largest space savings
    groups.sort(
        key=lambda g: (
            0 if g["group_kind"] == "exact_files" else 1,
            -g["similarity"],
            -g["reclaimable_bytes"],
        )
    )

    total_redundant = sum(len(g["items"]) - 1 for g in groups)
    total_reclaimable = sum(g["reclaimable_bytes"] for g in groups)

    return {
        "mode": mode,
        "total_groups": len(groups),
        "exact_groups": exact_group_cnt,
        "similar_groups": similar_group_cnt,
        "total_redundant_items": total_redundant,
        "reclaimable_bytes": total_reclaimable,
        "unscanned_count": unscanned_count,
        "ignored_files_count": ignored_files_count,
        "groups": groups,
    }


def _merge_donor_metadata_into_keeper(
    conn: Any,
    keep_pid: str,
    donor_pids: list[str],
    schema_version: str,
) -> int:
    """Union active tags, GPS/location, and timestamp from donor duplicate photos onto keep_pid."""
    clean_donors = [pid for pid in donor_pids if pid and pid != keep_pid]
    if not clean_donors:
        return 0

    now = utc_now_iso()
    merged_tags = 0
    keep_row = conn.execute(
        "SELECT taken_at, gps_lat, gps_lon, location_id, location_source, location_override FROM photos WHERE photo_id = ?",
        (keep_pid,),
    ).fetchone()
    if not keep_row:
        return 0

    existing_tags = {
        r["tag"]: r
        for r in conn.execute(
            "SELECT tag, state, confidence, is_user_override FROM photo_tags WHERE photo_id = ?",
            (keep_pid,),
        ).fetchall()
    }

    placeholders = ",".join("?" for _ in clean_donors)
    donor_tag_rows = conn.execute(
        f"""
        SELECT tag, confidence, source, is_user_override, evidence_json
        FROM photo_tags
        WHERE photo_id IN ({placeholders}) AND state = 'active'
        ORDER BY is_user_override DESC, confidence DESC
        """,
        clean_donors,
    ).fetchall()

    for dtr in donor_tag_rows:
        tg = dtr["tag"]
        cur_t = existing_tags.get(tg)
        if cur_t and cur_t["state"] == "rejected" and cur_t["is_user_override"]:
            continue
        if cur_t is None:
            conn.execute(
                """
                INSERT INTO photo_tags (
                    photo_id, tag, state, confidence, source, schema_version, is_user_override, evidence_json, updated_at
                ) VALUES (?, ?, 'active', ?, ?, ?, ?, ?, ?)
                """,
                (
                    keep_pid,
                    tg,
                    float(dtr["confidence"]),
                    dtr["source"],
                    schema_version,
                    int(dtr["is_user_override"]),
                    dtr["evidence_json"],
                    now,
                ),
            )
            existing_tags[tg] = {"tag": tg, "state": "active", "confidence": dtr["confidence"], "is_user_override": dtr["is_user_override"]}
            merged_tags += 1
        elif float(dtr["confidence"]) > float(cur_t["confidence"]) or (
            int(dtr["is_user_override"]) and not int(cur_t["is_user_override"])
        ):
            conn.execute(
                """
                UPDATE photo_tags
                SET state = 'active',
                    confidence = MAX(confidence, ?),
                    is_user_override = MAX(is_user_override, ?),
                    updated_at = ?
                WHERE photo_id = ? AND tag = ?
                """,
                (float(dtr["confidence"]), int(dtr["is_user_override"]), now, keep_pid, tg),
            )

    # Inherit GPS / location / taken_at if the kept photo lacks them (e.g. edited high-res export lacking EXIF)
    donor_meta_rows = conn.execute(
        f"""
        SELECT taken_at, gps_lat, gps_lon, location_id, location_source, location_override
        FROM photos WHERE photo_id IN ({placeholders})
        """,
        clean_donors,
    ).fetchall()

    new_taken = keep_row["taken_at"]
    new_lat = keep_row["gps_lat"]
    new_lon = keep_row["gps_lon"]
    new_loc_id = keep_row["location_id"]
    new_loc_src = keep_row["location_source"]
    new_loc_ov = keep_row["location_override"]

    for dmr in donor_meta_rows:
        if not new_taken and dmr["taken_at"]:
            new_taken = dmr["taken_at"]
        if (new_lat is None or new_lon is None) and dmr["gps_lat"] is not None and dmr["gps_lon"] is not None:
            new_lat = dmr["gps_lat"]
            new_lon = dmr["gps_lon"]
        if new_loc_id is None and dmr["location_id"] is not None:
            new_loc_id = dmr["location_id"]
            new_loc_src = dmr["location_source"]
            new_loc_ov = dmr["location_override"]

    if (
        new_taken != keep_row["taken_at"]
        or new_lat != keep_row["gps_lat"]
        or new_loc_id != keep_row["location_id"]
    ):
        conn.execute(
            """
            UPDATE photos
            SET taken_at = ?, gps_lat = ?, gps_lon = ?,
                location_id = ?, location_source = ?, location_override = ?, updated_at = ?
            WHERE photo_id = ?
            """,
            (new_taken, new_lat, new_lon, new_loc_id, new_loc_src, int(new_loc_ov or 0), now, keep_pid),
        )

    return merged_tags


def resolve_duplicate_groups(
    db: PhotoDatabase,
    groups_to_resolve: list[dict[str, Any]],
    *,
    strategy: str = "smart_merge_trash",  # "smart_merge_trash" | "unlink_library_only" | "delete_disk_duplicates"
    schema_version: str = "2.2.0",
) -> dict[str, Any]:
    if strategy not in ("smart_merge_trash", "unlink_library_only", "delete_disk_duplicates"):
        raise ValueError(f"Unsupported duplicate resolution strategy: {strategy}")

    now = utc_now_iso()
    resolved_groups = 0
    trashed_photos = 0
    unlinked_files = 0
    deleted_disk_files = 0
    failed_disk_files = 0
    freed_bytes = 0
    merged_tags_total = 0
    candidate_cache_paths: set[str] = set()

    with db.transaction() as conn:
        for grp in groups_to_resolve:
            keep_key = str(grp.get("keep_key") or "").strip()
            drop_keys = [
                str(k).strip()
                for k in (grp.get("drop_keys") or [])
                if str(k).strip() and str(k).strip() != keep_key
            ]
            if not keep_key or not drop_keys:
                continue

            # Case A: Exact byte-identical file group (keep_key = "file:<id>", drop_keys = ["file:<id>", ...])
            if keep_key.startswith("file:"):
                keep_fid = int(keep_key.split(":", 1)[1])
                drop_fids = [
                    int(k.split(":", 1)[1])
                    for k in drop_keys
                    if k.startswith("file:") and int(k.split(":", 1)[1]) != keep_fid
                ]
                if not drop_fids:
                    continue

                keep_frow = conn.execute(
                    "SELECT file_id, file_path, photo_id FROM photo_files WHERE file_id = ?",
                    (keep_fid,),
                ).fetchone()
                if not keep_frow:
                    continue
                keep_abs = os.path.abspath(keep_frow["file_path"])
                keep_pid = str(keep_frow["photo_id"])

                for dfid in drop_fids:
                    dfrow = conn.execute(
                        "SELECT file_id, file_path, file_size, live_video_path FROM photo_files WHERE file_id = ? AND COALESCE(is_ignored, 0) = 0",
                        (dfid,),
                    ).fetchone()
                    if not dfrow:
                        continue
                    d_abs = os.path.abspath(dfrow["file_path"])

                    if strategy == "smart_merge_trash":
                        # Split redundant file into its own `is_trashed = 1` photo record so it appears in Recycle Bin!
                        dup_pid = db.split_file_into_trashed_duplicate_tx(conn, keep_pid, dfid)
                        if dup_pid:
                            trashed_photos += 1
                    elif strategy == "unlink_library_only":
                        conn.execute(
                            "UPDATE photo_files SET is_missing = 1, is_ignored = 1 WHERE file_id = ?",
                            (dfid,),
                        )
                        unlinked_files += 1
                    elif strategy == "delete_disk_duplicates":
                        unlink_ok = True
                        if d_abs != keep_abs and os.path.exists(d_abs):
                            try:
                                sz = os.path.getsize(d_abs) if os.path.isfile(d_abs) else 0
                                os.unlink(d_abs)
                                deleted_disk_files += 1
                                freed_bytes += int(sz)
                            except OSError:
                                unlink_ok = False
                                failed_disk_files += 1
                        if unlink_ok:
                            lv_path = dfrow["live_video_path"]
                            if lv_path and os.path.isfile(lv_path):
                                shared_lv = conn.execute(
                                    "SELECT 1 FROM photo_files WHERE live_video_path = ? AND file_id != ? AND is_missing = 0 LIMIT 1",
                                    (lv_path, dfid),
                                ).fetchone()
                                if shared_lv is None:
                                    try:
                                        lv_sz = os.path.getsize(lv_path)
                                        os.unlink(lv_path)
                                        deleted_disk_files += 1
                                        freed_bytes += int(lv_sz)
                                    except OSError:
                                        pass
                            conn.execute("DELETE FROM photo_files WHERE file_id = ?", (dfid,))
                resolved_groups += 1

            # Case B: Visual / near-identical photo group (keep_key = "photo:<pid>", drop_keys = ["photo:<pid>", ...])
            elif keep_key.startswith("photo:"):
                keep_pid = keep_key.split(":", 1)[1]
                drop_pids = [
                    k.split(":", 1)[1]
                    for k in drop_keys
                    if k.startswith("photo:") and k.split(":", 1)[1] != keep_pid
                ]
                if not drop_pids:
                    continue

                # 1. Always merge tags, GPS, location, and timestamp onto the primary kept photo first!
                merged_tags_total += _merge_donor_metadata_into_keeper(conn, keep_pid, drop_pids, schema_version)

                keep_paths = {
                    os.path.abspath(r["file_path"])
                    for r in conn.execute("SELECT file_path FROM photo_files WHERE photo_id = ?", (keep_pid,)).fetchall()
                }

                placeholders = ",".join("?" for _ in drop_pids)
                if strategy == "smart_merge_trash":
                    cur = conn.execute(
                        f"UPDATE photos SET is_trashed = 1, updated_at = ? WHERE photo_id IN ({placeholders})",
                        [now, *drop_pids],
                    )
                    trashed_photos += int(cur.rowcount)
                    # If any dropped photo itself had multiple active exact-duplicate files, split extra files 1-to-1 into Recycle Bin
                    for dpid in drop_pids:
                        frows = conn.execute(
                            "SELECT file_id FROM photo_files WHERE photo_id = ? AND is_missing = 0 AND COALESCE(is_ignored, 0) = 0 ORDER BY file_id ASC",
                            (dpid,),
                        ).fetchall()
                        if len(frows) > 1:
                            for extra_fr in frows[1:]:
                                if db.split_file_into_trashed_duplicate_tx(conn, dpid, int(extra_fr["file_id"])):
                                    trashed_photos += 1
                elif strategy == "unlink_library_only":
                    conn.execute(
                        f"UPDATE photo_files SET is_missing = 1, is_ignored = 1 WHERE photo_id IN ({placeholders}) AND COALESCE(is_ignored, 0) = 0",
                        drop_pids,
                    )
                    conn.execute(
                        f"UPDATE photos SET is_trashed = 1, updated_at = ? WHERE photo_id IN ({placeholders})",
                        [now, *drop_pids],
                    )
                    unlinked_files += len(drop_pids)
                elif strategy == "delete_disk_duplicates":
                    p_cache_rows = conn.execute(
                        f"SELECT thumb_path, work_img_path, upper_img_path, mid_img_path FROM photos WHERE photo_id IN ({placeholders})",
                        drop_pids,
                    ).fetchall()
                    for pcr in p_cache_rows:
                        for c_col in ("thumb_path", "work_img_path", "upper_img_path", "mid_img_path"):
                            if pcr[c_col]:
                                candidate_cache_paths.add(str(pcr[c_col]))

                    d_frows = conn.execute(
                        f"SELECT file_id, photo_id, file_path, live_video_path FROM photo_files WHERE photo_id IN ({placeholders}) AND COALESCE(is_ignored, 0) = 0",
                        drop_pids,
                    ).fetchall()
                    target_fids = [int(r["file_id"]) for r in d_frows]
                    target_fid_ph = ",".join("?" for _ in target_fids) if target_fids else ""
                    deleted_fids: list[int] = []

                    for dfr in d_frows:
                        fid = int(dfr["file_id"])
                        raw_p = dfr["file_path"]
                        lv_p = dfr["live_video_path"]
                        primary_ok = True
                        if raw_p:
                            abs_p = os.path.abspath(raw_p)
                            if abs_p not in keep_paths and os.path.exists(abs_p):
                                try:
                                    sz = os.path.getsize(abs_p) if os.path.isfile(abs_p) else 0
                                    os.unlink(abs_p)
                                    deleted_disk_files += 1
                                    freed_bytes += int(sz)
                                except OSError:
                                    primary_ok = False
                                    failed_disk_files += 1
                        if primary_ok and lv_p and os.path.isfile(lv_p):
                            abs_lv = os.path.abspath(lv_p)
                            shared_lv = False
                            if target_fids:
                                sh_row = conn.execute(
                                    f"SELECT 1 FROM photo_files WHERE live_video_path = ? AND is_missing = 0 AND file_id NOT IN ({target_fid_ph}) LIMIT 1",
                                    [lv_p, *target_fids],
                                ).fetchone()
                                shared_lv = sh_row is not None
                            if abs_lv not in keep_paths and not shared_lv:
                                try:
                                    lv_sz = os.path.getsize(abs_lv)
                                    os.unlink(abs_lv)
                                    deleted_disk_files += 1
                                    freed_bytes += int(lv_sz)
                                except OSError:
                                    pass
                        if primary_ok:
                            deleted_fids.append(fid)

                    if deleted_fids:
                        df_ph = ",".join("?" for _ in deleted_fids)
                        conn.execute(f"DELETE FROM photo_files WHERE file_id IN ({df_ph})", deleted_fids)
                    db._cleanup_orphaned_library_records_tx(conn)
                resolved_groups += 1

    # Clean unshared NVMe cache files for Mode 3 permanently deleted photos
    if candidate_cache_paths:
        conn_check = db._get_conn()
        for c_path in candidate_cache_paths:
            if not os.path.isfile(c_path):
                continue
            still_used = conn_check.execute(
                "SELECT 1 FROM photos WHERE thumb_path = ? OR work_img_path = ? OR upper_img_path = ? OR mid_img_path = ? LIMIT 1",
                (c_path, c_path, c_path, c_path),
            ).fetchone()
            if still_used is None:
                try:
                    os.unlink(c_path)
                except OSError:
                    pass

    return {
        "strategy": strategy,
        "resolved_groups": resolved_groups,
        "merged_tags": merged_tags_total,
        "trashed_photos": trashed_photos,
        "unlinked_files": unlinked_files,
        "deleted_disk_files": deleted_disk_files,
        "failed_disk_files": failed_disk_files,
        "freed_bytes": freed_bytes,
    }
