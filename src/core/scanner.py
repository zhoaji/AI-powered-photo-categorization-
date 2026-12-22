"""NAS safe directory scanner with @eaDir blacklist, Apple Live Photo pairing, blake3 content deduplication, and drop fuse."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import blake3

from src.core.config import AppConfig
from src.core.db import PhotoDatabase
from src.core.exif_rules import extract_exif_metadata
from src.core.thumbnails import prepare_cached_images

LIVE_PAIRABLE_IMAGE_EXTS = {".heic", ".heif", ".jpg", ".jpeg"}
LIVE_COMPANION_VIDEO_EXTS = (".MOV", ".mov", ".MP4", ".mp4")


@dataclass
class ScanSummary:
    root_path: str
    discovered_files: int
    unchanged_skipped: int
    dedup_reused_without_gpu: int
    newly_queued_for_gpu: int
    errors: int
    missing_reconcile: dict[str, Any]
    live_paired: int = 0


def compute_blake3(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = blake3.blake3()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def find_live_photo_video(image_path: Path) -> str | None:
    """Detect sibling Apple Live Photo companion .MOV/.MP4 clip (<= 30 MB) sharing the same stem."""
    if image_path.suffix.lower() not in LIVE_PAIRABLE_IMAGE_EXTS:
        return None
    stem = image_path.stem
    parent = image_path.parent
    for v_ext in LIVE_COMPANION_VIDEO_EXTS:
        cand = parent / f"{stem}{v_ext}"
        if cand.is_file():
            try:
                sz = cand.stat().st_size
                if 1024 <= sz <= 40 * 1024 * 1024:
                    return str(cand)
            except OSError:
                continue
    return None


class NASScanner:
    def __init__(self, cfg: AppConfig, db: PhotoDatabase) -> None:
        self.cfg = cfg
        self.db = db

    def iter_valid_image_files(self, root_dir: Path) -> list[Path]:
        scan_cfg = self.cfg.taxonomy.get("scanner", {})
        valid_exts = {e.lower() for e in scan_cfg.get("supported_image_exts", [])}
        ignored_dirs = set(scan_cfg.get("ignored_dir_names", []))
        ignored_prefixes = tuple(scan_cfg.get("ignored_file_prefixes", []))

        discovered: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
            # In-place prune NAS hidden/thumbnail/recycle folders (@eaDir, .@__thumb, #recycle, etc.)
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if d not in ignored_dirs and not d.startswith(".")
            ]
            for fname in sorted(filenames):
                if fname.startswith(ignored_prefixes):
                    continue
                ext = Path(fname).suffix.lower()
                if ext not in valid_exts:
                    continue
                discovered.append(Path(dirpath) / fname)
        return discovered

    def scan_pass1(self, root_dir: str | Path) -> ScanSummary:
        """Pass 1: Fast file discovery, Live Photo pairing, blake3 dedup, EXIF extraction, and 1280px working cache."""
        root = Path(root_dir).resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"NAS scan target directory not accessible: {root}")

        # Ensure scanned directory is registered in folders table so CLI & Web Studio stay in sync
        self.db.add_or_get_folder(str(root), root.name)

        files = self.iter_valid_image_files(root)
        rt = self.cfg.runtime
        work_cache_dir = self.cfg.resolve_path(rt["work_cache_dir"])
        thumbs_dir = self.cfg.resolve_path(rt["thumbs_dir"])

        seen_paths: set[str] = set()
        unchanged = 0
        dedup_reused = 0
        newly_queued = 0
        live_paired = 0
        errors = 0

        for fpath in files:
            abs_str = str(fpath)
            seen_paths.add(abs_str)
            try:
                st = fpath.stat()
                live_vid = find_live_photo_video(fpath)
                if live_vid:
                    live_paired += 1

                existing_file = self.db.get_file_record(abs_str)
                if (
                    existing_file
                    and existing_file["file_size"] == st.st_size
                    and abs(float(existing_file["mtime"]) - st.st_mtime) < 1e-3
                ):
                    if existing_file["is_missing"] or (live_vid and not existing_file.get("live_video_path")):
                        self.db.upsert_photo_and_file(
                            photo_id=existing_file["photo_id"],
                            file_path=abs_str,
                            file_size=st.st_size,
                            mtime=st.st_mtime,
                            folder_hint=fpath.parent.name,
                            filename=fpath.name,
                            live_video_path=live_vid,
                        )
                    unchanged += 1
                    continue

                photo_id = compute_blake3(fpath)
                existing_photo = self.db.get_photo(photo_id)
                if (
                    existing_photo
                    and existing_photo.get("work_img_path")
                    and Path(existing_photo["work_img_path"]).exists()
                ):
                    # Content hash already exists (moved/renamed folder or duplicate backup) -> 0 GPU re-inference!
                    already_indexed = self.db.upsert_photo_and_file(
                        photo_id=photo_id,
                        file_path=abs_str,
                        file_size=st.st_size,
                        mtime=st.st_mtime,
                        folder_hint=fpath.parent.name,
                        filename=fpath.name,
                        live_video_path=live_vid,
                    )
                    if already_indexed:
                        dedup_reused += 1
                    else:
                        newly_queued += 1
                    continue

                exif_meta = extract_exif_metadata(fpath)
                prepared = prepare_cached_images(
                    photo_id=photo_id,
                    file_path=fpath,
                    work_cache_dir=work_cache_dir,
                    thumbs_dir=thumbs_dir,
                    work_max_edge=int(rt.get("work_max_edge", 1280)),
                    long_image_ratio_thresh=float(rt.get("long_image_ratio_thresh", 2.2)),
                    long_image_min_short_edge=int(rt.get("long_image_min_short_edge", 720)),
                    thumb_max_edge=int(rt.get("thumb_max_edge", 384)),
                    webp_quality=int(rt.get("webp_quality", 82)),
                )

                already_indexed = self.db.upsert_photo_and_file(
                    photo_id=photo_id,
                    file_path=abs_str,
                    file_size=st.st_size,
                    mtime=st.st_mtime,
                    folder_hint=fpath.parent.name,
                    filename=fpath.name,
                    live_video_path=live_vid,
                    width=prepared.orig_width,
                    height=prepared.orig_height,
                    mime_type=prepared.mime_type,
                    taken_at=exif_meta["taken_at"],
                    gps_lat=exif_meta["gps_lat"],
                    gps_lon=exif_meta["gps_lon"],
                    has_camera_exif=exif_meta["has_camera_exif"],
                    exif_dict=exif_meta,
                    work_img_path=prepared.work_img_path,
                    upper_img_path=prepared.upper_img_path,
                    mid_img_path=prepared.mid_img_path,
                    thumb_path=prepared.thumb_path,
                    is_long_image=prepared.is_long_image,
                )
                if already_indexed:
                    dedup_reused += 1
                else:
                    newly_queued += 1
            except Exception as exc:
                errors += 1
                fallback_id = f"err_{blake3.blake3(abs_str.encode('utf-8')).hexdigest()[:24]}"
                self.db.upsert_photo_and_file(
                    photo_id=fallback_id,
                    file_path=abs_str,
                    file_size=0,
                    mtime=0.0,
                    folder_hint=fpath.parent.name,
                    filename=fpath.name,
                )
                self.db.mark_photo_status(fallback_id, "error", str(exc))

        reconcile_res = self.db.reconcile_missing_files(
            str(root), seen_paths, abort_drop_ratio=float(rt.get("nas_drop_abort_ratio", 0.50))
        )

        return ScanSummary(
            root_path=str(root),
            discovered_files=len(files),
            unchanged_skipped=unchanged,
            dedup_reused_without_gpu=dedup_reused,
            newly_queued_for_gpu=newly_queued,
            errors=errors,
            missing_reconcile=reconcile_res,
            live_paired=live_paired,
        )
