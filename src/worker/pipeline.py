"""Two-Pass NAS Photo Classification Pipeline, Person Identity Clustering, Instant Re-Fusion, and Shadow Model Re-Indexing."""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable
import uuid

import cv2
import numpy as np
from PIL import Image

from src.core.calibration import LinearProbeCalibrator
from src.core.config import AppConfig
from src.core.db import PhotoDatabase
from src.core.fusion import FusionEngine
from src.core.hw_accel import (
    get_hw_accel_status,
    get_shared_governor_and_writer,
    wait_for_cached_file,
)
from src.core.location_cluster import compute_library_locations
from src.core.person_cluster import SFaceIdentityExtractor
from src.core.scanner import NASScanner, ScanCancelledError, ScanSummary, normalize_fs_path
from src.core.thumbnails import (
    PreparedImages,
    compute_long_slice_boxes,
    crop_upper_sky_region,
    expand_and_crop_face,
    expand_face_bbox_xyxy,
    prepare_cached_images,
    upper_sky_bbox_xyxy,
)
from src.core.trip_cluster import compute_homes_and_trips
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry


def _load_rgb_fast(img_path: str | Path) -> np.ndarray:
    """GIL-releasing OpenCV RGB loader for cached WebP working images (with PIL fallback)."""
    wait_for_cached_file(img_path)
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with Image.open(img_path) as raw:
        return np.asarray(raw.convert("RGB"), dtype=np.uint8)


class PipelineEventBus:
    """Thread-safe event broadcaster bridging synchronous GPU worker threads to async FastAPI SSE clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [(lp, sq) for lp, sq in self._subscribers if sq is not q]

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._push_nowait, q, event)
            except RuntimeError:
                continue

    @staticmethod
    def _push_nowait(q: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass


class PhotoPipeline:
    """
    Orchestrates Pass 1 (dedup + EXIF + Live Photo pairing + multi-home trip sessions) and
    Pass 2 (shared-CUDA-context GPU inference + 3-gate anti-false-positive fusion + SFace person clustering).
    """

    def __init__(
        self,
        cfg: AppConfig,
        db: PhotoDatabase,
        vectors: VectorStore,
        registry: ModelRegistry,
        *,
        work_cache_dir: str | Path | None = None,
        thumbs_dir: str | Path | None = None,
        probe_dir: str | Path | None = None,
        person_extractor: SFaceIdentityExtractor | None = None,
        gpu_infer_lock: threading.RLock | threading.Lock | None = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.vectors = vectors
        self.registry = registry
        self.work_cache_dir = (
            Path(work_cache_dir)
            if work_cache_dir is not None
            else cfg.resolve_path(cfg.runtime["work_cache_dir"])
        )
        self.thumbs_dir = (
            Path(thumbs_dir)
            if thumbs_dir is not None
            else cfg.resolve_path(cfg.runtime["thumbs_dir"])
        )
        self.work_cache_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.scanner = NASScanner(
            cfg,
            db,
            work_cache_dir=self.work_cache_dir,
            thumbs_dir=self.thumbs_dir,
        )
        self.calibrator = LinearProbeCalibrator(
            Path(probe_dir) if probe_dir is not None else cfg.resolve_path(cfg.runtime["models_dir"])
        )
        self.fusion = FusionEngine(cfg, calibrator=self.calibrator)
        self.person_extractor = person_extractor or SFaceIdentityExtractor(
            models_dir=cfg.resolve_path(cfg.runtime["models_dir"]),
            thumbs_dir=self.thumbs_dir,
        )
        self._gpu_lock = gpu_infer_lock or threading.RLock()
        self.events = PipelineEventBus()
        self._last_homes: list[dict[str, Any]] = []
        self._cancel_lock = threading.Lock()
        self._cancelled_jobs: set[str] = set()
        self._cancelled_paths: set[str] = set()
        self._shutdown_event = threading.Event()
        self._scan_exec_lock = threading.Lock()
        self._active_scans_lock = threading.Lock()
        self._active_scans: dict[str, str] = {}

    @property
    def is_shutting_down(self) -> bool:
        return self._shutdown_event.is_set()

    def request_shutdown(self) -> None:
        """Signal active jobs & SSE streams to stop cleanly on SIGTERM/SIGINT so server exits without SIGKILL."""
        self._shutdown_event.set()
        self.events.publish({"type": "server_shutdown"})

    def find_overlapping_active_scan(self, target_dir: str | Path) -> tuple[str, str] | None:
        """Check if an active scan job already covers `target_dir` (exact match or parent folder)."""
        norm_p = normalize_fs_path(target_dir).rstrip("/")
        with self._active_scans_lock:
            for act_path, act_jid in list(self._active_scans.items()):
                if self.is_cancelled(act_jid, act_path):
                    continue
                if act_path == norm_p or norm_p.startswith(f"{act_path}/"):
                    return act_jid, act_path
        return None

    def register_or_reuse_scan_job(self, target_dir: str | Path) -> tuple[str, bool]:
        """
        Atomically reuse an already-running scan job covering `target_dir`, or register a new scan job.
        Returns (job_id, is_new_job). Prevents duplicate concurrent scans on the same directory (C2).
        """
        norm_p = normalize_fs_path(target_dir)
        norm_key = norm_p.rstrip("/")
        with self._active_scans_lock:
            for act_path, act_jid in list(self._active_scans.items()):
                if self.is_cancelled(act_jid, act_path):
                    continue
                if act_path == norm_key or norm_key.startswith(f"{act_path}/"):
                    return act_jid, False
            new_jid = f"scan_{uuid.uuid4().hex[:10]}"
            self.db.create_job(new_jid, "scan", target_path=norm_p)
            self._active_scans[norm_key] = new_jid
            return new_jid, True

    def clear_path_cancellation(self, folder_path: str) -> None:
        pfx = normalize_fs_path(folder_path).rstrip("/")
        with self._cancel_lock:
            self._cancelled_paths.discard(pfx)

    def cancel_job(self, job_id: str | None = None) -> list[str]:
        """Cooperatively cancel a specific running job or all currently running jobs."""
        cancelled_ids: list[str] = []
        running = self.db.list_running_jobs()
        with self._cancel_lock:
            if job_id:
                self._cancelled_jobs.add(job_id)
                cancelled_ids.append(job_id)
            else:
                for jr in running:
                    jid = jr["job_id"]
                    self._cancelled_jobs.add(jid)
                    cancelled_ids.append(jid)

        for jid in cancelled_ids:
            self.db.update_job(jid, status="cancelled", detail={"cancelled": True})
            self.events.publish({"type": "job_cancelled", "job_id": jid})
        return cancelled_ids

    def cancel_jobs_for_path(self, folder_path: str) -> list[str]:
        """Immediately mark a removed folder path as cancelled and interrupt any running jobs touching it."""
        pfx = normalize_fs_path(folder_path).rstrip("/")
        running = self.db.list_running_jobs()
        cancelled_ids: list[str] = []
        with self._cancel_lock:
            self._cancelled_paths.add(pfx)
            for jr in running:
                tp = str(jr.get("target_path") or "").rstrip("/")
                if not tp or tp == pfx or tp.startswith(f"{pfx}/") or pfx.startswith(f"{tp}/"):
                    jid = jr["job_id"]
                    self._cancelled_jobs.add(jid)
                    cancelled_ids.append(jid)

        for jid in cancelled_ids:
            self.db.update_job(jid, status="cancelled", detail={"cancelled": True, "reason": "folder_removed"})
            self.events.publish({"type": "job_cancelled", "job_id": jid})
        return cancelled_ids

    def is_cancelled(self, job_id: str | None = None, target_path: str | None = None) -> bool:
        if self._shutdown_event.is_set():
            return True
        norm_tp = normalize_fs_path(target_path).rstrip("/") if target_path else ""
        with self._cancel_lock:
            if job_id and job_id in self._cancelled_jobs:
                return True
            if norm_tp:
                for cp in self._cancelled_paths:
                    if norm_tp == cp or norm_tp.startswith(f"{cp}/"):
                        return True
        return False

    def fast_mount_folder(self, target_dir: str | Path) -> dict[str, Any]:
        """Synchronous full folder discovery (used when caller passes run_async=False)."""
        resolved = normalize_fs_path(target_dir)
        self.clear_path_cancellation(resolved)
        disc = self.scanner.fast_discover_folder(
            resolved,
            should_cancel=lambda: self.is_cancelled(target_path=resolved),
        )
        self.events.publish(
            {
                "type": "folder_mounted",
                "root_path": resolved,
                "discovered": disc["discovered_files"],
                "newly_registered": disc["newly_registered"],
            }
        )
        return disc

    def mount_folder_progressive(
        self,
        target_dir: str | Path,
        sync_budget_sec: float = 0.45,
    ) -> dict[str, Any]:
        """
        Non-Blocking Time-Budgeted Progressive Folder Mount:
        - Normal folders finish 100% synchronously within `sync_budget_sec` (<0.45s).
        - Huge / slow SMB directories with tens of thousands of mixed files return immediately at 0.45s
          so the UI modal never freezes at '载入中…', while continuing discovery in a cancellable background
          `discover` job that streams photos into the gallery and can be manually stopped with 1 click!
        """
        resolved = normalize_fs_path(target_dir)
        self.clear_path_cancellation(resolved)
        self.db.add_or_get_folder(resolved, Path(resolved).name or resolved)

        jid = f"discover_{uuid.uuid4().hex[:10]}"
        self.db.create_job(jid, "discover", target_path=resolved)

        done_ev = threading.Event()
        holder: dict[str, Any] = {"discovered": 0, "newly_registered": 0, "result": None, "error": None, "cancelled": False}

        def _on_batch(disc_cnt: int, new_cnt: int) -> None:
            holder["discovered"] = disc_cnt
            holder["newly_registered"] = new_cnt
            self.db.update_job(jid, processed_items=disc_cnt, total_items=0)
            self.events.publish(
                {
                    "type": "job_progress",
                    "job_id": jid,
                    "stage": "discover",
                    "target_path": resolved,
                    "processed": disc_cnt,
                    "total": 0,
                }
            )
            self.events.publish(
                {
                    "type": "folder_mounted",
                    "root_path": resolved,
                    "discovered": disc_cnt,
                    "newly_registered": new_cnt,
                }
            )

        def _worker() -> None:
            try:
                disc = self.scanner.fast_discover_folder(
                    resolved,
                    should_cancel=lambda: self.is_cancelled(jid, resolved)
                    or not self.db.is_path_under_mounted_folders(resolved),
                    on_batch=_on_batch,
                )
                holder["result"] = disc
                self.db.update_job(
                    jid,
                    status="completed",
                    processed_items=disc["discovered_files"],
                    total_items=disc["discovered_files"],
                    detail=disc,
                )
                self.events.publish({"type": "job_completed", "job_id": jid, "summary": disc})
            except ScanCancelledError as c_exc:
                holder["cancelled"] = True
                info = {"job_id": jid, "status": "cancelled", "discovered_files": holder["discovered"], "reason": str(c_exc)}
                self.db.update_job(jid, status="cancelled", processed_items=holder["discovered"], detail=info)
                self.events.publish({"type": "job_cancelled", "job_id": jid, "summary": info})
            except Exception as exc:
                holder["error"] = str(exc)
                self.db.update_job(jid, status="failed", detail={"error": str(exc)})
                self.events.publish({"type": "job_failed", "job_id": jid, "error": str(exc)})
            finally:
                done_ev.set()

        t = threading.Thread(target=_worker, name=f"discover-{jid}", daemon=True)
        t.start()

        finished_fast = done_ev.wait(timeout=max(0.05, sync_budget_sec))
        if finished_fast:
            if holder["error"]:
                raise RuntimeError(holder["error"])
            if holder["cancelled"]:
                return {
                    "status": "cancelled",
                    "job_id": jid,
                    "background": False,
                    "discovery": {"discovered_files": holder["discovered"], "newly_registered": holder["newly_registered"]},
                }
            return {
                "status": "mounted",
                "job_id": jid,
                "background": False,
                "discovery": holder["result"],
            }

        # Still running on a huge / slow SMB directory -> return immediately without blocking the modal!
        return {
            "status": "discovering",
            "job_id": jid,
            "background": True,
            "discovery": {
                "root_path": resolved,
                "discovered_files": holder["discovered"],
                "newly_registered": holder["newly_registered"],
            },
        }

    def _refresh_global_trips(self) -> dict[str, Any]:
        all_meta = self.db.list_all_photos_metadata()
        travel_cfg = self.cfg.taxonomy.get("travel_rules", {})
        cluster_res = compute_homes_and_trips(all_meta, travel_cfg)
        self._last_homes = cluster_res["homes"]
        self.db.replace_trips_and_assignments(
            cluster_res["trips"], cluster_res["photo_to_trip"]
        )
        return {
            "homes_detected": len(cluster_res["homes"]),
            "trips_detected": len(cluster_res["trips"]),
            "trip_photos_assigned": len(cluster_res["photo_to_trip"]),
        }

    def refresh_global_locations(self) -> dict[str, Any]:
        all_meta = self.db.list_all_photos_metadata()
        travel_cfg = self.cfg.taxonomy.get("travel_rules", {})
        if not self._last_homes and all_meta:
            cluster_res = compute_homes_and_trips(all_meta, travel_cfg)
            self._last_homes = cluster_res["homes"]
        trips = self.db.list_trips()
        active_tags_map = self.db.get_all_active_tags_map()
        loc_res = compute_library_locations(
            photos_meta=all_meta,
            trips=trips,
            homes=self._last_homes,
            active_tags_by_pid=active_tags_map,
            travel_cfg=travel_cfg,
        )
        return self.db.apply_computed_locations(
            loc_res["locations"], loc_res["photo_assignments"]
        )

    def _sync_person_clusters_for_photo(
        self,
        *,
        pid: str,
        work_img: Image.Image | np.ndarray | None,
        work_path: str | None,
        gate1_passed: list[dict[str, Any]],
        gate2_reports: list[dict[str, Any]],
        active_tag_names: set[str],
        force_reextract: bool = False,
    ) -> int:
        """
        Cluster ONLY Gate-2-verified real human faces in genuine life photos ('人物' active).
        Automatically prevents flowers, monkeys, statues, and phone-screenshot faces from entering person albums!
        """
        if "人物" not in active_tag_names:
            self.db.clear_photo_faces(pid)
            return 0

        accepted_bboxes = {
            json.dumps([round(float(v), 1) for v in r["bbox_xyxy"]])
            for r in gate2_reports
            if r.get("decision") == "accept"
        }
        accepted_cands = [
            c
            for c in gate1_passed
            if json.dumps([round(float(v), 1) for v in c["bbox_xyxy"]]) in accepted_bboxes
        ]
        if not accepted_cands:
            self.db.clear_photo_faces(pid)
            return 0

        sface_mid = "sface_2021dec"
        cached_faces: list[dict[str, Any]] | None = None
        if not force_reextract and self.db.has_signal(pid, "sface_identities", sface_mid):
            sig = self.db.get_signals_for_photo(pid, {"sface_identities": sface_mid}).get("sface_identities")
            if sig:
                faces_list = sig["payload"].get("faces", [])
                if len(faces_list) == len(accepted_cands) and all(
                    Path(f.get("avatar_path", "")).is_file() for f in faces_list
                ):
                    cached_faces = faces_list

        if cached_faces is None:
            img_obj: Image.Image | np.ndarray | None = work_img
            if img_obj is None and work_path:
                wait_for_cached_file(work_path)
                if Path(work_path).is_file():
                    img_obj = _load_rgb_fast(work_path)
            with self._gpu_lock:
                if img_obj is not None:
                    cached_faces = self.person_extractor.extract_verified_faces(
                        pid,
                        img_obj,
                        accepted_cands,
                        avatars_dir=self.thumbs_dir / "avatars",
                    )
                    self.db.save_signal(
                        pid, "sface_identities", sface_mid, {"faces": cached_faces}
                    )
                else:
                    cached_faces = []

        return self.db.assign_photo_faces_and_cluster(pid, cached_faces)

    def _preload_photo_work_rgb(self, photo_row: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
        """Worker-pool helper: load cached work_rgb or decode unscanned source photo via NVJPG+VIC."""
        pid = photo_row["photo_id"]
        work_path = photo_row.get("work_img_path")
        if work_path:
            wait_for_cached_file(work_path)
        if work_path and Path(work_path).is_file():
            return photo_row, _load_rgb_fast(work_path)

        src_file = self.db.get_photo_primary_file_path(pid)
        if src_file and Path(src_file).is_file():
            rt = self.cfg.runtime
            prepared = prepare_cached_images(
                photo_id=pid,
                file_path=src_file,
                work_cache_dir=self.work_cache_dir,
                thumbs_dir=self.thumbs_dir,
                work_max_edge=int(rt.get("work_max_edge", 1280)),
                long_image_ratio_thresh=float(rt.get("long_image_ratio_thresh", 2.2)),
                long_image_min_short_edge=int(rt.get("long_image_min_short_edge", 720)),
                thumb_max_edge=int(rt.get("thumb_max_edge", 384)),
                webp_quality=int(rt.get("webp_quality", 82)),
                async_cache_write=True,
                retain_work_rgb=True,
                runtime_cfg=rt,
            )
            self.db.update_lazy_media_cache(
                pid,
                width=prepared.orig_width,
                height=prepared.orig_height,
                mime_type=prepared.mime_type,
                thumb_path=prepared.thumb_path,
                work_img_path=prepared.work_img_path,
            )
            updated_row = {
                **photo_row,
                "width": prepared.orig_width,
                "height": prepared.orig_height,
                "work_img_path": prepared.work_img_path,
                "upper_img_path": prepared.upper_img_path,
                "mid_img_path": prepared.mid_img_path,
                "thumb_path": prepared.thumb_path,
                "is_long_image": int(prepared.is_long_image),
            }
            assert prepared.work_rgb is not None
            return updated_row, prepared.work_rgb

        raise FileNotFoundError(f"Working image missing for {pid}: {work_path}")

    def infer_single_photo(
        self,
        photo_row: dict[str, Any],
        *,
        embedding_model_id: str | None = None,
        apply_tags_to_active: bool = True,
        force_recompute: bool = False,
        require_mounted_folder: bool = False,
        predecoded_work_rgb: np.ndarray | None = None,
        defer_mark_indexed: bool = False,
    ) -> dict[str, Any]:
        """Run GPU signals extraction (using zero-copy CUDA multi-crop preprocess when available) and apply fused tags."""
        pid = photo_row["photo_id"]
        if require_mounted_folder and not self.db.photo_has_active_file(pid, require_mounted_folder=True):
            raise ScanCancelledError(f"Photo unmounted before inference: {pid}")

        if predecoded_work_rgb is not None:
            work_rgb = np.ascontiguousarray(predecoded_work_rgb, dtype=np.uint8)
            work_path = photo_row.get("work_img_path")
        else:
            photo_row, work_rgb = self._preload_photo_work_rgb(photo_row)
            work_path = photo_row.get("work_img_path")

        emb_id = embedding_model_id or self.cfg.active_models["embedding"]
        face_id = self.cfg.active_models["face"]
        text_id = self.cfg.active_models["text_det"]

        emb_prov = self.registry.get_embedding_provider(emb_id)
        face_prov = self.registry.get_face_provider(face_id)
        text_prov = self.registry.get_text_det_provider(text_id)

        fg_cfg = self.cfg.taxonomy["face_gates"]
        gate1_cfg = fg_cfg["gate1_geometry"]
        expand_ratio = float(gate1_cfg.get("crop_expand_ratio", 1.85))
        rt_hw_cfg = self.cfg.runtime.get("hardware_accel") or {}
        use_cuda_pre = bool(rt_hw_cfg.get("enabled", True) and rt_hw_cfg.get("cuda_preprocess_enabled", True))

        wh, ww = work_rgb.shape[:2]
        is_long = bool(photo_row.get("is_long_image"))
        upper_box: tuple[int, int, int, int] | None = None
        mid_box: tuple[int, int, int, int] | None = None
        if is_long:
            upper_box, mid_box = compute_long_slice_boxes(ww, wh)

        work_pil_lazy: Image.Image | None = None

        def _get_work_pil() -> Image.Image:
            nonlocal work_pil_lazy
            if work_pil_lazy is None:
                work_pil_lazy = Image.fromarray(work_rgb)
            return work_pil_lazy

        # 1. Face Gate 1 detection (reused across embedding model upgrades!)
        if force_recompute or not self.db.has_signal(pid, "face_gate1", face_id):
            with self._gpu_lock:
                if hasattr(face_prov, "detect_rgb"):
                    face_sig = face_prov.detect_rgb(work_rgb, gate1_cfg, use_cuda_preprocess=use_cuda_pre)
                else:
                    face_sig = face_prov.detect(_get_work_pil(), gate1_cfg)
            face_payload = face_sig.to_dict()
            self.db.save_signal(pid, "face_gate1", face_id, face_payload)
        else:
            face_payload = self.db.get_signals_for_photo(pid, {"face_gate1": face_id})["face_gate1"]["payload"]

        # 2. Text layout detection (reused across embedding model upgrades!)
        if force_recompute or not self.db.has_signal(pid, "text_det", text_id):
            with self._gpu_lock:
                if hasattr(text_prov, "detect_layout_rgb"):
                    text_sig = text_prov.detect_layout_rgb(
                        work_rgb,
                        crop_xyxy=upper_box if is_long else None,
                        use_cuda_preprocess=use_cuda_pre,
                    )
                else:
                    ocr_pil = _get_work_pil()
                    if is_long and upper_box is not None:
                        ocr_pil = ocr_pil.crop(upper_box)
                    text_sig = text_prov.detect_layout(ocr_pil)
            self.db.save_signal(pid, "text_det", text_id, text_sig.to_dict())

        # 3. Batched Vision Embedding pass: [full_img, sky_upper_crop, (upper_slice, mid_slice), *gate1_face_crops]
        gate1_passed = [c for c in face_payload.get("candidates", []) if c.get("passed_gate1")]
        global_vec = None if force_recompute else self.vectors.get_embedding(emb_id, pid)
        need_emb = (
            force_recompute
            or global_vec is None
            or not self.db.has_signal(pid, "region_embeddings", emb_id)
            or not self.db.has_signal(pid, "face_crop_embeddings", emb_id)
        )

        if need_emb:
            has_upper = bool(is_long and upper_box is not None)
            has_mid = bool(is_long and mid_box is not None)

            if hasattr(emb_prov, "embed_rgb_crops"):
                crop_boxes: list[tuple[int, int, int, int]] = [
                    (0, 0, ww, wh),
                    upper_sky_bbox_xyxy(ww, wh, 0.65),
                ]
                if has_upper and upper_box is not None:
                    crop_boxes.append(upper_box)
                if has_mid and mid_box is not None:
                    crop_boxes.append(mid_box)
                for cand in gate1_passed:
                    crop_boxes.append(
                        expand_face_bbox_xyxy(ww, wh, cand["bbox_xyxy"], expand_ratio=expand_ratio)
                    )
                with self._gpu_lock:
                    emb_outs = emb_prov.embed_rgb_crops(
                        work_rgb, crop_boxes, use_cuda_preprocess=use_cuda_pre
                    )
            else:
                w_pil = _get_work_pil()
                batch_imgs: list[Image.Image] = [w_pil, crop_upper_sky_region(w_pil, 0.65)]
                if has_upper and upper_box is not None:
                    batch_imgs.append(w_pil.crop(upper_box))
                if has_mid and mid_box is not None:
                    batch_imgs.append(w_pil.crop(mid_box))
                for cand in gate1_passed:
                    batch_imgs.append(
                        expand_and_crop_face(w_pil, cand["bbox_xyxy"], expand_ratio=expand_ratio)
                    )
                with self._gpu_lock:
                    emb_outs = emb_prov.embed_images(batch_imgs)

            cursor = 0
            global_vec = emb_outs[cursor].vector
            cursor += 1
            sky_upper_vec = emb_outs[cursor].vector
            cursor += 1

            reg_payload: dict[str, Any] = {
                "sky_upper_vec": np.round(sky_upper_vec, 5).tolist(),
            }
            if has_upper:
                reg_payload["upper_vec"] = np.round(emb_outs[cursor].vector, 5).tolist()
                cursor += 1
            if has_mid:
                reg_payload["mid_vec"] = np.round(emb_outs[cursor].vector, 5).tolist()
                cursor += 1

            crop_vecs = [
                np.round(emb_outs[cursor + i].vector, 5).tolist()
                for i in range(len(gate1_passed))
            ]

            self.vectors.upsert_embeddings(emb_id, [(pid, global_vec)])
            self.db.save_signal(pid, "region_embeddings", emb_id, reg_payload)
            self.db.save_signal(
                pid,
                "face_crop_embeddings",
                emb_id,
                {"crop_vectors": crop_vecs, "count": len(crop_vecs)},
            )
        elif global_vec is not None and pid not in self.vectors.get_durable_ids(emb_id):
            self.vectors.upsert_embeddings(emb_id, [(pid, global_vec)])

        assert global_vec is not None

        if not apply_tags_to_active:
            return {"photo_id": pid, "shadow_indexed_model": emb_id}

        signals = self.db.get_signals_for_photo(
            pid,
            {
                "face_gate1": face_id,
                "text_det": text_id,
                "region_embeddings": emb_id,
                "face_crop_embeddings": emb_id,
                "vlm_classify": self.cfg.active_models["verifier"],
            },
        )
        decision = self.fusion.fuse_photo(
            photo_row=photo_row,
            global_vec=global_vec,
            signals=signals,
            emb_prov=emb_prov,
        )
        applied = self.db.apply_fused_tags(
            pid, decision.predicted_tags, schema_version=self.cfg.schema_version
        )

        # Optional Fast/Slow Dual-System VLM Assist during scan ONLY when both enabled & auto_fallback_untagged are True
        verifier = self.registry.get_verifier_provider()
        if getattr(verifier, "enabled", False) and getattr(verifier, "auto_fallback_untagged", False):
            borderline_thresh = float(getattr(verifier, "borderline_conf_thresh", 0.72))
            max_conf = max((float(t["confidence"]) for t in applied), default=0.0)
            should_assist = len(applied) == 0 or max_conf < borderline_thresh
            if should_assist and (
                force_recompute or not self.db.has_signal(pid, "vlm_classify", verifier.model_id)
            ):
                try:
                    with self._gpu_lock:
                        vlm_res = verifier.classify_photo_9cat(
                            _get_work_pil(),
                            context_hints={
                                "has_camera_exif": bool(photo_row.get("has_camera_exif")),
                                "trip_id": photo_row.get("trip_id"),
                                "existing_tags": [t["tag"] for t in applied],
                            },
                        )
                    if vlm_res is not None:
                        self.db.save_signal(pid, "vlm_classify", verifier.model_id, vlm_res)
                        signals["vlm_classify"] = {"model_id": verifier.model_id, "payload": vlm_res}
                        decision = self.fusion.fuse_photo(
                            photo_row=photo_row,
                            global_vec=global_vec,
                            signals=signals,
                            emb_prov=emb_prov,
                        )
                        applied = self.db.apply_fused_tags(
                            pid, decision.predicted_tags, schema_version=self.cfg.schema_version
                        )
                except Exception as exc:
                    print(f"[PhotoPipeline] VLM assist skipped for {pid[:8]}: {exc}")

        if require_mounted_folder and not self.db.photo_has_active_file(pid, require_mounted_folder=True):
            raise ScanCancelledError(f"Photo unmounted during inference: {pid}")

        active_tag_names = {t["tag"] for t in applied}
        face_count = self._sync_person_clusters_for_photo(
            pid=pid,
            work_img=work_rgb,
            work_path=work_path,
            gate1_passed=gate1_passed,
            gate2_reports=decision.gate2_face_reports,
            active_tag_names=active_tag_names,
            force_reextract=force_recompute,
        )

        for bbox in decision.ambiguous_crops_for_vlm:
            self.db.enqueue_review(pid, "face_crop_ambiguous", bbox)
        if not defer_mark_indexed:
            # Ensure vector is durable on disk before marking photo 'indexed' in SQLite (A2)
            if self.vectors.is_batching:
                self.vectors.flush()
            self.db.mark_photo_status(pid, "indexed")

        tag_list = [t["tag"] for t in applied]
        self.events.publish(
            {
                "type": "photo_updated",
                "photo_id": pid,
                "status": "indexed",
                "tags": applied,
                "tag_names": tag_list,
                "face_count": face_count,
            }
        )

        return {
            "photo_id": pid,
            "tags": tag_list,
            "face_count": face_count,
            "gate2_reports": decision.gate2_face_reports,
            "suppressed": decision.suppressed_tags,
        }

    def _run_prefetched_gpu_batch(
        self,
        targets: list[dict[str, Any]],
        *,
        on_item: Callable[[dict[str, Any], np.ndarray], None],
        should_cancel: Callable[[], bool],
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[int, int]:
        """Overlap multi-threaded image prefetch/decode on worker cores with GPU TensorRT inference."""
        total = len(targets)
        if total == 0:
            return 0, 0

        governor, cache_writer = get_shared_governor_and_writer(self.cfg.runtime)
        decode_workers = governor.plan.decode_workers
        max_inflight = governor.plan.inflight_queue_size
        processed = 0
        errors = 0

        with governor.pin_current_thread_temporarily(), self.vectors.batch_writes():
            with ThreadPoolExecutor(
                max_workers=decode_workers,
                thread_name_prefix="gpu-prefetch",
                initializer=governor.init_worker_thread,
            ) as pool:
                inflight: deque[tuple[dict[str, Any], Future[tuple[dict[str, Any], np.ndarray]]]] = deque()
                it = iter(targets)
                exhausted = False

                def _fill() -> None:
                    nonlocal exhausted
                    while not exhausted and len(inflight) < max_inflight:
                        if should_cancel():
                            exhausted = True
                            break
                        try:
                            row = next(it)
                        except StopIteration:
                            exhausted = True
                            break
                        inflight.append((row, pool.submit(self._preload_photo_work_rgb, row)))

                _fill()
                while inflight:
                    if should_cancel():
                        for _, f in inflight:
                            f.cancel()
                        break
                    orig_row, fut = inflight.popleft()
                    try:
                        upd_row, work_rgb = fut.result()
                        on_item(upd_row, work_rgb)
                        del work_rgb
                    except ScanCancelledError:
                        for _, f in inflight:
                            f.cancel()
                        raise
                    except Exception as exc:
                        errors += 1
                        self.db.mark_photo_status(orig_row["photo_id"], "error", str(exc))
                    processed += 1
                    if on_progress and (processed % 3 == 0 or processed == total):
                        on_progress(processed, total)
                    _fill()

        cache_writer.flush()
        return processed, errors

    def _photo_needs_gpu_inference(
        self,
        p_row: dict[str, Any],
        emb_id: str,
        durable_vec_pids: set[str],
    ) -> bool:
        """
        Determine if a photo row needs Pass-2 GPU inference:
        - Includes 'pending', 'unscanned', AND 'error' (so transient inference failures retry on rescan - C1),
          excluding only 'err_*' Pass-1 corrupt-file placeholders (which Pass-1 itself retries via file_size=0).
        - Includes any photo whose vector is missing from durable LanceDB storage (self-healing after SIGKILL - A2).
        - Includes any photo missing required region/face_crop signals for the active embedding model.
        """
        pid = str(p_row.get("photo_id") or "")
        if not pid or pid.startswith("err_"):
            return False
        st = p_row.get("status")
        if st in ("pending", "unscanned", "error"):
            return True
        if pid not in durable_vec_pids:
            return True
        if not self.db.has_signal(pid, "face_crop_embeddings", emb_id):
            return True
        return False

    def run_scan_and_classify(
        self,
        target_dir: str | Path,
        job_id: str | None = None,
        *,
        require_mounted_folder: bool = False,
        scope_to_target_folder: bool = True,
    ) -> dict[str, Any]:
        """
        Hardware-Accelerated Multi-Threaded Streaming Scan & Classification Pipeline:
        - Overlaps 4-worker Pass-1 (single-read blake3 + EXIF + 2x NVJPG/VIC + async WebP) concurrently
          with Pass-2 GPU TensorRT FP16 + CUDA multi-crop inference via a bounded in-memory queue.
        - Enforces per-pipeline scan mutex (C2), lossless EOF sentinel handoff (A3), write-ahead LanceDB
          durability before SQLite 'indexed' commit + missing-vector self-healing (A2), and error retry (C1).
        """
        resolved_str = normalize_fs_path(target_dir)
        norm_key = resolved_str.rstrip("/")
        jid = job_id or f"scan_{uuid.uuid4().hex[:10]}"
        if job_id is None:
            self.db.create_job(jid, "scan", target_path=resolved_str)

        with self._active_scans_lock:
            self._active_scans.setdefault(norm_key, jid)

        t0 = time.perf_counter()
        check_cancel = lambda: self.is_cancelled(jid, resolved_str) or (
            require_mounted_folder and not self.db.is_path_under_mounted_folders(resolved_str)
        )

        scan_lock_acquired = False
        try:
            # C2: Serialize concurrent scan calls cleanly so overlapping scans never double-infer the same photos
            while not self._scan_exec_lock.acquire(timeout=0.1):
                if check_cancel():
                    raise ScanCancelledError("Job cancelled while waiting for active scan lock")
            scan_lock_acquired = True

            if check_cancel():
                raise ScanCancelledError("Job cancelled before Pass 1")

            governor, cache_writer = get_shared_governor_and_writer(self.cfg.runtime)
            q_cap = governor.plan.inflight_queue_size
            gpu_queue: queue.Queue[tuple[dict[str, Any], np.ndarray | None] | None] = queue.Queue(maxsize=q_cap)
            emb_id = self.cfg.active_models["embedding"]

            enqueued_pids: set[str] = set()
            enq_lock = threading.Lock()
            prog_lock = threading.Lock()
            consumer_active = threading.Event()
            consumer_active.set()

            # Identify photos already in DB before Pass 1 that require GPU (including 'error' & missing LanceDB vectors!)
            durable_before = self.vectors.get_durable_ids(emb_id)
            pre_scoped = self.db.list_all_photos_metadata(
                folder_prefix=resolved_str if scope_to_target_folder else None
            )
            pre_need_gpu_pids = {
                p["photo_id"]
                for p in pre_scoped
                if self._photo_needs_gpu_inference(p, emb_id, durable_before)
            }
            progress_tracker: dict[str, int] = {
                "total": 0,
                "done": 0,
                "last_emitted_done": -1,
                "last_emitted_total": -1,
            }
            producer_state: dict[str, Any] = {
                "scan_sum": None,
                "error": None,
                "pass1_done": False,
            }

            def _emit_overall_progress(*, add_done: int = 0, set_total: int | None = None, add_total: int = 0, force: bool = False) -> None:
                with prog_lock:
                    if set_total is not None:
                        progress_tracker["total"] = max(progress_tracker["total"], int(set_total))
                    if add_total > 0:
                        progress_tracker["total"] += int(add_total)
                    if add_done > 0:
                        progress_tracker["done"] += int(add_done)
                    tot = max(progress_tracker["total"], progress_tracker["done"])
                    progress_tracker["total"] = tot
                    cur = progress_tracker["done"]
                    should_send = (
                        force
                        or (tot != progress_tracker["last_emitted_total"])
                        or (cur == tot and tot > 0)
                        or (cur - progress_tracker["last_emitted_done"] >= 2)
                    )
                    if not should_send:
                        return
                    progress_tracker["last_emitted_done"] = cur
                    progress_tracker["last_emitted_total"] = tot

                self.db.update_job(jid, processed_items=cur, total_items=tot)
                self.events.publish(
                    {
                        "type": "job_progress",
                        "job_id": jid,
                        "stage": "overall",
                        "processed": cur,
                        "total": tot,
                    }
                )

            def _push_queue_cancellable(item: tuple[dict[str, Any], np.ndarray | None]) -> None:
                while True:
                    if check_cancel() or not consumer_active.is_set():
                        raise ScanCancelledError("Job cancelled while streaming to GPU")
                    try:
                        gpu_queue.put(item, timeout=0.05)
                        return
                    except queue.Full:
                        continue

            def _on_file_settled_no_gpu(kind: str, settled_pid: str) -> None:
                if kind in ("unchanged", "dedup_reused") and settled_pid and settled_pid in pre_need_gpu_pids:
                    # Photo still needs GPU repair/retry in `leftover` below; count it when GPU finishes
                    return
                _emit_overall_progress(add_done=1)

            def _on_pass1_photo_prepared(p_row: dict[str, Any], prep: PreparedImages | None) -> None:
                pid = p_row["photo_id"]
                is_dup_of_enqueued = False
                with enq_lock:
                    if pid in enqueued_pids:
                        is_dup_of_enqueued = True
                    else:
                        enqueued_pids.add(pid)
                if is_dup_of_enqueued:
                    _emit_overall_progress(add_done=1)
                    return
                work_arr = prep.work_rgb if prep is not None else None
                _push_queue_cancellable((p_row, work_arr))

            def _producer_main() -> None:
                governor.init_worker_thread()
                try:
                    scan_sum = self.scanner.scan_pass1(
                        resolved_str,
                        on_progress=None,
                        should_cancel=check_cancel,
                        require_mounted_folder=require_mounted_folder,
                        on_total_discovered=lambda tot: _emit_overall_progress(set_total=tot, force=True),
                        on_file_settled=_on_file_settled_no_gpu,
                        on_photo_prepared=_on_pass1_photo_prepared,
                        retain_work_rgb=True,
                        flush_cache_on_exit=False,
                    )
                    producer_state["scan_sum"] = scan_sum
                    producer_state["pass1_done"] = True
                    self.events.publish(
                        {
                            "type": "scan_pass1_done",
                            "job_id": jid,
                            "discovered": scan_sum.discovered_files,
                            "newly_queued": scan_sum.newly_queued_for_gpu,
                        }
                    )

                    if check_cancel():
                        raise ScanCancelledError("Job cancelled after Pass 1")

                    # Pick up pre-existing pending/unscanned/error/missing-vector photos skipped as unchanged in Pass 1
                    durable_now = self.vectors.get_durable_ids(emb_id)
                    scoped_now = self.db.list_all_photos_metadata(
                        folder_prefix=resolved_str if scope_to_target_folder else None
                    )
                    with enq_lock:
                        already_enq = set(enqueued_pids)
                    leftover = [
                        p
                        for p in scoped_now
                        if p["photo_id"] not in already_enq
                        and self._photo_needs_gpu_inference(p, emb_id, durable_now)
                    ]
                    extra_outside = sum(1 for lp in leftover if lp["photo_id"] not in pre_need_gpu_pids)
                    with enq_lock:
                        for lp in leftover:
                            enqueued_pids.add(lp["photo_id"])
                    if extra_outside > 0:
                        _emit_overall_progress(add_total=extra_outside, force=True)

                    if leftover:
                        with ThreadPoolExecutor(
                            max_workers=governor.plan.decode_workers,
                            thread_name_prefix="leftover-prefetch",
                            initializer=governor.init_worker_thread,
                        ) as pre_pool:
                            win: deque[tuple[dict[str, Any], Future[tuple[dict[str, Any], np.ndarray]]]] = deque()
                            l_it = iter(leftover)
                            l_done = False

                            def _fill_leftover() -> None:
                                nonlocal l_done
                                while not l_done and len(win) < q_cap:
                                    if check_cancel():
                                        l_done = True
                                        break
                                    try:
                                        nxt_r = next(l_it)
                                    except StopIteration:
                                        l_done = True
                                        break
                                    win.append((nxt_r, pre_pool.submit(self._preload_photo_work_rgb, nxt_r)))

                            _fill_leftover()
                            while win:
                                if check_cancel():
                                    for _, f in win:
                                        f.cancel()
                                    raise ScanCancelledError("Job cancelled during leftover prefetch")
                                orig_r, fut = win.popleft()
                                try:
                                    upd_r, rgb_arr = fut.result()
                                    _push_queue_cancellable((upd_r, rgb_arr))
                                except ScanCancelledError:
                                    raise
                                except Exception as exc:
                                    _push_queue_cancellable(({**orig_r, "_preload_err": str(exc)}, None))
                                _fill_leftover()
                except BaseException as exc:
                    producer_state["error"] = exc
                finally:
                    # A3 FIX: Wait for consumer to drain valid queued photos before placing None sentinel!
                    # Only drain an item if the consumer already stopped or job was cancelled/errored.
                    while True:
                        try:
                            gpu_queue.put(None, timeout=0.05)
                            break
                        except queue.Full:
                            if (
                                not consumer_active.is_set()
                                or producer_state["error"] is not None
                                or check_cancel()
                            ):
                                try:
                                    gpu_queue.get_nowait()
                                except queue.Empty:
                                    pass

            _emit_overall_progress(set_total=0, force=True)
            prod_thread = threading.Thread(
                target=_producer_main,
                name=f"scan-producer-{jid}",
                daemon=True,
            )
            prod_thread.start()

            processed = 0
            infer_errors = 0
            unflushed_indexed_pids: list[str] = []

            def _commit_durable_indexed_batch() -> None:
                if not unflushed_indexed_pids:
                    return
                # A2 FIX: Commit LanceDB vectors to disk FIRST, then mark photos 'indexed' in SQLite!
                self.vectors.flush()
                self.db.mark_photos_status_bulk(unflushed_indexed_pids, "indexed")
                unflushed_indexed_pids.clear()

            try:
                with governor.pin_current_thread_temporarily(), self.vectors.batch_writes():
                    while True:
                        if check_cancel():
                            raise ScanCancelledError("Job cancelled during streaming GPU classification")
                        if producer_state["error"] is not None and gpu_queue.empty():
                            break
                        try:
                            item = gpu_queue.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if item is None:
                            break

                        p_row, pre_rgb = item
                        del item
                        if "_preload_err" in p_row:
                            infer_errors += 1
                            self.db.mark_photo_status(p_row["photo_id"], "error", str(p_row["_preload_err"]))
                        else:
                            try:
                                self.infer_single_photo(
                                    p_row,
                                    require_mounted_folder=require_mounted_folder,
                                    predecoded_work_rgb=pre_rgb,
                                    defer_mark_indexed=True,
                                )
                                unflushed_indexed_pids.append(p_row["photo_id"])
                                if len(unflushed_indexed_pids) >= 8:
                                    _commit_durable_indexed_batch()
                            except ScanCancelledError:
                                raise
                            except Exception as exc:
                                infer_errors += 1
                                self.db.mark_photo_status(p_row["photo_id"], "error", str(exc))
                            finally:
                                pre_rgb = None

                        processed += 1
                        _emit_overall_progress(add_done=1, force=(processed % 2 == 0 or producer_state["pass1_done"]))
            finally:
                consumer_active.clear()
                # Drain any leftover arrays so producer unblocks immediately on cancellation
                while not gpu_queue.empty():
                    try:
                        gpu_queue.get_nowait()
                    except queue.Empty:
                        break
                # Persist any already-inferred photos cleanly even when stopped mid-scan by SIGTERM or Cancel!
                try:
                    _commit_durable_indexed_batch()
                except Exception:
                    pass
                try:
                    cache_writer.flush()
                except Exception:
                    pass

            prod_thread.join(timeout=10.0)
            if producer_state["error"] is not None:
                raise producer_state["error"]

            if check_cancel():
                raise ScanCancelledError("Job cancelled before post-fusion")

            scan_sum: ScanSummary = producer_state["scan_sum"]
            trip_sum = self._refresh_global_trips()

            # Sub-second 0-GPU global consistency re-fusion so trip_id ('旅行') & thresholds apply across all photos
            scoped_photos = self.db.list_all_photos_metadata(
                folder_prefix=resolved_str if scope_to_target_folder else None
            )
            indexed_in_scope = [p for p in scoped_photos if p["status"] == "indexed"]
            if indexed_in_scope:
                self._refuse_photo_rows(indexed_in_scope, emb_id)

            vlm_sum = self.drain_vlm_review_queue()
            verifier = self.registry.get_verifier_provider()
            if getattr(verifier, "enabled", False):
                verifier.unload()
            loc_sum = self.refresh_global_locations()

            elapsed = round(time.perf_counter() - t0, 2)
            summary = {
                "job_id": jid,
                "elapsed_sec": elapsed,
                "pass1_scan": {
                    "discovered": scan_sum.discovered_files,
                    "unchanged_skipped": scan_sum.unchanged_skipped,
                    "dedup_reused_0_gpu": scan_sum.dedup_reused_without_gpu,
                    "newly_queued": scan_sum.newly_queued_for_gpu,
                    "live_paired": scan_sum.live_paired,
                    "decode_errors": scan_sum.errors,
                    "missing_reconcile": scan_sum.missing_reconcile,
                },
                "pass1_trips": trip_sum,
                "locations": loc_sum,
                "pass2_gpu_processed": processed,
                "pass2_errors": infer_errors,
                "gate3_vlm": vlm_sum,
                "hardware_accel": get_hw_accel_status(self.cfg.runtime),
            }
            final_tot = max(progress_tracker["total"], progress_tracker["done"], scan_sum.discovered_files)
            self.db.update_job(jid, status="completed", processed_items=final_tot, total_items=final_tot, detail=summary)
            self.events.publish({"type": "job_completed", "job_id": jid, "summary": summary})
            return summary
        except ScanCancelledError as c_exc:
            end_status = "interrupted" if self._shutdown_event.is_set() else "cancelled"
            cancel_info = {
                "job_id": jid,
                "status": end_status,
                "reason": str(c_exc),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            self.db.update_job(jid, status=end_status, detail=cancel_info)
            self.events.publish({"type": "job_cancelled", "job_id": jid, "summary": cancel_info})
            return cancel_info
        except Exception as exc:
            self.db.update_job(jid, status="failed", detail={"error": str(exc)})
            self.events.publish({"type": "job_failed", "job_id": jid, "error": str(exc)})
            raise
        finally:
            if scan_lock_acquired:
                self._scan_exec_lock.release()
            with self._active_scans_lock:
                if self._active_scans.get(norm_key) == jid:
                    self._active_scans.pop(norm_key, None)

    def reanalyze_photos(
        self,
        *,
        photo_ids: list[str] | None = None,
        folder_id: int | None = None,
        all_photos: bool = False,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Force re-inference on selected photos, folder, or entire library while preserving manual tag locks."""
        jid = job_id or f"reanalyze_{uuid.uuid4().hex[:10]}"
        if job_id is None:
            self.db.create_job(jid, "reanalyze")

        t0 = time.perf_counter()
        try:
            # C1 FIX: Include 'error' status photos (excluding only 'err_*' un-decodable placeholders) so failed inferences can be retried!
            all_meta = [
                p
                for p in self.db.list_all_photos_metadata()
                if not str(p.get("photo_id") or "").startswith("err_")
            ]
            targets: list[dict[str, Any]] = []

            if photo_ids:
                target_set = set(photo_ids)
                targets = [p for p in all_meta if p["photo_id"] in target_set]
            elif folder_id:
                folder = self.db.get_folder(folder_id)
                if folder:
                    prefix = folder["path"].rstrip("/")
                    for p in all_meta:
                        full_p = self.db.get_photo(p["photo_id"])
                        if full_p and any(
                            not f["is_missing"]
                            and (f["file_path"] == prefix or f["file_path"].startswith(f"{prefix}/"))
                            for f in full_p["files"]
                        ):
                            targets.append(p)
            elif all_photos:
                targets = all_meta

            self.db.update_job(jid, total_items=len(targets), processed_items=0)
            self.events.publish(
                {
                    "type": "job_progress",
                    "job_id": jid,
                    "stage": "overall",
                    "processed": 0,
                    "total": len(targets),
                }
            )

            def _on_reanalyze_progress(done_cnt: int, tot_cnt: int) -> None:
                self.db.update_job(jid, processed_items=done_cnt)
                self.events.publish(
                    {
                        "type": "job_progress",
                        "job_id": jid,
                        "stage": "overall",
                        "processed": done_cnt,
                        "total": tot_cnt,
                    }
                )

            processed, errors = self._run_prefetched_gpu_batch(
                targets,
                on_item=lambda row, rgb: self.infer_single_photo(
                    row, force_recompute=True, predecoded_work_rgb=rgb
                ),
                should_cancel=lambda: self.is_cancelled(jid),
                on_progress=_on_reanalyze_progress,
            )
            if self.is_cancelled(jid):
                cancel_res = {"job_id": jid, "status": "cancelled", "reanalyzed": processed}
                self.db.update_job(jid, status="cancelled", detail=cancel_res)
                self.events.publish({"type": "job_cancelled", "job_id": jid, "summary": cancel_res})
                return cancel_res

            self.refresh_global_locations()

            res = {
                "job_id": jid,
                "reanalyzed": processed,
                "errors": errors,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            self.db.update_job(jid, status="completed", detail=res)
            self.events.publish({"type": "job_completed", "job_id": jid, "summary": res})
            return res
        except Exception as exc:
            self.db.update_job(jid, status="failed", detail={"error": str(exc)})
            self.events.publish({"type": "job_failed", "job_id": jid, "error": str(exc)})
            raise

    def _refuse_photo_rows(
        self, photo_rows: list[dict[str, Any]], emb_id: str
    ) -> int:
        emb_prov = self.registry.get_embedding_provider(emb_id)
        face_id = self.cfg.active_models["face"]
        text_id = self.cfg.active_models["text_det"]
        emb_map = self.vectors.get_all_embeddings(emb_id)

        count = 0
        for p_row in photo_rows:
            pid = p_row["photo_id"]
            g_vec = emb_map.get(pid)
            if g_vec is None:
                continue
            signals = self.db.get_signals_for_photo(
                pid,
                {
                    "face_gate1": face_id,
                    "text_det": text_id,
                    "region_embeddings": emb_id,
                    "face_crop_embeddings": emb_id,
                    "vlm_classify": self.cfg.active_models["verifier"],
                },
            )
            decision = self.fusion.fuse_photo(
                photo_row=p_row,
                global_vec=g_vec,
                signals=signals,
                emb_prov=emb_prov,
            )
            applied = self.db.apply_fused_tags(
                pid, decision.predicted_tags, schema_version=self.cfg.schema_version
            )
            face_cands = signals.get("face_gate1", {}).get("payload", {}).get("candidates", [])
            gate1_passed = [c for c in face_cands if c.get("passed_gate1")]
            self._sync_person_clusters_for_photo(
                pid=pid,
                work_img=None,
                work_path=p_row.get("work_img_path"),
                gate1_passed=gate1_passed,
                gate2_reports=decision.gate2_face_reports,
                active_tag_names={t["tag"] for t in applied},
                force_reextract=False,
            )
            count += 1
        return count

    def retrain_personal_probe(self, embedding_model_id: str | None = None) -> dict[str, Any]:
        """Tier-2 Online Self-Learning: fit personal prototype & logistic probe from user tag overrides."""
        emb_id = embedding_model_id or self.cfg.active_models["embedding"]
        overrides = self.db.list_user_overrides()
        emb_map = self.vectors.get_all_embeddings(emb_id)
        return self.calibrator.train_from_overrides(emb_id, overrides, emb_map)

    def run_vlm_selective_assist(
        self,
        *,
        scope: str = "untagged",
        photo_ids: list[str] | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Tier-3 Fast/Slow Dual-System Selective VLM Inference:
        Runs the slow multimodal VLM ONLY on untagged photos or user-selected photo_ids.
        """
        jid = job_id or f"vlm_{uuid.uuid4().hex[:10]}"
        if job_id is None:
            self.db.create_job(jid, "vlm_assist")

        t0 = time.perf_counter()
        try:
            verifier = self.registry.get_verifier_provider()
            if not getattr(verifier, "enabled", False):
                raise RuntimeError("请先在网页端开启「快慢双系统 VLM」开关")

            all_meta = {
                p["photo_id"]: p
                for p in self.db.list_all_photos_metadata()
                if not str(p.get("photo_id") or "").startswith("err_")
            }
            if scope == "selected" and photo_ids:
                targets = [all_meta[pid] for pid in photo_ids if pid in all_meta]
            else:
                untagged_items = self.db.query_studio_photos(untagged_only=True)["items"]
                targets = [
                    all_meta[it["id"]]
                    for it in untagged_items
                    if it["id"] in all_meta and all_meta[it["id"]]["status"] != "error"
                ]

            self.db.update_job(jid, total_items=len(targets), processed_items=0)
            self.events.publish(
                {
                    "type": "job_progress",
                    "job_id": jid,
                    "stage": "vlm_assist",
                    "processed": 0,
                    "total": len(targets),
                }
            )

            emb_id = self.cfg.active_models["embedding"]
            emb_prov = self.registry.get_embedding_provider(emb_id)
            emb_map = self.vectors.get_all_embeddings(emb_id)
            face_id = self.cfg.active_models["face"]
            text_id = self.cfg.active_models["text_det"]

            processed = 0
            rescued = 0
            errors = 0

            for p_row in targets:
                if self.is_cancelled(jid):
                    cancel_res = {"job_id": jid, "status": "cancelled", "processed": processed, "rescued": rescued}
                    self.db.update_job(jid, status="cancelled", detail=cancel_res)
                    self.events.publish({"type": "job_cancelled", "job_id": jid, "summary": cancel_res})
                    return cancel_res
                pid = p_row["photo_id"]
                try:
                    work_p = p_row.get("work_img_path") or p_row.get("thumb_path")
                    if not work_p or not Path(work_p).is_file():
                        full_p = self.db.get_photo(pid)
                        files = [f["file_path"] for f in (full_p or {}).get("files", []) if not f["is_missing"]]
                        work_p = files[0] if files else ""
                    if not work_p or not Path(work_p).is_file():
                        raise FileNotFoundError(f"Image not accessible for {pid[:8]}")

                    with Image.open(work_p) as im:
                        rgb_im = im.convert("RGB")
                    with self._gpu_lock:
                        vlm_res = verifier.classify_photo_9cat(
                            rgb_im,
                            context_hints={
                                "has_camera_exif": bool(p_row.get("has_camera_exif")),
                                "trip_id": p_row.get("trip_id"),
                            },
                            force_on_demand=True,
                        )

                    if vlm_res is not None:
                        self.db.save_signal(pid, "vlm_classify", verifier.model_id, vlm_res)
                        g_vec = emb_map.get(pid)
                        if g_vec is not None:
                            signals = self.db.get_signals_for_photo(
                                pid,
                                {
                                    "face_gate1": face_id,
                                    "text_det": text_id,
                                    "region_embeddings": emb_id,
                                    "face_crop_embeddings": emb_id,
                                    "vlm_classify": verifier.model_id,
                                },
                            )
                            decision = self.fusion.fuse_photo(
                                photo_row=p_row,
                                global_vec=g_vec,
                                signals=signals,
                                emb_prov=emb_prov,
                            )
                            applied = self.db.apply_fused_tags(
                                pid, decision.predicted_tags, schema_version=self.cfg.schema_version
                            )
                        else:
                            pred = [
                                {
                                    "tag": tg,
                                    "confidence": float(vlm_res.get("confidence", 0.88)),
                                    "source": "vlm_assist",
                                    "evidence": {"vlm_reason": vlm_res.get("reason", "")},
                                }
                                for tg in vlm_res.get("tags", [])
                            ]
                            applied = self.db.apply_fused_tags(
                                pid, pred, schema_version=self.cfg.schema_version
                            )
                        if applied:
                            rescued += 1
                        self.events.publish(
                            {
                                "type": "photo_updated",
                                "photo_id": pid,
                                "status": "indexed",
                                "tags": applied,
                                "tag_names": [t["tag"] for t in applied],
                                "face_count": len(self.db.get_photo_faces(pid)),
                            }
                        )
                except Exception as exc:
                    errors += 1
                    print(f"[VLM Selective Assist] {pid[:8]} error: {exc}")

                processed += 1
                self.db.update_job(jid, processed_items=processed)
                self.events.publish(
                    {
                        "type": "job_progress",
                        "job_id": jid,
                        "stage": "vlm_assist",
                        "processed": processed,
                        "total": len(targets),
                    }
                )

            self.refresh_global_locations()
            summary = {
                "job_id": jid,
                "scope": scope,
                "processed": processed,
                "rescued": rescued,
                "errors": errors,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            self.db.update_job(jid, status="completed", detail=summary)
            self.events.publish({"type": "job_completed", "job_id": jid, "summary": summary})
            return summary
        except Exception as exc:
            self.db.update_job(jid, status="failed", detail={"error": str(exc)})
            self.events.publish({"type": "job_failed", "job_id": jid, "error": str(exc)})
            raise

    def refuse_all(self, embedding_model_id: str | None = None) -> dict[str, Any]:
        """Instant sub-second re-fusion across entire library after taxonomy.yaml edits (0 Vision GPU calls)."""
        t0 = time.perf_counter()
        self.cfg.reload_taxonomy()
        self.registry.refresh_prompt_caches()
        self._refresh_global_trips()

        emb_id = embedding_model_id or self.cfg.active_models["embedding"]
        probe_sum = self.retrain_personal_probe(emb_id)
        rows = [p for p in self.db.list_all_photos_metadata() if p["status"] == "indexed"]
        updated = self._refuse_photo_rows(rows, emb_id)
        loc_sum = self.refresh_global_locations()
        res = {
            "status": "ok",
            "embedding_model_id": emb_id,
            "schema_version": self.cfg.schema_version,
            "refused_photos": updated,
            "locations": loc_sum,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        self.events.publish({"type": "refuse_completed", "summary": res})
        return res

    def shadow_reindex(
        self,
        target_embedding_model_id: str,
        activate_on_complete: bool = False,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Compute embeddings & face-crop vectors for a new EmbeddingProvider in the background
        using cached 1280px NVMe working images (0 NAS I/O, 0 SCRFD/OCR re-runs!).
        """
        jid = job_id or f"reindex_{uuid.uuid4().hex[:10]}"
        if job_id is None:
            self.db.create_job(jid, "reindex", model_id=target_embedding_model_id)

        t0 = time.perf_counter()
        try:
            rows = [p for p in self.db.list_all_photos_metadata() if p["status"] == "indexed"]
            self.db.update_job(jid, total_items=len(rows), processed_items=0)
            self.events.publish(
                {
                    "type": "job_progress",
                    "job_id": jid,
                    "stage": "overall",
                    "processed": 0,
                    "total": len(rows),
                }
            )

            def _on_reindex_progress(done_cnt: int, tot_cnt: int) -> None:
                if done_cnt % 5 == 0 or done_cnt == tot_cnt:
                    self.db.update_job(jid, processed_items=done_cnt)
                    self.events.publish(
                        {
                            "type": "job_progress",
                            "job_id": jid,
                            "stage": "overall",
                            "processed": done_cnt,
                            "total": tot_cnt,
                        }
                    )

            done, _ = self._run_prefetched_gpu_batch(
                rows,
                on_item=lambda p_row, rgb: self.infer_single_photo(
                    p_row,
                    embedding_model_id=target_embedding_model_id,
                    apply_tags_to_active=False,
                    predecoded_work_rgb=rgb,
                ),
                should_cancel=lambda: self.is_cancelled(jid),
                on_progress=_on_reindex_progress,
            )

            if activate_on_complete:
                self.cfg.models["active_models"]["embedding"] = target_embedding_model_id
                self._refuse_photo_rows(rows, target_embedding_model_id)

            res = {
                "job_id": jid,
                "target_embedding_model_id": target_embedding_model_id,
                "shadow_indexed_photos": done,
                "activated": activate_on_complete,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            self.db.update_job(jid, status="completed", detail=res)
            self.events.publish({"type": "job_completed", "job_id": jid, "summary": res})
            return res
        except Exception as exc:
            self.db.update_job(jid, status="failed", detail={"error": str(exc)})
            self.events.publish({"type": "job_failed", "job_id": jid, "error": str(exc)})
            raise

    def drain_vlm_review_queue(self, limit: int = 100) -> dict[str, Any]:
        """Gate 3: Lazy-load VLM only when enabled & ambiguous queue non-empty, then immediately unload."""
        verifier = self.registry.get_verifier_provider()
        if not getattr(verifier, "enabled", False):
            queued = self.db.fetch_queued_reviews(limit=1)
            return {"status": "disabled", "pending_in_queue": len(queued)}

        items = self.db.fetch_queued_reviews(limit=limit)
        if not items:
            return {"status": "empty", "reviewed": 0}

        expand_ratio = float(
            self.cfg.taxonomy["face_gates"]["gate1_geometry"].get("crop_expand_ratio", 1.85)
        )
        reviewed = 0
        affected_pids: set[str] = set()
        try:
            for item in items:
                pid = item["photo_id"]
                p_row = self.db.get_photo(pid)
                if not p_row or not p_row.get("work_img_path"):
                    self.db.complete_review(item["id"], "failed", {"error": "missing_work_image"})
                    continue
                bbox = json.loads(item["crop_bbox_json"])
                with Image.open(p_row["work_img_path"]) as raw_w:
                    w_img = raw_w.convert("RGB")
                    c_img = expand_and_crop_face(w_img, bbox, expand_ratio=expand_ratio)
                    vres = verifier.verify_face_crop(w_img, c_img)

                existing_vlm = (
                    self.db.get_signals_for_photo(pid).get("vlm_gate3", {}).get("payload", {})
                )
                by_bbox = existing_vlm.get("by_bbox", {})
                by_bbox[item["crop_bbox_json"]] = vres.to_dict()
                self.db.save_signal(pid, "vlm_gate3", verifier.model_id, {"by_bbox": by_bbox})
                self.db.complete_review(item["id"], "done", vres.to_dict())
                affected_pids.add(pid)
                reviewed += 1
        finally:
            verifier.unload()

        if affected_pids:
            all_meta = [
                p for p in self.db.list_all_photos_metadata() if p["photo_id"] in affected_pids
            ]
            self._refuse_photo_rows(all_meta, self.cfg.active_models["embedding"])

        return {"status": "ok", "reviewed": reviewed, "photos_updated": len(affected_pids)}
