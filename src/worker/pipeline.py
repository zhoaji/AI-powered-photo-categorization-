"""Two-Pass NAS Photo Classification Pipeline, Person Identity Clustering, Instant Re-Fusion, and Shadow Model Re-Indexing."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.core.calibration import LinearProbeCalibrator
from src.core.config import AppConfig
from src.core.db import PhotoDatabase
from src.core.fusion import FusionEngine
from src.core.location_cluster import compute_library_locations
from src.core.person_cluster import SFaceIdentityExtractor
from src.core.scanner import NASScanner
from src.core.thumbnails import crop_upper_sky_region, expand_and_crop_face
from src.core.trip_cluster import compute_homes_and_trips
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry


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
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.vectors = vectors
        self.registry = registry
        self.scanner = NASScanner(cfg, db)
        self.calibrator = LinearProbeCalibrator(cfg.resolve_path(cfg.runtime["models_dir"]))
        self.fusion = FusionEngine(cfg, calibrator=self.calibrator)
        self.person_extractor = SFaceIdentityExtractor(
            models_dir=cfg.resolve_path(cfg.runtime["models_dir"]),
            thumbs_dir=cfg.resolve_path(cfg.runtime["thumbs_dir"]),
        )
        self.events = PipelineEventBus()
        self._last_homes: list[dict[str, Any]] = []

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
        work_img: Image.Image | None,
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
            img_obj = work_img
            opened_here = False
            if img_obj is None and work_path and Path(work_path).is_file():
                img_obj = Image.open(work_path).convert("RGB")
                opened_here = True
            try:
                if img_obj is not None:
                    cached_faces = self.person_extractor.extract_verified_faces(
                        pid, img_obj, accepted_cands
                    )
                    self.db.save_signal(
                        pid, "sface_identities", sface_mid, {"faces": cached_faces}
                    )
                else:
                    cached_faces = []
            finally:
                if opened_here and img_obj is not None:
                    img_obj.close()

        return self.db.assign_photo_faces_and_cluster(pid, cached_faces)

    def infer_single_photo(
        self,
        photo_row: dict[str, Any],
        *,
        embedding_model_id: str | None = None,
        apply_tags_to_active: bool = True,
        force_recompute: bool = False,
    ) -> dict[str, Any]:
        """Run GPU signals extraction (reusing already-computed signals) and optionally apply fused tags."""
        pid = photo_row["photo_id"]
        work_path = photo_row.get("work_img_path")
        if not work_path or not Path(work_path).exists():
            raise FileNotFoundError(f"Working image missing for {pid}: {work_path}")

        emb_id = embedding_model_id or self.cfg.active_models["embedding"]
        face_id = self.cfg.active_models["face"]
        text_id = self.cfg.active_models["text_det"]

        emb_prov = self.registry.get_embedding_provider(emb_id)
        face_prov = self.registry.get_face_provider(face_id)
        text_prov = self.registry.get_text_det_provider(text_id)

        fg_cfg = self.cfg.taxonomy["face_gates"]
        gate1_cfg = fg_cfg["gate1_geometry"]
        expand_ratio = float(gate1_cfg.get("crop_expand_ratio", 1.85))

        with Image.open(work_path) as raw_work:
            work_img = raw_work.convert("RGB")

        # 1. Face Gate 1 detection (reused across embedding model upgrades!)
        if force_recompute or not self.db.has_signal(pid, "face_gate1", face_id):
            face_sig = face_prov.detect(work_img, gate1_cfg)
            face_payload = face_sig.to_dict()
            self.db.save_signal(pid, "face_gate1", face_id, face_payload)
        else:
            face_payload = self.db.get_signals_for_photo(pid, {"face_gate1": face_id})["face_gate1"]["payload"]

        # 2. Text layout detection (reused across embedding model upgrades!)
        if force_recompute or not self.db.has_signal(pid, "text_det", text_id):
            ocr_target_img = work_img
            if (
                photo_row.get("is_long_image")
                and photo_row.get("upper_img_path")
                and Path(photo_row["upper_img_path"]).exists()
            ):
                with Image.open(photo_row["upper_img_path"]) as u_img:
                    ocr_target_img = u_img.convert("RGB")
            text_sig = text_prov.detect_layout(ocr_target_img)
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
            batch_imgs: list[Image.Image] = [work_img, crop_upper_sky_region(work_img, 0.65)]
            has_upper = bool(
                photo_row.get("upper_img_path") and Path(photo_row["upper_img_path"]).exists()
            )
            has_mid = bool(
                photo_row.get("mid_img_path") and Path(photo_row["mid_img_path"]).exists()
            )
            if has_upper:
                with Image.open(photo_row["upper_img_path"]) as ui:
                    batch_imgs.append(ui.convert("RGB"))
            if has_mid:
                with Image.open(photo_row["mid_img_path"]) as mi:
                    batch_imgs.append(mi.convert("RGB"))

            for cand in gate1_passed:
                batch_imgs.append(
                    expand_and_crop_face(work_img, cand["bbox_xyxy"], expand_ratio=expand_ratio)
                )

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

        # Optional Gate 3 / 9-Category VLM Assist for untagged or borderline photos
        verifier = self.registry.get_verifier_provider()
        if getattr(verifier, "enabled", False):
            assist_mode = str(getattr(verifier, "assist_mode", "untagged_and_borderline")).lower()
            borderline_thresh = float(getattr(verifier, "borderline_conf_thresh", 0.72))
            max_conf = max((float(t["confidence"]) for t in applied), default=0.0)
            should_assist = (
                assist_mode == "all"
                or (
                    assist_mode == "untagged_and_borderline"
                    and (len(applied) == 0 or max_conf < borderline_thresh)
                )
            )
            if should_assist and (
                force_recompute or not self.db.has_signal(pid, "vlm_classify", verifier.model_id)
            ):
                try:
                    vlm_res = verifier.classify_photo_9cat(
                        work_img,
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

        active_tag_names = {t["tag"] for t in applied}
        face_count = self._sync_person_clusters_for_photo(
            pid=pid,
            work_img=work_img,
            work_path=work_path,
            gate1_passed=gate1_passed,
            gate2_reports=decision.gate2_face_reports,
            active_tag_names=active_tag_names,
            force_reextract=force_recompute,
        )

        for bbox in decision.ambiguous_crops_for_vlm:
            self.db.enqueue_review(pid, "face_crop_ambiguous", bbox)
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

    def run_scan_and_classify(
        self, target_dir: str | Path, job_id: str | None = None
    ) -> dict[str, Any]:
        """Full Two-Pass NAS folder scan & classification."""
        jid = job_id or f"scan_{uuid.uuid4().hex[:10]}"
        if job_id is None:
            self.db.create_job(jid, "scan", target_path=str(target_dir))

        t0 = time.perf_counter()
        try:
            self.events.publish({"type": "job_progress", "job_id": jid, "stage": "pass1_scan", "processed": 0, "total": 0})
            scan_sum = self.scanner.scan_pass1(target_dir)
            trip_sum = self._refresh_global_trips()
            self.refresh_global_locations()
            self.events.publish(
                {
                    "type": "scan_pass1_done",
                    "job_id": jid,
                    "discovered": scan_sum.discovered_files,
                    "newly_queued": scan_sum.newly_queued_for_gpu,
                }
            )

            all_photos = self.db.list_all_photos_metadata()
            emb_id = self.cfg.active_models["embedding"]
            to_process = [
                p
                for p in all_photos
                if p["status"] != "error"
                and (
                    p["status"] == "pending"
                    or not self.db.has_signal(p["photo_id"], "face_crop_embeddings", emb_id)
                )
            ]

            self.db.update_job(jid, total_items=len(to_process), processed_items=0)
            self.events.publish(
                {
                    "type": "job_progress",
                    "job_id": jid,
                    "stage": "pass2_gpu",
                    "processed": 0,
                    "total": len(to_process),
                }
            )
            processed = 0
            infer_errors = 0

            for p_row in to_process:
                try:
                    self.infer_single_photo(p_row)
                except Exception as exc:
                    infer_errors += 1
                    self.db.mark_photo_status(p_row["photo_id"], "error", str(exc))
                processed += 1
                if processed % 3 == 0 or processed == len(to_process):
                    self.db.update_job(jid, processed_items=processed)
                    self.events.publish(
                        {
                            "type": "job_progress",
                            "job_id": jid,
                            "stage": "pass2_gpu",
                            "processed": processed,
                            "total": len(to_process),
                        }
                    )

            already_done = [
                p
                for p in all_photos
                if p["status"] == "indexed" and p["photo_id"] not in {x["photo_id"] for x in to_process}
            ]
            if already_done:
                self._refuse_photo_rows(already_done, emb_id)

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
            }
            self.db.update_job(jid, status="completed", detail=summary)
            self.events.publish({"type": "job_completed", "job_id": jid, "summary": summary})
            return summary
        except Exception as exc:
            self.db.update_job(jid, status="failed", detail={"error": str(exc)})
            self.events.publish({"type": "job_failed", "job_id": jid, "error": str(exc)})
            raise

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
            all_meta = [p for p in self.db.list_all_photos_metadata() if p["status"] != "error"]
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
                    "stage": "reanalyze_gpu",
                    "processed": 0,
                    "total": len(targets),
                }
            )

            processed = 0
            errors = 0
            for p_row in targets:
                try:
                    self.infer_single_photo(p_row, force_recompute=True)
                except Exception as exc:
                    errors += 1
                    self.db.mark_photo_status(p_row["photo_id"], "error", str(exc))
                processed += 1
                if processed % 3 == 0 or processed == len(targets):
                    self.db.update_job(jid, processed_items=processed)
                    self.events.publish(
                        {
                            "type": "job_progress",
                            "job_id": jid,
                            "stage": "reanalyze_gpu",
                            "processed": processed,
                            "total": len(targets),
                        }
                    )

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

    def refuse_all(self, embedding_model_id: str | None = None) -> dict[str, Any]:
        """Instant sub-second re-fusion across entire library after taxonomy.yaml edits (0 Vision GPU calls)."""
        t0 = time.perf_counter()
        self.cfg.reload_taxonomy()
        self.registry.refresh_prompt_caches()
        self._refresh_global_trips()

        emb_id = embedding_model_id or self.cfg.active_models["embedding"]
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
                    "stage": f"reindex_{target_embedding_model_id}",
                    "processed": 0,
                    "total": len(rows),
                }
            )

            done = 0
            for p_row in rows:
                self.infer_single_photo(
                    p_row,
                    embedding_model_id=target_embedding_model_id,
                    apply_tags_to_active=False,
                )
                done += 1
                if done % 5 == 0 or done == len(rows):
                    self.db.update_job(jid, processed_items=done)
                    self.events.publish(
                        {
                            "type": "job_progress",
                            "job_id": jid,
                            "stage": f"reindex_{target_embedding_model_id}",
                            "processed": done,
                            "total": len(rows),
                        }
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
