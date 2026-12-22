"""Two-Pass NAS Photo Classification Pipeline, Instant Re-Fusion, and Shadow Model Re-Indexing."""

from __future__ import annotations

import json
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
from src.core.scanner import NASScanner
from src.core.thumbnails import crop_upper_sky_region, expand_and_crop_face
from src.core.trip_cluster import compute_homes_and_trips
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry


class PhotoPipeline:
    """
    Orchestrates Pass 1 (dedup + EXIF + multi-home trip sessions) and
    Pass 2 (shared-CUDA-context GPU inference + 3-gate anti-false-positive fusion).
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

    def _refresh_global_trips(self) -> dict[str, Any]:
        all_meta = self.db.list_all_photos_metadata()
        travel_cfg = self.cfg.taxonomy.get("travel_rules", {})
        cluster_res = compute_homes_and_trips(all_meta, travel_cfg)
        self.db.replace_trips_and_assignments(
            cluster_res["trips"], cluster_res["photo_to_trip"]
        )
        return {
            "homes_detected": len(cluster_res["homes"]),
            "trips_detected": len(cluster_res["trips"]),
            "trip_photos_assigned": len(cluster_res["photo_to_trip"]),
        }

    def infer_single_photo(
        self,
        photo_row: dict[str, Any],
        *,
        embedding_model_id: str | None = None,
        apply_tags_to_active: bool = True,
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
        if not self.db.has_signal(pid, "face_gate1", face_id):
            face_sig = face_prov.detect(work_img, gate1_cfg)
            face_payload = face_sig.to_dict()
            self.db.save_signal(pid, "face_gate1", face_id, face_payload)
        else:
            face_payload = self.db.get_signals_for_photo(pid, {"face_gate1": face_id})["face_gate1"]["payload"]

        # 2. Text layout detection (reused across embedding model upgrades!)
        if not self.db.has_signal(pid, "text_det", text_id):
            # For ultra-long images, detect text layout on the upper/mid readable slice rather than squashed height
            ocr_target_img = work_img
            if photo_row.get("is_long_image") and photo_row.get("upper_img_path") and Path(photo_row["upper_img_path"]).exists():
                with Image.open(photo_row["upper_img_path"]) as u_img:
                    ocr_target_img = u_img.convert("RGB")
            text_sig = text_prov.detect_layout(ocr_target_img)
            self.db.save_signal(pid, "text_det", text_id, text_sig.to_dict())

        # 3. Batched Vision Embedding pass: [full_img, sky_upper_crop, (upper_slice, mid_slice), *gate1_face_crops]
        global_vec = self.vectors.get_embedding(emb_id, pid)
        need_emb = (
            global_vec is None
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

            gate1_passed = [c for c in face_payload.get("candidates", []) if c.get("passed_gate1")]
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
        for bbox in decision.ambiguous_crops_for_vlm:
            self.db.enqueue_review(pid, "face_crop_ambiguous", bbox)
        self.db.mark_photo_status(pid, "indexed")

        return {
            "photo_id": pid,
            "tags": [t["tag"] for t in applied],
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
            # Pass 1: File discovery, blake3 dedup, EXIF, 1280px cache + Global Multi-Home Trip Clustering
            scan_sum = self.scanner.scan_pass1(target_dir)
            trip_sum = self._refresh_global_trips()

            # Pass 2: GPU Inference & Fusion on pending or active-model-missing photos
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
            processed = 0
            infer_errors = 0

            for p_row in to_process:
                try:
                    self.infer_single_photo(p_row)
                except Exception as exc:
                    infer_errors += 1
                    self.db.mark_photo_status(p_row["photo_id"], "error", str(exc))
                processed += 1
                if processed % 10 == 0 or processed == len(to_process):
                    self.db.update_job(jid, processed_items=processed)

            # Also re-fuse already-indexed photos whose trip_id might have updated in Pass 1!
            already_done = [
                p
                for p in all_photos
                if p["status"] == "indexed" and p["photo_id"] not in {x["photo_id"] for x in to_process}
            ]
            if already_done:
                self._refuse_photo_rows(already_done, emb_id)

            # Drain Gate 3 VLM review queue if enabled
            vlm_sum = self.drain_vlm_review_queue()

            elapsed = round(time.perf_counter() - t0, 2)
            summary = {
                "job_id": jid,
                "elapsed_sec": elapsed,
                "pass1_scan": {
                    "discovered": scan_sum.discovered_files,
                    "unchanged_skipped": scan_sum.unchanged_skipped,
                    "dedup_reused_0_gpu": scan_sum.dedup_reused_without_gpu,
                    "newly_queued": scan_sum.newly_queued_for_gpu,
                    "decode_errors": scan_sum.errors,
                    "missing_reconcile": scan_sum.missing_reconcile,
                },
                "pass1_trips": trip_sum,
                "pass2_gpu_processed": processed,
                "pass2_errors": infer_errors,
                "gate3_vlm": vlm_sum,
            }
            self.db.update_job(jid, status="completed", detail=summary)
            return summary
        except Exception as exc:
            self.db.update_job(jid, status="failed", detail={"error": str(exc)})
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
                },
            )
            decision = self.fusion.fuse_photo(
                photo_row=p_row,
                global_vec=g_vec,
                signals=signals,
                emb_prov=emb_prov,
            )
            self.db.apply_fused_tags(
                pid, decision.predicted_tags, schema_version=self.cfg.schema_version
            )
            count += 1
        return count

    def refuse_all(self, embedding_model_id: str | None = None) -> dict[str, Any]:
        """Instant sub-second re-fusion across entire library after taxonomy.yaml edits (0 Vision GPU calls)."""
        t0 = time.perf_counter()
        self.cfg.reload()
        self.registry.refresh_prompt_caches()
        self._refresh_global_trips()

        emb_id = embedding_model_id or self.cfg.active_models["embedding"]
        rows = [p for p in self.db.list_all_photos_metadata() if p["status"] == "indexed"]
        updated = self._refuse_photo_rows(rows, emb_id)
        return {
            "status": "ok",
            "embedding_model_id": emb_id,
            "schema_version": self.cfg.schema_version,
            "refused_photos": updated,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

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
        rows = [p for p in self.db.list_all_photos_metadata() if p["status"] == "indexed"]
        self.db.update_job(jid, total_items=len(rows), processed_items=0)

        done = 0
        for p_row in rows:
            self.infer_single_photo(
                p_row,
                embedding_model_id=target_embedding_model_id,
                apply_tags_to_active=False,
            )
            done += 1
            if done % 10 == 0 or done == len(rows):
                self.db.update_job(jid, processed_items=done)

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
        return res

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
