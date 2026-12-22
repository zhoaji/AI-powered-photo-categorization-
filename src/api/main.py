"""FastAPI Entrypoint for Decoupled Local NAS Photo Classification System."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from src.api.schemas import (
    HealthResponse,
    PaginatedPhotosResponse,
    PhotoSummaryDTO,
    ReindexRequest,
    ScanRequest,
    TagDTO,
    TagPatchRequest,
)
from src.core.config import AppConfig, load_config
from src.core.db import PhotoDatabase
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry
from src.worker.pipeline import PhotoPipeline


def _read_meminfo_gib() -> dict[str, float]:
    info: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                k, v = line.split(":", 1)
                info[k.rstrip(":")] = round(int(v.strip().split()[0]) / 1024 / 1024, 2)
    except Exception:
        pass
    return info


def create_app(cfg: AppConfig | None = None) -> FastAPI:
    app_cfg = cfg or load_config()
    db = PhotoDatabase(app_cfg.resolve_path(app_cfg.runtime["db_path"]))
    vectors = VectorStore(app_cfg.resolve_path(app_cfg.runtime["lancedb_dir"]))
    registry = ModelRegistry(app_cfg)
    pipeline = PhotoPipeline(app_cfg, db, vectors, registry)

    app = FastAPI(
        title="Local NAS Photo Classifier API",
        version="1.0.0",
        description="Decoupled high-precision 9-category photo classification & semantic search service",
    )
    app.state.cfg = app_cfg
    app.state.db = db
    app.state.vectors = vectors
    app.state.registry = registry
    app.state.pipeline = pipeline

    @app.get("/api/v1/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            schema_version=app_cfg.schema_version,
            unified_memory=_read_meminfo_gib(),
            tag_counts=db.get_tag_statistics(),
            models_runtime=registry.status_summary(),
        )

    @app.get("/api/v1/categories")
    def list_categories() -> dict[str, Any]:
        cats = list(app_cfg.taxonomy.get("categories", {}).keys())
        return {
            "categories": cats,
            "counts": db.get_tag_statistics(),
        }

    @app.post("/api/v1/jobs/scan")
    def submit_scan(req: ScanRequest, bg: BackgroundTasks) -> dict[str, Any]:
        target = Path(req.target_path)
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Directory not found: {req.target_path}")
        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "scan", target_path=str(target))
        if req.run_async:
            bg.add_task(pipeline.run_scan_and_classify, str(target), job_id)
            return {"job_id": job_id, "status": "running"}
        return pipeline.run_scan_and_classify(str(target), job_id)

    @app.get("/api/v1/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/v1/photos", response_model=PaginatedPhotosResponse)
    def list_photos(
        tags: str | None = Query(default=None, description="Comma-separated category tags"),
        match: str = Query(default="all", pattern="^(all|any)$"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=50, ge=1, le=200),
    ) -> PaginatedPhotosResponse:
        tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None
        res = db.query_photos(tags=tag_list, match=match, page=page, page_size=page_size)
        dtos = [
            PhotoSummaryDTO(
                photo_id=item["photo_id"],
                width=item["width"],
                height=item["height"],
                taken_at=item["taken_at"],
                gps_lat=item["gps_lat"],
                gps_lon=item["gps_lon"],
                trip_id=item["trip_id"],
                file_paths=item["file_paths"],
                tags=[TagDTO(**t) for t in item["tags"]],
                thumbnail_url=f"/api/v1/photos/{item['photo_id']}/thumbnail",
            )
            for item in res["items"]
        ]
        return PaginatedPhotosResponse(
            total=res["total"],
            page=res["page"],
            page_size=res["page_size"],
            items=dtos,
        )

    @app.get("/api/v1/photos/{photo_id}")
    def get_photo_detail(photo_id: str) -> dict[str, Any]:
        photo = db.get_photo(photo_id)
        if not photo:
            raise HTTPException(status_code=404, detail="Photo not found")
        return {
            "photo_id": photo["photo_id"],
            "width": photo["width"],
            "height": photo["height"],
            "mime_type": photo["mime_type"],
            "taken_at": photo["taken_at"],
            "gps_lat": photo["gps_lat"],
            "gps_lon": photo["gps_lon"],
            "has_camera_exif": bool(photo["has_camera_exif"]),
            "trip_id": photo["trip_id"],
            "status": photo["status"],
            "files": photo["files"],
            "tags": [t for t in photo["tags"] if t["state"] == "active"],
            "rejected_overrides": [t for t in photo["tags"] if t["state"] == "rejected"],
            "thumbnail_url": f"/api/v1/photos/{photo_id}/thumbnail",
        }

    @app.get("/api/v1/photos/{photo_id}/thumbnail")
    def get_photo_thumbnail(photo_id: str) -> FileResponse:
        photo = db.get_photo(photo_id)
        if not photo or not photo.get("thumb_path") or not Path(photo["thumb_path"]).exists():
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        return FileResponse(photo["thumb_path"], media_type="image/webp")

    @app.patch("/api/v1/photos/{photo_id}/tags")
    def patch_photo_tags(photo_id: str, req: TagPatchRequest) -> dict[str, Any]:
        photo = db.get_photo(photo_id)
        if not photo:
            raise HTTPException(status_code=404, detail="Photo not found")
        for upd in req.updates:
            db.set_user_tag_override(
                photo_id=photo_id,
                tag=upd.tag,
                state=upd.state,
                schema_version=app_cfg.schema_version,
                note=upd.note,
            )
        updated = db.get_photo(photo_id)
        assert updated is not None
        return {
            "photo_id": photo_id,
            "active_tags": [t for t in updated["tags"] if t["state"] == "active"],
            "rejected_overrides": [t for t in updated["tags"] if t["state"] == "rejected"],
        }

    @app.post("/api/v1/admin/refuse")
    def admin_refuse() -> dict[str, Any]:
        return pipeline.refuse_all()

    @app.post("/api/v1/admin/reindex")
    def admin_shadow_reindex(req: ReindexRequest, bg: BackgroundTasks) -> dict[str, Any]:
        if req.target_embedding_model_id not in app_cfg.models["providers"]:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model_id '{req.target_embedding_model_id}' in models.yaml",
            )
        job_id = f"reindex_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "reindex", model_id=req.target_embedding_model_id)
        if req.run_async:
            bg.add_task(
                pipeline.shadow_reindex,
                req.target_embedding_model_id,
                req.activate_on_complete,
                job_id,
            )
            return {"job_id": job_id, "status": "running"}
        return pipeline.shadow_reindex(
            req.target_embedding_model_id, req.activate_on_complete, job_id
        )

    @app.get("/api/v1/search")
    def semantic_search(
        q: str = Query(..., min_length=1, description="Natural language search query"),
        top_k: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        emb_id = app_cfg.active_models["embedding"]
        emb_prov = registry.get_embedding_provider(emb_id)
        q_vec = emb_prov.embed_texts([q])[0]
        hits = vectors.search(emb_id, q_vec, top_k=top_k)
        enriched = []
        for h in hits:
            p = db.get_photo(h["photo_id"])
            if not p:
                continue
            active_files = [f["file_path"] for f in p["files"] if not f["is_missing"]]
            if not active_files:
                continue
            enriched.append(
                {
                    "photo_id": h["photo_id"],
                    "similarity": h["similarity"],
                    "file_paths": active_files,
                    "tags": [t["tag"] for t in p["tags"] if t["state"] == "active"],
                    "thumbnail_url": f"/api/v1/photos/{h['photo_id']}/thumbnail",
                }
            )
        return {"query": q, "count": len(enriched), "results": enriched}

    return app


app = create_app()
