"""FastAPI Entrypoint for Decoupled Local NAS Photo Classification System & Merged Photo Studio Web UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    AddFolderRequest,
    AssignPhotoLocationRequest,
    BatchTagPatchRequest,
    CancelJobRequest,
    HealthResponse,
    MergeLocationsRequest,
    MergePersonsRequest,
    PaginatedPhotosResponse,
    PhotoIdsRequest,
    PhotoSummaryDTO,
    ReanalyzeStudioRequest,
    ReindexRequest,
    RenameLocationRequest,
    RenamePersonRequest,
    ResolveDuplicatesRequest,
    ScanRequest,
    TagDTO,
    TagPatchRequest,
    VLMAnalyzeRequest,
    VLMToggleRequest,
)
from src.core.config import AppConfig, load_config
from src.core.db import PhotoDatabase
from src.core.scanner import EXTRA_IGNORED_DIRS, NON_IMAGE_SKIP_EXTS, normalize_fs_path
from src.core.thumbnails import ensure_quick_preview, ensure_quick_thumbnail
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


def _make_asset_cache_middleware(inner_app: Any) -> Any:
    """Pure zero-overhead ASGI header middleware (avoids Starlette BaseHTTPMiddleware stream buffering)."""
    no_store_headers = [
        (b"cache-control", b"no-store, no-cache, must-revalidate, max-age=0"),
        (b"pragma", b"no-cache"),
    ]
    immutable_header = (b"cache-control", b"public, max-age=604800, immutable")

    async def _asgi_wrapper(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await inner_app(scope, receive, send)
            return
        path: str = scope.get("path", "")
        is_dev_asset = path == "/" or path.startswith("/css/") or path.startswith("/js/")
        is_media_asset = path.startswith("/media/")
        if not is_dev_asset and not is_media_asset:
            await inner_app(scope, receive, send)
            return

        async def _send_with_cache(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                raw_headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() not in (b"cache-control", b"pragma")
                ]
                if is_dev_asset:
                    raw_headers.extend(no_store_headers)
                elif is_media_asset and message.get("status", 200) in (200, 304):
                    raw_headers.append(immutable_header)
                message = {**message, "headers": raw_headers}
            await send(message)

        await inner_app(scope, receive, _send_with_cache)

    return _asgi_wrapper


def create_app(cfg: AppConfig | None = None) -> FastAPI:
    app_cfg = cfg or load_config()
    thumbs_dir = app_cfg.resolve_path(app_cfg.runtime["thumbs_dir"])
    work_cache_dir = app_cfg.resolve_path(app_cfg.runtime["work_cache_dir"])
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    work_cache_dir.mkdir(parents=True, exist_ok=True)
    thumbs_prefix = str(thumbs_dir.resolve()).rstrip("/") + "/"

    db = PhotoDatabase(app_cfg.resolve_path(app_cfg.runtime["db_path"]))
    vectors = VectorStore(app_cfg.resolve_path(app_cfg.runtime["lancedb_dir"]))
    registry = ModelRegistry(app_cfg)
    pipeline = PhotoPipeline(app_cfg, db, vectors, registry)

    lazy_media_sem = asyncio.Semaphore(6)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        # Auto-clean orphaned 'running' jobs, purge unmounted folder remnants, & sync locations on server startup
        try:
            with db.transaction() as conn:
                conn.execute("UPDATE jobs SET status = 'interrupted' WHERE status = 'running'")
            db.purge_unmounted_files()
            pipeline._refresh_global_trips()
            pipeline.refresh_global_locations()
        except Exception:
            pass
        yield

    app = FastAPI(
        title="Local NAS Photo Classifier & Studio API",
        version="2.0.0",
        description="Decoupled high-precision 9-category photo classification, person clustering & semantic search studio",
        lifespan=_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.cfg = app_cfg
    app.state.db = db
    app.state.vectors = vectors
    app.state.registry = registry
    app.state.pipeline = pipeline

    # ==================================================================
    # 1. Core Decoupled v1 REST API (100% Contract-Preserved)
    # ==================================================================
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
        resolved = target.resolve()
        db.add_or_get_folder(str(resolved), resolved.name)
        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "scan", target_path=str(resolved))
        if req.run_async:
            bg.add_task(pipeline.run_scan_and_classify, str(resolved), job_id)
            return {"job_id": job_id, "status": "running"}
        return pipeline.run_scan_and_classify(str(resolved), job_id)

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
        exif_obj: dict[str, Any] = {}
        if photo.get("exif_json"):
            try:
                exif_obj = json.loads(photo["exif_json"])
            except Exception:
                exif_obj = {}

        active_files = [f for f in photo["files"] if not f["is_missing"]] or photo["files"]
        live_vid = next((f.get("live_video_path") for f in active_files if f.get("live_video_path")), None)
        is_live = bool(live_vid and Path(live_vid).is_file())
        file_size = int(active_files[0].get("file_size") or 0) if active_files else 0
        faces = db.get_photo_faces(photo_id)

        return {
            "photo_id": photo["photo_id"],
            "width": photo["width"],
            "height": photo["height"],
            "mime_type": photo["mime_type"],
            "taken_at": photo["taken_at"],
            "gps_lat": photo["gps_lat"],
            "gps_lon": photo["gps_lon"],
            "has_camera_exif": bool(photo["has_camera_exif"]),
            "exif": exif_obj,
            "trip_id": photo["trip_id"],
            "location": photo.get("location"),
            "status": photo["status"],
            "is_trashed": bool(photo.get("is_trashed")),
            "is_live": is_live,
            "has_live_video": is_live,
            "file_size": file_size,
            "files": photo["files"],
            "faces": faces,
            "tags": [t for t in photo["tags"] if t["state"] == "active"],
            "rejected_overrides": [t for t in photo["tags"] if t["state"] == "rejected"],
            "thumbnail_url": f"/api/v1/photos/{photo_id}/thumbnail",
            "preview_url": f"/api/v1/photos/{photo_id}/preview",
            "live_url": f"/api/v1/photos/{photo_id}/live" if is_live else None,
        }

    @app.get("/api/v1/photos/{photo_id}/thumbnail")
    async def get_photo_thumbnail(photo_id: str) -> FileResponse:
        fast_path = thumbs_dir / photo_id[:2] / f"{photo_id}_thumb.webp"
        if fast_path.is_file():
            return FileResponse(
                fast_path,
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=604800, immutable"},
            )
        thumb_path = db.get_photo_thumb_path(photo_id)
        if thumb_path and Path(thumb_path).is_file():
            return FileResponse(
                thumb_path,
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=604800, immutable"},
            )

        # Lazy on-demand thumbnail generation for unscanned photos so users can view photos immediately!
        src_file = db.get_photo_primary_file_path(photo_id)
        if src_file and Path(src_file).is_file():
            async with lazy_media_sem:
                if not fast_path.is_file():
                    try:
                        w, h, mime = await asyncio.to_thread(
                            ensure_quick_thumbnail,
                            src_file,
                            fast_path,
                            int(app_cfg.runtime.get("thumb_max_edge", 384)),
                        )
                        db.update_lazy_media_cache(
                            photo_id,
                            width=w,
                            height=h,
                            mime_type=mime,
                            thumb_path=str(fast_path),
                        )
                    except Exception as exc:
                        raise HTTPException(status_code=404, detail=f"Thumbnail decode failed: {exc}") from exc
            if fast_path.is_file():
                return FileResponse(
                    fast_path,
                    media_type="image/webp",
                    headers={"Cache-Control": "public, max-age=604800, immutable"},
                )

        raise HTTPException(status_code=404, detail="Thumbnail not found")

    @app.get("/api/v1/photos/{photo_id}/preview")
    async def get_photo_preview(photo_id: str) -> FileResponse:
        sub = photo_id[:2]
        work_fast = work_cache_dir / sub / f"{photo_id}_work.webp"
        if work_fast.is_file():
            return FileResponse(
                work_fast,
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=604800, immutable"},
            )
        media_paths = db.get_photo_preview_paths(photo_id)
        if media_paths is None:
            raise HTTPException(status_code=404, detail="Photo not found")
        if media_paths[0] and Path(media_paths[0]).is_file():
            return FileResponse(
                media_paths[0],
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=604800, immutable"},
            )

        # Lazy on-demand 1280px WebP preview generation (supports JPEG, PNG, HEIC, RAW cleanly in browser!)
        src_file = db.get_photo_primary_file_path(photo_id)
        if src_file and Path(src_file).is_file():
            async with lazy_media_sem:
                if not work_fast.is_file():
                    try:
                        w, h, mime = await asyncio.to_thread(
                            ensure_quick_preview,
                            src_file,
                            work_fast,
                            int(app_cfg.runtime.get("work_max_edge", 1280)),
                            float(app_cfg.runtime.get("long_image_ratio_thresh", 2.2)),
                            int(app_cfg.runtime.get("long_image_min_short_edge", 720)),
                            int(app_cfg.runtime.get("webp_quality", 82)),
                        )
                        db.update_lazy_media_cache(
                            photo_id,
                            width=w,
                            height=h,
                            mime_type=mime,
                            work_img_path=str(work_fast),
                        )
                    except Exception:
                        pass
            if work_fast.is_file():
                return FileResponse(
                    work_fast,
                    media_type="image/webp",
                    headers={"Cache-Control": "public, max-age=604800, immutable"},
                )

        if media_paths[1] and Path(media_paths[1]).is_file():
            return FileResponse(
                media_paths[1],
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=604800, immutable"},
            )
        if src_file and Path(src_file).is_file():
            return FileResponse(src_file)
        raise HTTPException(status_code=404, detail="Preview image not found")

    @app.get("/api/v1/photos/{photo_id}/original")
    def get_photo_original(photo_id: str) -> FileResponse:
        photo = db.get_photo(photo_id)
        if not photo:
            raise HTTPException(status_code=404, detail="Photo not found")
        for f in photo.get("files", []):
            if Path(f["file_path"]).is_file():
                return FileResponse(f["file_path"])
        raise HTTPException(status_code=404, detail="Original file not accessible")

    @app.get("/api/v1/photos/{photo_id}/live")
    def get_photo_live_video(photo_id: str) -> FileResponse:
        photo = db.get_photo(photo_id)
        if not photo:
            raise HTTPException(status_code=404, detail="Photo not found")
        for f in photo.get("files", []):
            lv = f.get("live_video_path")
            if lv and Path(lv).is_file():
                ext = Path(lv).suffix.lower()
                media = "video/mp4" if ext == ".mp4" else "video/quicktime"
                return FileResponse(lv, media_type=media)
        raise HTTPException(status_code=404, detail="Live Photo video not found")

    @app.get("/api/v1/faces/{face_id}/avatar")
    def get_face_avatar(face_id: int) -> FileResponse:
        av = db.get_face_avatar_path(face_id)
        if not av or not Path(av).is_file():
            raise HTTPException(status_code=404, detail="Face avatar not found")
        media = "image/webp" if av.endswith(".webp") else "image/jpeg"
        return FileResponse(av, media_type=media, headers={"Cache-Control": "public, max-age=604800, immutable"})

    @app.patch("/api/v1/photos/{photo_id}/tags")
    def patch_photo_tags(photo_id: str, req: TagPatchRequest) -> dict[str, Any]:
        photo = db.get_photo(photo_id)
        if not photo:
            raise HTTPException(status_code=404, detail="Photo not found")
        need_refuse = False
        touched_doc_or_screen = False
        for upd in req.updates:
            if upd.tag in ("是否手机截图", "文档"):
                touched_doc_or_screen = True
            if upd.state == "auto":
                db.clear_user_tag_override(photo_id, upd.tag)
                need_refuse = True
            else:
                db.set_user_tag_override(
                    photo_id=photo_id,
                    tag=upd.tag,
                    state=upd.state,
                    schema_version=app_cfg.schema_version,
                    note=upd.note,
                )
        pipeline.retrain_personal_probe()
        if need_refuse:
            all_meta = [p for p in db.list_all_photos_metadata() if p["photo_id"] == photo_id]
            if all_meta:
                pipeline._refuse_photo_rows(all_meta, app_cfg.active_models["embedding"])
        if touched_doc_or_screen or need_refuse:
            pipeline.refresh_global_locations()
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
        top_k: int = Query(default=20, ge=1, le=200),
    ) -> dict[str, Any]:
        emb_id = app_cfg.active_models["embedding"]
        emb_prov = registry.get_embedding_provider(emb_id)
        q_vec = emb_prov.embed_texts([q])[0]
        hits = vectors.search(emb_id, q_vec, top_k=top_k)
        enriched = []
        for h in hits:
            p = db.get_photo(h["photo_id"])
            if not p or p.get("is_trashed"):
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

    # ==================================================================
    # 2. Merged Photo Studio Web UI Endpoints (/api/v1/studio/*)
    # ==================================================================
    @app.get("/api/v1/studio/bootstrap")
    def studio_bootstrap() -> dict[str, Any]:
        cats = list(app_cfg.taxonomy.get("categories", {}).keys())
        emb_models = [
            mid
            for mid, mcfg in app_cfg.models.get("providers", {}).items()
            if mcfg.get("type") == "siglip2"
        ]
        persons = db.list_persons()
        for pe in persons:
            av_path = pe.pop("avatar_path", "")
            if av_path and av_path.startswith(thumbs_prefix):
                pe["avatar_url"] = f"/media/thumbs/{av_path[len(thumbs_prefix):]}"
            elif pe.get("avatar_face_id"):
                pe["avatar_url"] = f"/api/v1/faces/{pe['avatar_face_id']}/avatar"
            else:
                pe["avatar_url"] = ""

        locations = db.list_locations()
        for loc in locations:
            cid = loc.get("cover_photo_id") or ""
            if cid and (thumbs_dir / cid[:2] / f"{cid}_thumb.webp").is_file():
                loc["cover_url"] = f"/media/thumbs/{cid[:2]}/{cid}_thumb.webp"
            elif cid:
                loc["cover_url"] = f"/api/v1/photos/{cid}/thumbnail"
            else:
                loc["cover_url"] = ""

        verifier = registry.get_verifier_provider()
        vlm_status = (
            verifier.get_runtime_status()
            if hasattr(verifier, "get_runtime_status")
            else {"enabled": False, "state": "stopped"}
        )
        active_emb = app_cfg.active_models["embedding"]

        return {
            "ok": True,
            "categories": cats,
            "available_embedding_models": emb_models,
            "stats": db.get_studio_stats(),
            "folders": db.list_folders_with_counts(),
            "locations": locations,
            "persons": persons,
            "facets": db.get_studio_facets(),
            "vlm": vlm_status,
            "personal_probe": pipeline.calibrator.get_status(active_emb),
            "health": {
                "schema_version": app_cfg.schema_version,
                "unified_memory": _read_meminfo_gib(),
                "models_runtime": registry.status_summary(),
            },
            "latest_job": db.get_latest_job(),
        }

    @app.get("/api/v1/studio/photos")
    def studio_query_photos(
        tags: str | None = Query(default=None),
        match: str = Query(default="all", pattern="^(all|any)$"),
        untagged: bool = Query(default=False),
        trashed: bool = Query(default=False),
        format_group: str | None = Query(default=None),
        orientation: str | None = Query(default=None),
        ai_status: str | None = Query(default=None),
        min_faces: int = Query(default=0, ge=0),
        date_from: str | None = Query(default=None),
        date_to: str | None = Query(default=None),
        folder_id: int | None = Query(default=None),
        person_ids: str | None = Query(default=None),
        location_id: int | None = Query(default=None),
        unlocated: bool = Query(default=False),
        trip_id: str | None = Query(default=None),
        q: str | None = Query(default=None),
        search_mode: str = Query(default="keyword", pattern="^(keyword|semantic)$"),
        top_k: int = Query(default=60, ge=1, le=300),
        sort_by: str = Query(default="taken_desc"),
        limit: int = Query(default=20000, ge=1, le=50000),
    ) -> dict[str, Any]:
        tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None
        pid_list = (
            [int(x.strip()) for x in person_ids.split(",") if x.strip().isdigit()]
            if person_ids
            else None
        )

        semantic_rank_map: dict[str, float] | None = None
        keyword_q = q.strip() if q and q.strip() else None

        if keyword_q and search_mode == "semantic":
            emb_id = app_cfg.active_models["embedding"]
            emb_prov = registry.get_embedding_provider(emb_id)
            q_vec = emb_prov.embed_texts([keyword_q])[0]
            hits = vectors.search(emb_id, q_vec, top_k=top_k)
            semantic_rank_map = {h["photo_id"]: float(h["similarity"]) for h in hits}
            keyword_q = None  # Rank & filter via SigLIP 2 cosine similarity

        res = db.query_studio_photos(
            tags=tag_list,
            match=match,
            untagged_only=untagged,
            trashed=trashed,
            format_group=format_group,
            orientation=orientation,
            ai_status=ai_status,
            min_faces=min_faces,
            date_from=date_from,
            date_to=date_to,
            folder_id=folder_id,
            person_ids=pid_list,
            location_id=location_id,
            unlocated_only=unlocated,
            trip_id=trip_id,
            keyword_q=keyword_q,
            semantic_rank_map=semantic_rank_map,
            thumbs_dir=thumbs_dir,
            work_cache_dir=work_cache_dir,
            sort_by=sort_by,
            limit=limit,
        )
        return {"ok": True, **res}

    @app.get("/api/v1/studio/fs/browse")
    def studio_browse_fs(path: str | None = Query(default=None)) -> dict[str, Any]:
        home = os.environ.get("HOME", "/home/nvidia")
        raw_target = (path or "").strip() or home
        target = Path(raw_target)
        try:
            exists_dir = target.exists() and target.is_dir()
        except OSError:
            exists_dir = False
        if not exists_dir:
            target = Path(home)
        resolved_str = normalize_fs_path(target)
        resolved = Path(resolved_str)
        parent = str(resolved.parent) if resolved.parent != resolved else None

        valid_exts = {
            e.lower()
            for e in app_cfg.taxonomy.get("scanner", {}).get("supported_image_exts", [])
        }
        ignored_dirs = set(app_cfg.taxonomy.get("scanner", {}).get("ignored_dir_names", [])) | EXTRA_IGNORED_DIRS
        is_network_fs = "/gvfs" in resolved_str or "/mnt/nas" in resolved_str

        dirs: list[dict[str, Any]] = []
        direct_images = 0
        truncated = False
        t0 = time.monotonic()

        try:
            with os.scandir(resolved_str) as it:
                for idx, entry in enumerate(it):
                    if idx >= 2500 or (idx % 60 == 0 and (time.monotonic() - t0) >= 0.55):
                        truncated = True
                        break
                    name = entry.name
                    if name.startswith(".") or name in ignored_dirs:
                        continue
                    dot = name.rfind(".")
                    if dot > 0:
                        ext = name[dot:].lower()
                        if ext in valid_exts:
                            direct_images += 1
                            continue
                        if ext in NON_IMAGE_SKIP_EXTS:
                            continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            hint = 0
                            if not is_network_fs and len(dirs) < 60 and (time.monotonic() - t0) < 0.35:
                                try:
                                    with os.scandir(entry.path) as sub_it:
                                        for s_idx, sub in enumerate(sub_it):
                                            if s_idx >= 120:
                                                break
                                            s_dot = sub.name.rfind(".")
                                            if s_dot > 0 and sub.name[s_dot:].lower() in valid_exts:
                                                hint += 1
                                except OSError:
                                    pass
                            dirs.append({"name": name, "path": entry.path, "image_hint_count": hint})
                    except OSError:
                        # Tolerate individual unreachable/stale FUSE/SMB entries without failing the parent browse!
                        continue
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"目录暂时无法读取: {exc}") from exc

        dirs.sort(key=lambda d: d["name"].lower())

        candidate_shortcuts = [
            {"label": "主目录", "path": home},
            {"label": "桌面", "path": f"{home}/Desktop"},
            {"label": "图片 (Pictures)", "path": f"{home}/Pictures"},
            {"label": "内置难例测试集", "path": str(app_cfg.project_root / "tests" / "fixtures" / "hard_cases")},
            {"label": "NAS 挂载 (/mnt)", "path": "/mnt"},
            {"label": "外接存储 (/media)", "path": "/media"},
            {"label": "局域网 SMB (/run/user/1000/gvfs)", "path": "/run/user/1000/gvfs"},
        ]
        shortcuts = [s for s in candidate_shortcuts if Path(s["path"]).exists()]

        return {
            "ok": True,
            "current": resolved_str,
            "parent": parent,
            "direct_images": direct_images,
            "truncated": truncated,
            "dirs": dirs,
            "shortcuts": shortcuts,
        }

    @app.get("/api/v1/studio/folders")
    def studio_list_folders() -> dict[str, Any]:
        return {"ok": True, "folders": db.list_folders_with_counts()}

    @app.post("/api/v1/studio/folders")
    def studio_add_folder(req: AddFolderRequest, bg: BackgroundTasks) -> dict[str, Any]:
        target = Path(req.path.strip())
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"目录不存在或无访问权限: {req.path}")
        resolved_str = normalize_fs_path(target)
        disp_name = os.path.basename(resolved_str.rstrip("/")) or resolved_str
        pipeline.clear_path_cancellation(resolved_str)
        folder = db.add_or_get_folder(resolved_str, disp_name)

        if not req.auto_scan:
            if req.run_async:
                prog = pipeline.mount_folder_progressive(resolved_str, sync_budget_sec=0.45)
                folders_now = db.list_folders_with_counts()
                folder_info = next((f for f in folders_now if f["id"] == folder["id"]), folder)
                return {
                    "ok": True,
                    "folder": folder_info,
                    "auto_scan": False,
                    "status": prog["status"],
                    "background": prog["background"],
                    "job_id": prog["job_id"],
                    "target_path": resolved_str,
                    "discovery": prog["discovery"],
                }

            discovery = pipeline.fast_mount_folder(resolved_str)
            folders_now = db.list_folders_with_counts()
            folder_info = next((f for f in folders_now if f["id"] == folder["id"]), folder)
            return {
                "ok": True,
                "folder": folder_info,
                "auto_scan": False,
                "status": "mounted",
                "background": False,
                "discovery": discovery,
            }

        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "scan", target_path=resolved_str)
        if req.run_async:
            bg.add_task(
                pipeline.run_scan_and_classify,
                resolved_str,
                job_id,
                require_mounted_folder=True,
                scope_to_target_folder=True,
            )
            return {"ok": True, "folder": folder, "auto_scan": True, "job_id": job_id, "status": "running", "target_path": resolved_str}
        summary = pipeline.run_scan_and_classify(
            resolved_str,
            job_id,
            require_mounted_folder=True,
            scope_to_target_folder=True,
        )
        return {"ok": True, "folder": folder, "auto_scan": True, "job_id": job_id, "status": "completed", "summary": summary}

    @app.post("/api/v1/studio/folders/{folder_id}/scan")
    def studio_rescan_folder(
        folder_id: int,
        bg: BackgroundTasks,
        run_async: bool = Query(default=True),
    ) -> dict[str, Any]:
        folder = db.get_folder(folder_id)
        if not folder:
            raise HTTPException(status_code=404, detail="文件夹不存在")
        target = Path(folder["path"])
        if not target.exists():
            raise HTTPException(status_code=400, detail=f"挂载目录当前不可达: {folder['path']}")
        pipeline.clear_path_cancellation(folder["path"])
        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "scan", target_path=folder["path"])
        if run_async:
            bg.add_task(
                pipeline.run_scan_and_classify,
                folder["path"],
                job_id,
                require_mounted_folder=True,
                scope_to_target_folder=True,
            )
            return {"ok": True, "job_id": job_id, "status": "running", "target_path": folder["path"]}
        summary = pipeline.run_scan_and_classify(
            folder["path"],
            job_id,
            require_mounted_folder=True,
            scope_to_target_folder=True,
        )
        return {"ok": True, "job_id": job_id, "status": "completed", "summary": summary}

    @app.post("/api/v1/studio/jobs/cancel")
    def studio_cancel_jobs(req: CancelJobRequest | None = None) -> dict[str, Any]:
        target_jid = req.job_id if req else None
        cancelled = pipeline.cancel_job(target_jid)
        return {"ok": True, "cancelled_jobs": cancelled}

    @app.delete("/api/v1/studio/folders/{folder_id}")
    def studio_remove_folder(folder_id: int) -> dict[str, Any]:
        folder = db.get_folder(folder_id)
        if not folder:
            raise HTTPException(status_code=404, detail="文件夹不存在")

        # 1. Immediately stop/cancel any running scan or AI inference touching this directory!
        cancelled_jobs = pipeline.cancel_jobs_for_path(folder["path"])

        # 2. Unmount directory & completely purge its unshared library records so its photos disappear immediately!
        removed = db.remove_folder(folder_id)
        if not removed:
            raise HTTPException(status_code=404, detail="文件夹不存在")

        # 3. Refresh global trips & location counts
        try:
            pipeline._refresh_global_trips()
            pipeline.refresh_global_locations()
        except Exception:
            pass

        pipeline.events.publish(
            {
                "type": "folder_removed",
                "folder_id": folder_id,
                "cancelled_jobs": cancelled_jobs,
                **removed,
            }
        )
        return {"ok": True, "cancelled_jobs": cancelled_jobs, **removed}

    @app.post("/api/v1/studio/photos/tags/batch")
    def studio_batch_patch_tags(req: BatchTagPatchRequest) -> dict[str, Any]:
        for pid in req.photo_ids:
            db.set_user_tag_override(
                photo_id=pid,
                tag=req.tag,
                state=req.state,
                schema_version=app_cfg.schema_version,
                note=req.note,
            )
        if req.tag in ("是否手机截图", "文档"):
            pipeline.refresh_global_locations()
        probe_info = pipeline.retrain_personal_probe()
        return {
            "ok": True,
            "updated": len(req.photo_ids),
            "tag": req.tag,
            "state": req.state,
            "personal_probe": probe_info,
        }

    @app.post("/api/v1/studio/photos/trash")
    def studio_trash_photos(req: PhotoIdsRequest) -> dict[str, Any]:
        cnt = db.set_photos_trashed(req.photo_ids, True)
        return {"ok": True, "trashed": cnt}

    @app.post("/api/v1/studio/photos/restore")
    def studio_restore_photos(req: PhotoIdsRequest) -> dict[str, Any]:
        cnt = db.set_photos_trashed(req.photo_ids, False)
        return {"ok": True, "restored": cnt}

    @app.post("/api/v1/studio/photos/remove")
    def studio_remove_photos(req: PhotoIdsRequest) -> dict[str, Any]:
        res = db.remove_photos_from_library(req.photo_ids, delete_disk=req.delete_disk)
        if res.get("removed_from_db", 0) > 0:
            try:
                pipeline.refresh_global_locations()
            except Exception:
                pass
        return {"ok": True, **res}

    @app.post("/api/v1/studio/reanalyze")
    def studio_reanalyze(req: ReanalyzeStudioRequest, bg: BackgroundTasks) -> dict[str, Any]:
        job_id = f"reanalyze_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "reanalyze")
        if req.run_async:
            bg.add_task(
                pipeline.reanalyze_photos,
                photo_ids=req.photo_ids,
                folder_id=req.folder_id,
                all_photos=req.all,
                job_id=job_id,
            )
            return {"ok": True, "job_id": job_id, "status": "running"}
        res = pipeline.reanalyze_photos(
            photo_ids=req.photo_ids,
            folder_id=req.folder_id,
            all_photos=req.all,
            job_id=job_id,
        )
        return {"ok": True, **res}

    @app.get("/api/v1/studio/persons")
    def studio_list_persons() -> dict[str, Any]:
        return {"ok": True, "persons": db.list_persons()}

    @app.post("/api/v1/studio/persons/{person_id}/rename")
    def studio_rename_person(person_id: int, req: RenamePersonRequest) -> dict[str, Any]:
        if not req.name.strip():
            raise HTTPException(status_code=400, detail="人物名称不能为空")
        db.rename_person(person_id, req.name.strip())
        return {"ok": True}

    @app.post("/api/v1/studio/persons/merge")
    def studio_merge_persons(req: MergePersonsRequest) -> dict[str, Any]:
        merged = db.merge_persons(req.target_id, req.source_ids)
        return {"ok": True, "merged": merged}

    @app.get("/api/v1/studio/locations")
    def studio_list_locations() -> dict[str, Any]:
        return {"ok": True, "locations": db.list_locations()}

    @app.post("/api/v1/studio/locations/{location_id}/rename")
    def studio_rename_location(location_id: int, req: RenameLocationRequest) -> dict[str, Any]:
        if not req.name.strip():
            raise HTTPException(status_code=400, detail="地点名称不能为空")
        db.rename_location(location_id, req.name.strip())
        return {"ok": True}

    @app.post("/api/v1/studio/locations/merge")
    def studio_merge_locations(req: MergeLocationsRequest) -> dict[str, Any]:
        merged = db.merge_locations(req.target_id, req.source_ids)
        return {"ok": True, "merged": merged}

    @app.post("/api/v1/studio/photos/location")
    def studio_assign_photos_location(req: AssignPhotoLocationRequest) -> dict[str, Any]:
        res = db.set_photos_location_manual(
            req.photo_ids, req.location_name, lat=req.lat, lon=req.lon
        )
        if not (req.location_name or "").strip() and req.lat is None and req.lon is None:
            pipeline.refresh_global_locations()
        return {"ok": True, **res, "locations": db.list_locations()}

    @app.get("/api/v1/studio/map/points")
    def studio_map_points() -> dict[str, Any]:
        data = db.get_map_photo_points(thumbs_dir=thumbs_dir, work_cache_dir=work_cache_dir)
        return {"ok": True, **data}

    map_tiles_cache_dir = work_cache_dir.parent / "map_tiles"
    map_tiles_cache_dir.mkdir(parents=True, exist_ok=True)
    tile_http_client = httpx.AsyncClient(
        timeout=8.0,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=28, max_keepalive_connections=14),
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux aarch64) NASPhotoStudio/2.2",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
    )

    def _candidate_tile_urls(style: str, z: int, x: int, y: int) -> list[str]:
        sub4 = 1 + ((x + y) % 4)
        arcgis_street = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}"
        arcgis_topo = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}"
        arcgis_sat = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        osm_url = f"https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        gaode_s7 = f"https://wprd0{sub4}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scl=1&style=7&x={x}&y={y}&z={z}"
        gaode_s8 = f"https://webrd0{sub4}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}"

        if style == "gaode":
            if z <= 2:
                return [arcgis_street, arcgis_topo, osm_url]
            return [gaode_s7, gaode_s8, arcgis_street]
        if style == "satellite":
            return [arcgis_sat, arcgis_street]
        if style == "osm":
            return [osm_url, arcgis_topo, arcgis_street]
        # Default / "immich" global green-blue map
        return [arcgis_street, arcgis_topo, osm_url]

    @app.get("/api/v1/studio/map/tiles/{style}/{z}/{x}/{y}")
    async def studio_map_tile(style: str, z: int, x: int, y: int) -> Response:
        safe_style = style if style in ("gaode", "immich", "satellite", "osm") else "gaode"
        if z < 0 or z > 19:
            raise HTTPException(status_code=400, detail="Invalid zoom level")
        n = 1 << z
        wrapped_x = ((x % n) + n) % n
        if y < 0 or y >= n:
            raise HTTPException(status_code=404, detail="Tile Y out of range")

        # For gaode z<=2 we serve global arcgis_street so cache under immich key to avoid duplicate files
        cache_bucket = "immich" if (safe_style == "gaode" and z <= 2) else safe_style
        cache_path = map_tiles_cache_dir / cache_bucket / str(z) / str(wrapped_x) / f"{y}.img"
        cache_headers = {"Cache-Control": "public, max-age=2592000"}

        if cache_path.is_file() and cache_path.stat().st_size > 250:
            head = cache_path.read_bytes()[:4]
            mtype = "image/png" if head.startswith(b"\x89PNG") else "image/jpeg"
            return FileResponse(cache_path, media_type=mtype, headers=cache_headers)

        for upstream_url in _candidate_tile_urls(safe_style, z, wrapped_x, y):
            try:
                resp = await tile_http_client.get(upstream_url)
                body = resp.content
                if (
                    resp.status_code == 200
                    and len(body) > 250
                    and (body.startswith(b"\x89PNG") or body.startswith(b"\xff\xd8"))
                ):
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_p = cache_path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
                    tmp_p.write_bytes(body)
                    os.replace(tmp_p, cache_path)
                    mtype = "image/png" if body.startswith(b"\x89PNG") else "image/jpeg"
                    return Response(content=body, media_type=mtype, headers=cache_headers)
            except Exception:
                continue

        raise HTTPException(status_code=502, detail="Upstream map tiles temporarily unreachable")

    # ==================================================================
    # 2.5 Fast/Slow Dual-System VLM Lifecycle & Selective Analysis Routes
    # ==================================================================
    @app.get("/api/v1/studio/vlm/status")
    def studio_vlm_status() -> dict[str, Any]:
        verifier = registry.get_verifier_provider()
        st = verifier.get_runtime_status() if hasattr(verifier, "get_runtime_status") else {"enabled": False}
        stats = db.get_studio_stats()
        return {
            "ok": True,
            "vlm": st,
            "unified_memory": _read_meminfo_gib(),
            "untagged_count": stats.get("untagged_count", 0),
        }

    @app.post("/api/v1/studio/vlm/toggle")
    def studio_vlm_toggle(req: VLMToggleRequest) -> dict[str, Any]:
        verifier = registry.get_verifier_provider()
        if not hasattr(verifier, "set_dual_system_mode"):
            raise HTTPException(status_code=400, detail="当前 Verifier 不支持双系统动态切换")
        st = verifier.set_dual_system_mode(
            enabled=req.enabled,
            auto_fallback_untagged=req.auto_fallback_untagged,
        )
        return {
            "ok": True,
            "vlm": st,
            "unified_memory": _read_meminfo_gib(),
        }

    @app.post("/api/v1/studio/vlm/analyze")
    def studio_vlm_analyze(req: VLMAnalyzeRequest, bg: BackgroundTasks) -> dict[str, Any]:
        verifier = registry.get_verifier_provider()
        if not getattr(verifier, "enabled", False):
            raise HTTPException(status_code=400, detail="请先开启「快慢双系统 VLM」开关")
        if req.scope == "selected" and not req.photo_ids:
            raise HTTPException(status_code=400, detail="请先选择需要 VLM 精审的照片")

        job_id = f"vlm_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "vlm_assist")
        if req.run_async:
            bg.add_task(
                pipeline.run_vlm_selective_assist,
                scope=req.scope,
                photo_ids=req.photo_ids,
                job_id=job_id,
            )
            return {"ok": True, "job_id": job_id, "status": "running"}
        summary = pipeline.run_vlm_selective_assist(
            scope=req.scope,
            photo_ids=req.photo_ids,
            job_id=job_id,
        )
        return {"ok": True, "job_id": job_id, "status": "completed", "summary": summary}

    # ==================================================================
    # 2.6 Duplicate Photo Detection & 3-Mode Merge / Cleanup Routes
    # ==================================================================
    @app.get("/api/v1/studio/duplicates")
    def studio_list_duplicates(
        mode: str = Query(default="strict", description="'exact' | 'strict' | 'burst'"),
    ) -> dict[str, Any]:
        from src.core.duplicates import detect_duplicate_groups

        safe_mode = mode if mode in ("exact", "strict", "burst") else "strict"
        emb_id = app_cfg.active_models["embedding"]
        report = detect_duplicate_groups(
            db=db,
            vectors=vectors,
            embedding_model_id=emb_id,
            mode=safe_mode,
            thumbs_dir=thumbs_dir,
            work_cache_dir=work_cache_dir,
        )
        return {"ok": True, **report}

    @app.post("/api/v1/studio/duplicates/resolve")
    def studio_resolve_duplicates(req: ResolveDuplicatesRequest) -> dict[str, Any]:
        from src.core.duplicates import resolve_duplicate_groups

        if not req.groups:
            raise HTTPException(status_code=400, detail="没有需要处理的重复照片组")
        payload_groups = [{"keep_key": g.keep_key, "drop_keys": g.drop_keys} for g in req.groups]
        summary = resolve_duplicate_groups(
            db=db,
            groups_to_resolve=payload_groups,
            strategy=req.strategy,
            schema_version=app_cfg.schema_version,
        )
        pipeline.refresh_global_locations()
        return {"ok": True, **summary}

    @app.post("/api/v1/studio/duplicates/restore-ignored")
    def studio_restore_ignored_duplicates() -> dict[str, Any]:
        res = db.restore_ignored_duplicate_files()
        pipeline.refresh_global_locations()
        return {"ok": True, **res}

    @app.get("/api/v1/studio/events")
    async def studio_sse_events() -> StreamingResponse:
        queue = pipeline.events.subscribe()

        async def event_generator():
            try:
                yield f"data: {json.dumps({'type': 'connected'}, ensure_ascii=False)}\n\n"
                while True:
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                pipeline.events.unsubscribe(queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ==================================================================
    # 3. Direct Zero-DB Static Media & Studio Frontend Assets
    # ==================================================================
    app.add_middleware(_make_asset_cache_middleware)
    app.mount("/media/thumbs", StaticFiles(directory=str(thumbs_dir)), name="media_thumbs")
    app.mount("/media/work", StaticFiles(directory=str(work_cache_dir)), name="media_work")

    web_dir = app_cfg.project_root / "web"
    if (web_dir / "css").is_dir():
        app.mount("/css", StaticFiles(directory=str(web_dir / "css")), name="web_css")
    if (web_dir / "js").is_dir():
        app.mount("/js", StaticFiles(directory=str(web_dir / "js")), name="web_js")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_studio_index() -> HTMLResponse:
        idx = web_dir / "index.html"
        if not idx.is_file():
            return HTMLResponse("<h1>Web UI not found</h1>", status_code=404)
        return HTMLResponse(
            idx.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    return app


app = create_app()
