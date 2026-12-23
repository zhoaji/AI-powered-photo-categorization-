"""FastAPI Entrypoint for Decoupled Local NAS Photo Classification System & Merged Photo Studio Web UI."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    AddFolderRequest,
    AssignPhotoLocationRequest,
    BatchTagPatchRequest,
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
        title="Local NAS Photo Classifier & Studio API",
        version="2.0.0",
        description="Decoupled high-precision 9-category photo classification, person clustering & semantic search studio",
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

    # Auto-populate location clusters on startup for any photos already in SQLite
    try:
        pipeline.refresh_global_locations()
    except Exception:
        pass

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
    def get_photo_thumbnail(photo_id: str) -> FileResponse:
        photo = db.get_photo(photo_id)
        if not photo or not photo.get("thumb_path") or not Path(photo["thumb_path"]).exists():
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        return FileResponse(
            photo["thumb_path"],
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/v1/photos/{photo_id}/preview")
    def get_photo_preview(photo_id: str) -> FileResponse:
        photo = db.get_photo(photo_id)
        if not photo:
            raise HTTPException(status_code=404, detail="Photo not found")
        # Prefer high-fidelity 1280px NVMe working WebP (avoids waking NAS spinning disks!)
        for key in ("work_img_path", "thumb_path"):
            p_str = photo.get(key)
            if p_str and Path(p_str).is_file():
                return FileResponse(
                    p_str,
                    media_type="image/webp",
                    headers={"Cache-Control": "public, max-age=86400"},
                )
        for f in photo.get("files", []):
            if not f["is_missing"] and Path(f["file_path"]).is_file():
                return FileResponse(f["file_path"])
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
        return FileResponse(av, media_type=media, headers={"Cache-Control": "public, max-age=86400"})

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
        return {
            "ok": True,
            "categories": cats,
            "available_embedding_models": emb_models,
            "stats": db.get_studio_stats(),
            "folders": db.list_folders_with_counts(),
            "locations": db.list_locations(),
            "persons": db.list_persons(),
            "facets": db.get_studio_facets(),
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
            sort_by=sort_by,
            limit=limit,
        )
        return {"ok": True, **res}

    @app.get("/api/v1/studio/fs/browse")
    def studio_browse_fs(path: str | None = Query(default=None)) -> dict[str, Any]:
        home = os.environ.get("HOME", "/home/nvidia")
        raw_target = (path or "").strip() or home
        target = Path(raw_target)
        if not target.exists() or not target.is_dir():
            target = Path(home)
        resolved = target.resolve()
        parent = str(resolved.parent) if resolved.parent != resolved else None

        valid_exts = {
            e.lower()
            for e in app_cfg.taxonomy.get("scanner", {}).get("supported_image_exts", [])
        }
        ignored_dirs = set(app_cfg.taxonomy.get("scanner", {}).get("ignored_dir_names", []))
        is_network_fs = "/gvfs" in str(resolved) or "/mnt/nas" in str(resolved)

        dirs: list[dict[str, Any]] = []
        direct_images = 0
        try:
            for entry in os.scandir(resolved):
                name = entry.name
                if name.startswith(".") or name in ignored_dirs:
                    continue
                if entry.is_dir(follow_symlinks=False):
                    hint = 0
                    if not is_network_fs:
                        try:
                            for idx, sub in enumerate(os.scandir(entry.path)):
                                if idx >= 200:
                                    break
                                if sub.is_file() and Path(sub.name).suffix.lower() in valid_exts:
                                    hint += 1
                        except OSError:
                            pass
                    dirs.append({"name": name, "path": entry.path, "image_hint_count": hint})
                elif entry.is_file() and Path(name).suffix.lower() in valid_exts:
                    direct_images += 1
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"Cannot read directory: {exc}") from exc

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
            "current": str(resolved),
            "parent": parent,
            "direct_images": direct_images,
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
        resolved = target.resolve()
        folder = db.add_or_get_folder(str(resolved), resolved.name)
        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "scan", target_path=str(resolved))
        if req.run_async:
            bg.add_task(pipeline.run_scan_and_classify, str(resolved), job_id)
            return {"ok": True, "folder": folder, "job_id": job_id, "status": "running"}
        summary = pipeline.run_scan_and_classify(str(resolved), job_id)
        return {"ok": True, "folder": folder, "job_id": job_id, "status": "completed", "summary": summary}

    @app.post("/api/v1/studio/folders/{folder_id}/scan")
    def studio_rescan_folder(folder_id: int, bg: BackgroundTasks) -> dict[str, Any]:
        folder = db.get_folder(folder_id)
        if not folder:
            raise HTTPException(status_code=404, detail="文件夹不存在")
        target = Path(folder["path"])
        if not target.exists():
            raise HTTPException(status_code=400, detail=f"挂载目录当前不可达: {folder['path']}")
        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "scan", target_path=folder["path"])
        bg.add_task(pipeline.run_scan_and_classify, folder["path"], job_id)
        return {"ok": True, "job_id": job_id, "status": "running"}

    @app.delete("/api/v1/studio/folders/{folder_id}")
    def studio_remove_folder(folder_id: int) -> dict[str, Any]:
        if not db.remove_folder(folder_id):
            raise HTTPException(status_code=404, detail="文件夹不存在")
        return {"ok": True}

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
        return {"ok": True, "updated": len(req.photo_ids), "tag": req.tag, "state": req.state}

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
        res = db.set_photos_location_manual(req.photo_ids, req.location_name)
        if not (req.location_name or "").strip():
            pipeline.refresh_global_locations()
        return {"ok": True, **res, "locations": db.list_locations()}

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
    # 3. Serve Merged Photo Studio Frontend Static Assets (web/)
    # ==================================================================
    @app.middleware("http")
    async def _no_cache_frontend_assets(request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/css/") or path.startswith("/js/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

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
