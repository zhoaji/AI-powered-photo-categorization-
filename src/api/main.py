"""FastAPI Entrypoint for Decoupled Local NAS Photo Classification System, Multi-User Auth & Isolated Photo Studio."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import threading
import time
from typing import Any
import uuid

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx

from src.api.auth_schemas import (
    AdminCreateInviteRequest,
    AdminCreateUserRequest,
    AdminUpdateAuthSettingsRequest,
    AdminUpdateUserRequest,
    ChangePasswordRequest,
    ForgotByRecoveryKeyRequest,
    ForgotConfirmCodeRequest,
    ForgotRequestAdminAssistRequest,
    ForgotSendEmailOtpRequest,
    InitialSetupRequest,
    LoginRequest,
    RegisterAccountRequest,
    RotateRecoveryKeyRequest,
    UpdateProfileRequest,
)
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
from src.auth.auth_db import AuthDatabase, AuthError
from src.auth.path_sandbox import PathSandbox, is_subpath_or_equal, resolve_safe_path
from src.auth.security import LoginRateLimiter, send_smtp_otp_email
from src.auth.workspace import UserWorkspace, UserWorkspaceManager
from src.core.config import AppConfig, load_config
from src.core.db import PhotoDatabase
from src.core.hw_accel import get_hw_accel_status, get_shared_governor_and_writer, wait_for_cached_file
from src.core.scanner import (
    EXTRA_IGNORED_DIRS,
    LIVE_COMPANION_VIDEO_EXTS,
    NON_IMAGE_SKIP_EXTS,
    normalize_fs_path,
)
from src.core.thumbnails import ensure_quick_preview, ensure_quick_thumbnail
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry
from src.worker.pipeline import PhotoPipeline


@dataclass
class AuthContext:
    user: dict[str, Any]
    session: dict[str, Any] | None
    ws: UserWorkspace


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
    """Zero-overhead ASGI header middleware for frontend dev assets (/css, /js, /)."""
    no_store_headers = [
        (b"cache-control", b"no-store, no-cache, must-revalidate, max-age=0"),
        (b"pragma", b"no-cache"),
    ]

    async def _asgi_wrapper(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await inner_app(scope, receive, send)
            return
        path: str = scope.get("path", "")
        is_dev_asset = (
            path == "/"
            or path == "/favicon.ico"
            or path.startswith("/css/")
            or path.startswith("/js/")
            or path.startswith("/assets/")
        )
        if not is_dev_asset:
            await inner_app(scope, receive, send)
            return

        async def _send_with_cache(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                raw_headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() not in (b"cache-control", b"pragma")
                ]
                raw_headers.extend(no_store_headers)
                message = {**message, "headers": raw_headers}
            await send(message)

        await inner_app(scope, receive, _send_with_cache)

    return _asgi_wrapper


def _validate_photo_id_segment(photo_id: str) -> None:
    if not photo_id or "/" in photo_id or "\\" in photo_id or ".." in photo_id:
        raise HTTPException(status_code=400, detail="Invalid photo_id")


def _private_media_headers() -> dict[str, str]:
    return {
        "Cache-Control": "private, max-age=3600",
        "Vary": "Cookie, Authorization",
    }


def _should_enable_multiuser_auth(app_cfg: AppConfig) -> bool:
    auth_cfg = app_cfg.models.get("auth") or {}
    if not bool(auth_cfg.get("enabled", True)):
        return False
    # Preserve 100% compatibility with existing single-DB unit tests that override runtime.db_path
    # to a pytest tmp_path without configuring an isolated auth_db_path
    raw_db_path = str(app_cfg.runtime.get("db_path", "data/db/photos.db"))
    raw_auth_path = str(auth_cfg.get("auth_db_path", "data/auth/auth.db"))
    if (
        raw_db_path != "data/db/photos.db"
        and raw_auth_path == "data/auth/auth.db"
        and not bool(auth_cfg.get("force_enabled", False))
    ):
        return False
    return True


def create_app(cfg: AppConfig | None = None) -> FastAPI:
    app_cfg = cfg or load_config()
    auth_cfg = app_cfg.models.get("auth") or {}
    auth_enabled = _should_enable_multiuser_auth(app_cfg)
    cookie_name = str(auth_cfg.get("cookie_name") or "nps_session")

    registry = ModelRegistry(app_cfg)
    rate_limiter = LoginRateLimiter(max_failures=6, window_sec=300.0, lock_sec=300.0)
    lazy_media_sem = asyncio.Semaphore(6)

    # Shared non-sensitive map tile cache directory (co-located beside work_cache_dir)
    work_cfg_dir = app_cfg.resolve_path(app_cfg.runtime.get("work_cache_dir", "data/cache_work"))
    work_cfg_dir.parent.mkdir(parents=True, exist_ok=True)
    map_tiles_cache_dir = work_cfg_dir.parent / "map_tiles"
    map_tiles_cache_dir.mkdir(parents=True, exist_ok=True)

    auth_db: AuthDatabase | None = None
    ws_manager: UserWorkspaceManager | None = None
    sandbox: PathSandbox | None = None
    standalone_ws: UserWorkspace | None = None

    if auth_enabled:
        auth_db_path = app_cfg.resolve_path(auth_cfg.get("auth_db_path", "data/auth/auth.db"))
        users_dir = app_cfg.resolve_path(auth_cfg.get("users_dir", "data/users"))
        auth_db = AuthDatabase(
            auth_db_path,
            initial_registration_mode=str(auth_cfg.get("registration_mode", "approval")),
            initial_session_ttl_days=int(auth_cfg.get("session_ttl_days", 14)),
            allow_user_upload=bool(auth_cfg.get("allow_user_upload", True)),
        )
        ws_manager = UserWorkspaceManager(app_cfg, registry, users_dir=users_dir)
        sandbox = PathSandbox(
            users_root_dir=users_dir,
            auth_dir=auth_db_path.parent,
            project_root=app_cfg.project_root,
        )
    else:
        thumbs_dir = app_cfg.resolve_path(app_cfg.runtime["thumbs_dir"])
        work_cache_dir = app_cfg.resolve_path(app_cfg.runtime["work_cache_dir"])
        db_path = app_cfg.resolve_path(app_cfg.runtime["db_path"])
        lancedb_dir = app_cfg.resolve_path(app_cfg.runtime["lancedb_dir"])
        probe_dir = app_cfg.resolve_path(app_cfg.runtime["models_dir"])
        lib_dir = db_path.parent / "library"
        for d in (thumbs_dir, work_cache_dir, db_path.parent, lancedb_dir, probe_dir, lib_dir):
            d.mkdir(parents=True, exist_ok=True)
        db = PhotoDatabase(db_path)
        vectors = VectorStore(lancedb_dir)
        pipeline = PhotoPipeline(
            app_cfg,
            db,
            vectors,
            registry,
            work_cache_dir=work_cache_dir,
            thumbs_dir=thumbs_dir,
            probe_dir=probe_dir,
        )
        standalone_ws = UserWorkspace(
            user_id="u_local",
            root_dir=db_path.parent,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            thumbs_dir=thumbs_dir,
            work_cache_dir=work_cache_dir,
            probe_dir=probe_dir,
            library_dir=lib_dir,
            db=db,
            vectors=vectors,
            pipeline=pipeline,
        )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        prev_sigterm: Any = None
        prev_sigint: Any = None
        installed_signals = False

        if threading.current_thread() is threading.main_thread():
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            prev_sigint = signal.getsignal(signal.SIGINT)

            def _handle_stop_signal(signum: int, frame: Any) -> None:
                # Immediately notify running scans & open SSE streams BEFORE Uvicorn waits on background tasks (A1)
                if standalone_ws is not None:
                    standalone_ws.pipeline.request_shutdown()
                if ws_manager is not None:
                    ws_manager.request_shutdown_all()
                orig = prev_sigterm if signum == signal.SIGTERM else prev_sigint
                if callable(orig):
                    orig(signum, frame)

            try:
                signal.signal(signal.SIGTERM, _handle_stop_signal)
                signal.signal(signal.SIGINT, _handle_stop_signal)
                installed_signals = True
            except (ValueError, OSError):
                installed_signals = False

        if not auth_enabled and standalone_ws is not None:
            try:
                with standalone_ws.db.transaction() as conn:
                    conn.execute("UPDATE jobs SET status = 'interrupted' WHERE status = 'running'")
                standalone_ws.db.purge_unmounted_files()
                standalone_ws.pipeline._refresh_global_trips()
                standalone_ws.pipeline.refresh_global_locations()
            except Exception:
                pass
        try:
            yield
        finally:
            if installed_signals:
                try:
                    if prev_sigterm is not None:
                        signal.signal(signal.SIGTERM, prev_sigterm)
                    if prev_sigint is not None:
                        signal.signal(signal.SIGINT, prev_sigint)
                except (ValueError, OSError):
                    pass

            # Ensure all pending WebP caches, LanceDB vectors, and SQLite WAL files flush & close cleanly (A1/A2/A5)
            if standalone_ws is not None:
                standalone_ws.pipeline.request_shutdown()
            if ws_manager is not None:
                ws_manager.request_shutdown_all()

            try:
                _, shared_writer = get_shared_governor_and_writer(app_cfg.runtime)
                shared_writer.flush()
            except Exception:
                pass

            if standalone_ws is not None:
                try:
                    standalone_ws.vectors.flush()
                except Exception:
                    pass
                try:
                    standalone_ws.db.close()
                except Exception:
                    pass

            if ws_manager is not None:
                ws_manager.close_all()
            if auth_db is not None:
                try:
                    auth_db.close()
                except Exception:
                    pass

    app = FastAPI(
        title="Local NAS Photo Classifier & Multi-User Studio API",
        version="2.2.0",
        description="Decoupled high-precision 10-category photo classification, multi-user isolation & semantic search studio",
        lifespan=_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(AuthError)
    async def _handle_auth_error(_req: Request, exc: AuthError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"ok": False, "detail": exc.message},
        )

    app.state.cfg = app_cfg
    app.state.registry = registry
    app.state.auth_enabled = auth_enabled
    app.state.auth_db = auth_db
    app.state.ws_manager = ws_manager
    app.state.sandbox = sandbox
    if standalone_ws is not None:
        app.state.standalone_ws = standalone_ws
        app.state.db = standalone_ws.db
        app.state.vectors = standalone_ws.vectors
        app.state.pipeline = standalone_ws.pipeline

    # ------------------------------------------------------------------
    # Authentication & Per-User Workspace Injection Helpers
    # ------------------------------------------------------------------
    def _extract_raw_token(request: Request) -> str | None:
        auth_header = request.headers.get("Authorization") or ""
        if auth_header.lower().startswith("bearer "):
            tok = auth_header[7:].strip()
            if tok:
                return tok
        cookie_tok = request.cookies.get(cookie_name)
        if cookie_tok:
            return cookie_tok.strip()
        return None

    def _set_session_cookie(response: Response, raw_token: str, remember_me: bool, ttl_days: int) -> None:
        max_age = max(1, ttl_days) * 86400 if remember_me else None
        response.set_cookie(
            key=cookie_name,
            value=raw_token,
            max_age=max_age,
            httponly=True,
            samesite="lax",
            path="/",
        )

    def _optional_auth_user(request: Request) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if not auth_enabled:
            return (
                {
                    "user_id": "u_local",
                    "username": "local",
                    "display_name": "本地图库",
                    "email": "",
                    "role": "admin",
                    "status": "active",
                    "allowed_roots": ["*"],
                    "can_delete_disk": True,
                    "must_change_pw": False,
                },
                {"session_id": "local"},
            )
        assert auth_db is not None
        raw = _extract_raw_token(request)
        return auth_db.get_user_by_session_token(raw)

    def require_auth(request: Request) -> AuthContext:
        if not auth_enabled:
            assert standalone_ws is not None
            pair = _optional_auth_user(request)
            assert pair is not None
            return AuthContext(user=pair[0], session=pair[1], ws=standalone_ws)

        assert auth_db is not None and ws_manager is not None
        raw = _extract_raw_token(request)
        pair = auth_db.get_user_by_session_token(raw)
        if pair is None:
            raise HTTPException(status_code=401, detail="登录状态已失效或尚未登录，请先登录")
        user, sess = pair
        ws = ws_manager.get_workspace(user["user_id"])
        return AuthContext(user=user, session=sess, ws=ws)

    def require_admin(ctx: AuthContext = Depends(require_auth)) -> AuthContext:
        if ctx.user.get("role") != "admin":
            raise HTTPException(status_code=403, detail="此操作需要系统管理员权限")
        return ctx

    def _verify_user_path_or_403(ctx: AuthContext, target_path: str | Path) -> str:
        if not auth_enabled or sandbox is None:
            return normalize_fs_path(target_path)
        allowed, resolved, reason = sandbox.check_path_access(
            ctx.user, target_path, ctx.ws.library_dir
        )
        if not allowed:
            raise HTTPException(status_code=403, detail=reason)
        return resolved

    def _verify_disk_delete_allowed_or_403(ctx: AuthContext, file_paths: list[str]) -> None:
        if not auth_enabled or sandbox is None:
            return
        for fp in file_paths:
            if not sandbox.can_delete_disk_file(ctx.user, fp, ctx.ws.library_dir):
                raise HTTPException(
                    status_code=403,
                    detail="当前账号仅支持物理删除个人私有空间内的文件；外部共享目录仅可从图库移除索引或移入回收站",
                )

    # ==================================================================
    # 0. Multi-User Authentication, Registration, Password Recovery & Admin RBAC
    # ==================================================================
    @app.get("/api/v1/auth/status")
    def auth_get_status(request: Request) -> dict[str, Any]:
        if not auth_enabled:
            pair = _optional_auth_user(request)
            assert pair is not None
            return {
                "ok": True,
                "auth_enabled": False,
                "setup_required": False,
                "authenticated": True,
                "user": pair[0],
                "registration_mode": "open",
                "allow_user_upload": True,
                "smtp_enabled": False,
            }

        assert auth_db is not None and ws_manager is not None
        setup_req = auth_db.is_setup_required()
        settings = auth_db.get_settings(mask_secrets=True)
        pair = _optional_auth_user(request)
        user_info = pair[0] if pair else None
        admin_pending = None
        private_lib = ""
        if user_info is not None:
            private_lib = str(ws_manager.user_library_dir(user_info["user_id"]))
            if user_info.get("role") == "admin":
                admin_pending = auth_db.get_admin_pending_counts()

        return {
            "ok": True,
            "auth_enabled": True,
            "setup_required": setup_req,
            "authenticated": user_info is not None,
            "user": user_info,
            "private_library_path": private_lib,
            "admin_pending": admin_pending,
            "registration_mode": settings.get("registration_mode", "approval"),
            "allow_user_upload": bool(settings.get("allow_user_upload", True)),
            "smtp_enabled": bool((settings.get("smtp") or {}).get("enabled", False)),
        }

    @app.post("/api/v1/auth/setup")
    def auth_initial_setup(req: InitialSetupRequest, request: Request, response: Response) -> dict[str, Any]:
        if not auth_enabled or auth_db is None or ws_manager is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")

        user, recovery_key = auth_db.setup_initial_admin(
            username=req.username,
            password=req.password,
            display_name=req.display_name,
            email=req.email,
        )
        mig_info = ws_manager.migrate_legacy_library_to_initial_admin(user["user_id"])
        ws_manager.get_workspace(user["user_id"])

        settings = auth_db.get_settings(mask_secrets=False)
        ttl_days = int(settings.get("session_ttl_days", 14))
        raw_token, _ = auth_db.create_session(
            user["user_id"],
            user_agent=request.headers.get("User-Agent", ""),
            ip_addr=request.client.host if request.client else "",
            ttl_days=ttl_days,
        )
        _set_session_cookie(response, raw_token, remember_me=True, ttl_days=ttl_days)
        return {
            "ok": True,
            "user": user,
            "recovery_key": recovery_key,
            "migration": mig_info,
            "token": raw_token,
        }

    @app.post("/api/v1/auth/register")
    def auth_register(req: RegisterAccountRequest, request: Request, response: Response) -> dict[str, Any]:
        if not auth_enabled or auth_db is None or ws_manager is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")

        client_ip = request.client.host if request.client else "unknown"
        wait_sec = rate_limiter.check_allowed(f"reg:{client_ip}")
        if wait_sec > 0:
            raise HTTPException(status_code=429, detail=f"操作过于频繁，请在 {wait_sec} 秒后再试")

        res = auth_db.register_account(
            username=req.username,
            password=req.password,
            display_name=req.display_name,
            email=req.email,
            apply_note=req.apply_note,
            invite_code=req.invite_code,
        )
        user = res["user"]
        raw_token: str | None = None

        if res["active_immediately"]:
            ws_manager.get_workspace(user["user_id"])
            settings = auth_db.get_settings(mask_secrets=False)
            ttl_days = int(settings.get("session_ttl_days", 14))
            raw_token, _ = auth_db.create_session(
                user["user_id"],
                user_agent=request.headers.get("User-Agent", ""),
                ip_addr=client_ip,
                ttl_days=ttl_days,
            )
            _set_session_cookie(response, raw_token, remember_me=True, ttl_days=ttl_days)

        return {
            "ok": True,
            "user": user,
            "recovery_key": res["recovery_key"],
            "active_immediately": res["active_immediately"],
            "token": raw_token,
        }

    @app.post("/api/v1/auth/login")
    def auth_login(req: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
        if not auth_enabled or auth_db is None or ws_manager is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")

        client_ip = request.client.host if request.client else "unknown"
        uname_clean = (req.username or "").strip().lower()
        ip_key = f"login_ip:{client_ip}"
        user_key = f"login_u:{uname_clean}"

        for k in (ip_key, user_key):
            wait_sec = rate_limiter.check_allowed(k)
            if wait_sec > 0:
                raise HTTPException(
                    status_code=429,
                    detail=f"密码连续错误次数过多，账号保护已生效，请在 {wait_sec} 秒后重试",
                )

        try:
            user = auth_db.authenticate_user(req.username, req.password)
        except AuthError as exc:
            if exc.status_code == 401:
                rate_limiter.record_failure(ip_key)
                if uname_clean:
                    rate_limiter.record_failure(user_key)
            raise

        rate_limiter.record_success(ip_key)
        if uname_clean:
            rate_limiter.record_success(user_key)

        ws_manager.get_workspace(user["user_id"])
        settings = auth_db.get_settings(mask_secrets=False)
        ttl_days = int(settings.get("session_ttl_days", 14)) if req.remember_me else 1
        raw_token, _ = auth_db.create_session(
            user["user_id"],
            user_agent=request.headers.get("User-Agent", ""),
            ip_addr=client_ip,
            ttl_days=ttl_days,
        )
        _set_session_cookie(response, raw_token, remember_me=req.remember_me, ttl_days=ttl_days)
        return {"ok": True, "user": user, "token": raw_token}

    @app.post("/api/v1/auth/logout")
    def auth_logout(request: Request, response: Response) -> dict[str, Any]:
        if auth_enabled and auth_db is not None:
            raw = _extract_raw_token(request)
            auth_db.revoke_token(raw)
        response.delete_cookie(key=cookie_name, path="/")
        return {"ok": True}

    @app.get("/api/v1/auth/me")
    def auth_me(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        eff_roots = (
            sandbox.get_effective_roots(ctx.user, ctx.ws.library_dir)
            if sandbox is not None
            else [str(ctx.ws.library_dir)]
        )
        admin_pending = (
            auth_db.get_admin_pending_counts()
            if (auth_db is not None and ctx.user.get("role") == "admin")
            else None
        )
        return {
            "ok": True,
            "user": ctx.user,
            "private_library_path": str(ctx.ws.library_dir),
            "effective_roots": eff_roots,
            "admin_pending": admin_pending,
        }

    @app.patch("/api/v1/auth/profile")
    def auth_update_profile(
        req: UpdateProfileRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        updated = auth_db.update_own_profile(
            ctx.user["user_id"], display_name=req.display_name, email=req.email
        )
        return {"ok": True, "user": updated}

    @app.post("/api/v1/auth/password/change")
    def auth_change_password(
        req: ChangePasswordRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        keep_sid = ctx.session["session_id"] if ctx.session else None
        revoked = auth_db.change_password(
            ctx.user["user_id"],
            old_password=req.old_password,
            new_password=req.new_password,
            keep_session_id=keep_sid,
        )
        return {"ok": True, "revoked_other_sessions": revoked}

    @app.post("/api/v1/auth/recovery-key/rotate")
    def auth_rotate_recovery_key(
        req: RotateRecoveryKeyRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        new_rk = auth_db.rotate_recovery_key(ctx.user["user_id"], req.current_password)
        return {"ok": True, "recovery_key": new_rk}

    @app.get("/api/v1/auth/sessions")
    def auth_list_sessions(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            return {"ok": True, "sessions": []}
        cur_sid = ctx.session["session_id"] if ctx.session else None
        return {
            "ok": True,
            "sessions": auth_db.list_user_sessions(ctx.user["user_id"], current_session_id=cur_sid),
        }

    @app.delete("/api/v1/auth/sessions/{session_id}")
    def auth_revoke_session(
        session_id: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            return {"ok": True, "revoked": False}
        ok = auth_db.revoke_session_by_id(ctx.user["user_id"], session_id)
        return {"ok": True, "revoked": ok}

    # --- 3-Channel Forgot Password Routes ---
    @app.post("/api/v1/auth/forgot/recovery-key")
    def auth_forgot_by_recovery_key(
        req: ForgotByRecoveryKeyRequest,
        request: Request,
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        client_ip = request.client.host if request.client else "unknown"
        rk_key = f"rk_reset:{client_ip}:{(req.username or '').strip().lower()}"
        wait_sec = rate_limiter.check_allowed(rk_key)
        if wait_sec > 0:
            raise HTTPException(status_code=429, detail=f"尝试次数过多，请在 {wait_sec} 秒后重试")

        try:
            user, new_rk = auth_db.reset_password_with_recovery_key(
                username=req.username,
                recovery_key=req.recovery_key,
                new_password=req.new_password,
            )
        except AuthError as exc:
            if exc.status_code == 401:
                rate_limiter.record_failure(rk_key)
            raise

        rate_limiter.record_success(rk_key)
        return {"ok": True, "user": user, "new_recovery_key": new_rk}

    @app.post("/api/v1/auth/forgot/request-admin")
    def auth_forgot_request_admin(req: ForgotRequestAdminAssistRequest) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        res = auth_db.create_admin_reset_request(
            username=req.username, request_note=req.request_note
        )
        return {"ok": True, **res}

    @app.post("/api/v1/auth/forgot/send-email-otp")
    def auth_forgot_send_email_otp(req: ForgotSendEmailOtpRequest) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        settings = auth_db.get_settings(mask_secrets=False)
        smtp_cfg = settings.get("smtp") or {}
        if not smtp_cfg.get("enabled"):
            raise HTTPException(
                status_code=400,
                detail="系统尚未启用 SMTP 邮件服务，请使用「恢复密钥」或「向管理员申请重置」",
            )
        user, otp = auth_db.create_email_otp_request(username=req.username, ttl_minutes=10)
        try:
            send_smtp_otp_email(
                smtp_cfg,
                to_email=user["email"],
                username=user["display_name"] or user["username"],
                otp_code=otp,
                ttl_minutes=10,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"验证码邮件发送失败: {exc}") from exc

        email = user["email"]
        at_idx = email.find("@")
        masked = f"{email[:2]}***{email[at_idx:]}" if at_idx > 2 else f"***{email[at_idx:]}"
        return {"ok": True, "masked_email": masked, "ttl_minutes": 10}

    @app.post("/api/v1/auth/forgot/confirm-code")
    def auth_forgot_confirm_code(
        req: ForgotConfirmCodeRequest,
        request: Request,
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        client_ip = request.client.host if request.client else "unknown"
        otp_key = f"otp_confirm:{client_ip}:{(req.username or '').strip().lower()}"
        wait_sec = rate_limiter.check_allowed(otp_key)
        if wait_sec > 0:
            raise HTTPException(status_code=429, detail=f"尝试次数过多，请在 {wait_sec} 秒后重试")

        try:
            user = auth_db.confirm_reset_code(
                username=req.username,
                reset_code=req.reset_code,
                new_password=req.new_password,
            )
        except AuthError as exc:
            if exc.status_code == 401:
                rate_limiter.record_failure(otp_key)
            raise

        rate_limiter.record_success(otp_key)
        return {"ok": True, "user": user}

    # --- Admin User Management & Policy Endpoints ---
    @app.get("/api/v1/admin/users")
    def admin_list_users(_ctx: AuthContext = Depends(require_admin)) -> dict[str, Any]:
        if not auth_enabled or auth_db is None or ws_manager is None:
            return {"ok": True, "users": [], "pending_counts": {"total_pending": 0}}
        users = auth_db.list_users()
        for u in users:
            uid = u["user_id"]
            u["private_library_path"] = str(ws_manager.user_library_dir(uid))
            u["library_stats"] = ws_manager.get_user_quick_stats(uid)
        return {
            "ok": True,
            "users": users,
            "pending_counts": auth_db.get_admin_pending_counts(),
            "reset_requests": auth_db.list_reset_requests(only_active=True),
            "invite_codes": auth_db.list_invite_codes(),
            "settings": auth_db.get_settings(mask_secrets=True),
        }

    @app.post("/api/v1/admin/users")
    def admin_create_user(
        req: AdminCreateUserRequest,
        ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None or ws_manager is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        user, rk = auth_db.admin_create_user(
            username=req.username,
            password=req.password,
            display_name=req.display_name,
            email=req.email,
            role=req.role,
            allowed_roots=req.allowed_roots,
            can_delete_disk=req.can_delete_disk,
        )
        ws_manager.get_workspace(user["user_id"])
        return {"ok": True, "user": user, "recovery_key": rk}

    @app.patch("/api/v1/admin/users/{user_id}")
    def admin_update_user(
        user_id: str,
        req: AdminUpdateUserRequest,
        ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None or ws_manager is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        updated = auth_db.admin_update_user(
            user_id,
            acting_admin_id=ctx.user["user_id"],
            display_name=req.display_name,
            email=req.email,
            role=req.role,
            status=req.status,
            allowed_roots=req.allowed_roots,
            can_delete_disk=req.can_delete_disk,
            reset_password=req.reset_password,
        )
        if updated["status"] == "active":
            ws = ws_manager.get_workspace(user_id)
            # If allowed_roots was updated for a non-wildcard user, auto-unmount any revoked external folders
            if req.allowed_roots is not None and sandbox is not None and not sandbox.has_wildcard_access(updated):
                eff_roots = sandbox.get_effective_roots(updated, ws.library_dir)
                for f in ws.db.list_folders_with_counts():
                    fp_real = resolve_safe_path(f["path"])
                    if not any(is_subpath_or_equal(fp_real, r) for r in eff_roots):
                        ws.pipeline.cancel_jobs_for_path(f["path"])
                        ws.db.remove_folder(int(f["id"]))
        return {"ok": True, "user": updated}

    @app.delete("/api/v1/admin/users/{user_id}")
    def admin_delete_user(
        user_id: str,
        delete_private_library: bool = Query(default=False, description="Also delete files inside user's private library folder"),
        ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None or ws_manager is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        deleted = auth_db.admin_delete_user(user_id, acting_admin_id=ctx.user["user_id"])
        ws_manager.delete_workspace(user_id, delete_private_library=delete_private_library)
        return {"ok": True, "deleted_user": deleted}

    @app.get("/api/v1/admin/reset-requests")
    def admin_list_reset_requests(
        only_active: bool = Query(default=True),
        _ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            return {"ok": True, "requests": []}
        return {"ok": True, "requests": auth_db.list_reset_requests(only_active=only_active)}

    @app.post("/api/v1/admin/reset-requests/{req_id}/approve")
    def admin_approve_reset_request(
        req_id: int,
        ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        issued = auth_db.approve_reset_request(
            req_id, admin_user_id=ctx.user["user_id"], ttl_minutes=15
        )
        return {"ok": True, **issued}

    @app.post("/api/v1/admin/reset-requests/{req_id}/reject")
    def admin_reject_reset_request(
        req_id: int,
        ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        auth_db.reject_reset_request(req_id, admin_user_id=ctx.user["user_id"])
        return {"ok": True}

    @app.get("/api/v1/admin/auth-settings")
    def admin_get_auth_settings(_ctx: AuthContext = Depends(require_admin)) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            return {"ok": True, "settings": {}, "invite_codes": []}
        return {
            "ok": True,
            "settings": auth_db.get_settings(mask_secrets=True),
            "invite_codes": auth_db.list_invite_codes(),
        }

    @app.put("/api/v1/admin/auth-settings")
    def admin_update_auth_settings(
        req: AdminUpdateAuthSettingsRequest,
        _ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        payload = {k: v for k, v in req.model_dump().items() if v is not None}
        updated = auth_db.update_settings(payload)
        return {"ok": True, "settings": updated}

    @app.post("/api/v1/admin/invites")
    def admin_create_invite(
        req: AdminCreateInviteRequest,
        ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        inv = auth_db.create_invite_code(
            created_by=ctx.user["user_id"],
            max_uses=req.max_uses,
            ttl_days=req.ttl_days,
            note=req.note,
            default_roots=req.default_roots,
            can_delete_disk=req.can_delete_disk,
        )
        return {"ok": True, "invite": inv}

    @app.delete("/api/v1/admin/invites/{code}")
    def admin_delete_invite(
        code: str,
        _ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if not auth_enabled or auth_db is None:
            raise HTTPException(status_code=400, detail="当前未启用多用户模式")
        deleted = auth_db.delete_invite_code(code)
        return {"ok": True, "deleted": deleted}

    # ==================================================================
    # 1. Core Decoupled v1 REST API (Scoped to Current User's Isolated Vault)
    # ==================================================================
    @app.get("/api/v1/health", response_model=HealthResponse)
    def get_health(request: Request) -> HealthResponse:
        pair = _optional_auth_user(request)
        tag_counts: dict[str, int] = {}
        if pair is not None:
            if auth_enabled and ws_manager is not None:
                ws = ws_manager.get_workspace(pair[0]["user_id"])
                tag_counts = ws.db.get_tag_statistics()
            elif standalone_ws is not None:
                tag_counts = standalone_ws.db.get_tag_statistics()
        return HealthResponse(
            status="ok",
            schema_version=app_cfg.schema_version,
            unified_memory=_read_meminfo_gib(),
            tag_counts=tag_counts,
            models_runtime=registry.status_summary(),
            hardware_accel=get_hw_accel_status(app_cfg.runtime),
        )

    @app.get("/api/v1/categories")
    def list_categories(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        cats = list(app_cfg.taxonomy.get("categories", {}).keys())
        return {
            "categories": cats,
            "counts": ctx.ws.db.get_tag_statistics(),
        }

    @app.post("/api/v1/jobs/scan")
    def submit_scan(
        req: ScanRequest,
        bg: BackgroundTasks,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        target = Path(req.target_path)
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Directory not found: {req.target_path}")
        resolved_str = _verify_user_path_or_403(ctx, target)
        resolved = Path(resolved_str)
        ctx.ws.db.add_or_get_folder(str(resolved), resolved.name)
        ctx.ws.pipeline.clear_path_cancellation(str(resolved))
        if req.run_async:
            job_id, is_new = ctx.ws.pipeline.register_or_reuse_scan_job(str(resolved))
            if is_new:
                bg.add_task(ctx.ws.pipeline.run_scan_and_classify, str(resolved), job_id)
            return {"job_id": job_id, "status": "running", "deduplicated": not is_new}
        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        ctx.ws.db.create_job(job_id, "scan", target_path=str(resolved))
        return ctx.ws.pipeline.run_scan_and_classify(str(resolved), job_id)

    @app.get("/api/v1/jobs/{job_id}")
    def get_job_status(
        job_id: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        job = ctx.ws.db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/v1/photos", response_model=PaginatedPhotosResponse)
    def list_photos(
        tags: str | None = Query(default=None, description="Comma-separated category tags"),
        match: str = Query(default="all", pattern="^(all|any)$"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=50, ge=1, le=200),
        ctx: AuthContext = Depends(require_auth),
    ) -> PaginatedPhotosResponse:
        tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None
        res = ctx.ws.db.query_photos(tags=tag_list, match=match, page=page, page_size=page_size)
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
    def get_photo_detail(
        photo_id: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        _validate_photo_id_segment(photo_id)
        photo = ctx.ws.db.get_photo(photo_id)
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
        faces = ctx.ws.db.get_photo_faces(photo_id)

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
    async def get_photo_thumbnail(
        photo_id: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> FileResponse:
        _validate_photo_id_segment(photo_id)
        db = ctx.ws.db
        thumbs_dir = ctx.ws.thumbs_dir
        headers = _private_media_headers()

        # Verify ownership inside the current user's isolated database
        src_file = db.get_photo_primary_file_path(photo_id)
        thumb_path = db.get_photo_thumb_path(photo_id)
        if src_file is None and thumb_path is None:
            raise HTTPException(status_code=404, detail="Photo not found")

        fast_path = thumbs_dir / photo_id[:2] / f"{photo_id}_thumb.webp"
        wait_for_cached_file(fast_path)
        if fast_path.is_file():
            return FileResponse(fast_path, media_type="image/webp", headers=headers)
        if thumb_path:
            wait_for_cached_file(thumb_path)
            if Path(thumb_path).is_file():
                return FileResponse(thumb_path, media_type="image/webp", headers=headers)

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
                return FileResponse(fast_path, media_type="image/webp", headers=headers)

        raise HTTPException(status_code=404, detail="Thumbnail not found")

    @app.get("/api/v1/photos/{photo_id}/preview")
    async def get_photo_preview(
        photo_id: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> FileResponse:
        _validate_photo_id_segment(photo_id)
        db = ctx.ws.db
        work_cache_dir = ctx.ws.work_cache_dir
        headers = _private_media_headers()

        media_paths = db.get_photo_preview_paths(photo_id)
        if media_paths is None:
            raise HTTPException(status_code=404, detail="Photo not found")

        sub = photo_id[:2]
        work_fast = work_cache_dir / sub / f"{photo_id}_work.webp"
        wait_for_cached_file(work_fast)
        if work_fast.is_file():
            return FileResponse(work_fast, media_type="image/webp", headers=headers)
        if media_paths[0]:
            wait_for_cached_file(media_paths[0])
            if Path(media_paths[0]).is_file():
                return FileResponse(media_paths[0], media_type="image/webp", headers=headers)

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
                return FileResponse(work_fast, media_type="image/webp", headers=headers)

        if media_paths[1] and Path(media_paths[1]).is_file():
            return FileResponse(media_paths[1], media_type="image/webp", headers=headers)
        if src_file and Path(src_file).is_file():
            return FileResponse(src_file, headers=headers)
        raise HTTPException(status_code=404, detail="Preview image not found")

    @app.get("/api/v1/photos/{photo_id}/original")
    def get_photo_original(
        photo_id: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> FileResponse:
        _validate_photo_id_segment(photo_id)
        photo = ctx.ws.db.get_photo(photo_id)
        if not photo:
            raise HTTPException(status_code=404, detail="Photo not found")
        for f in photo.get("files", []):
            if Path(f["file_path"]).is_file():
                return FileResponse(f["file_path"], headers=_private_media_headers())
        raise HTTPException(status_code=404, detail="Original file not accessible")

    @app.get("/api/v1/photos/{photo_id}/live")
    def get_photo_live_video(
        photo_id: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> FileResponse:
        _validate_photo_id_segment(photo_id)
        photo = ctx.ws.db.get_photo(photo_id)
        if not photo:
            raise HTTPException(status_code=404, detail="Photo not found")
        for f in photo.get("files", []):
            lv = f.get("live_video_path")
            if lv and Path(lv).is_file():
                ext = Path(lv).suffix.lower()
                media = "video/mp4" if ext == ".mp4" else "video/quicktime"
                return FileResponse(lv, media_type=media, headers=_private_media_headers())
        raise HTTPException(status_code=404, detail="Live Photo video not found")

    @app.get("/api/v1/faces/{face_id}/avatar")
    def get_face_avatar(
        face_id: int,
        ctx: AuthContext = Depends(require_auth),
    ) -> FileResponse:
        av = ctx.ws.db.get_face_avatar_path(face_id)
        if not av or not Path(av).is_file():
            raise HTTPException(status_code=404, detail="Face avatar not found")
        media = "image/webp" if av.endswith(".webp") else "image/jpeg"
        return FileResponse(av, media_type=media, headers=_private_media_headers())

    @app.patch("/api/v1/photos/{photo_id}/tags")
    def patch_photo_tags(
        photo_id: str,
        req: TagPatchRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        _validate_photo_id_segment(photo_id)
        db = ctx.ws.db
        pipeline = ctx.ws.pipeline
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
    def admin_refuse(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        return ctx.ws.pipeline.refuse_all()

    @app.post("/api/v1/admin/reindex")
    def admin_shadow_reindex(
        req: ReindexRequest,
        bg: BackgroundTasks,
        ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
        if req.target_embedding_model_id not in app_cfg.models["providers"]:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model_id '{req.target_embedding_model_id}' in models.yaml",
            )
        job_id = f"reindex_{uuid.uuid4().hex[:10]}"
        ctx.ws.db.create_job(job_id, "reindex", model_id=req.target_embedding_model_id)
        if req.run_async:
            bg.add_task(
                ctx.ws.pipeline.shadow_reindex,
                req.target_embedding_model_id,
                req.activate_on_complete,
                job_id,
            )
            return {"job_id": job_id, "status": "running"}
        return ctx.ws.pipeline.shadow_reindex(
            req.target_embedding_model_id, req.activate_on_complete, job_id
        )

    @app.get("/api/v1/search")
    def semantic_search(
        q: str = Query(..., min_length=1, description="Natural language search query"),
        top_k: int = Query(default=20, ge=1, le=200),
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        emb_id = app_cfg.active_models["embedding"]
        emb_prov = registry.get_embedding_provider(emb_id)
        q_vec = emb_prov.embed_texts([q])[0]
        hits = ctx.ws.vectors.search(emb_id, q_vec, top_k=top_k)
        enriched = []
        for h in hits:
            p = ctx.ws.db.get_photo(h["photo_id"])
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
    def studio_bootstrap(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        db = ctx.ws.db
        pipeline = ctx.ws.pipeline
        thumbs_dir = ctx.ws.thumbs_dir
        thumbs_prefix = str(thumbs_dir.resolve()).rstrip("/") + "/"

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
        admin_pending = (
            auth_db.get_admin_pending_counts()
            if (auth_enabled and auth_db is not None and ctx.user.get("role") == "admin")
            else None
        )
        allow_upload = True
        if auth_enabled and auth_db is not None:
            allow_upload = bool(auth_db.get_settings(mask_secrets=True).get("allow_user_upload", True))

        return {
            "ok": True,
            "user": ctx.user,
            "private_library_path": str(ctx.ws.library_dir),
            "allow_user_upload": allow_upload or ctx.user.get("role") == "admin",
            "admin_pending": admin_pending,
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
                "hardware_accel": get_hw_accel_status(app_cfg.runtime),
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
        ctx: AuthContext = Depends(require_auth),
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
            hits = ctx.ws.vectors.search(emb_id, q_vec, top_k=top_k)
            semantic_rank_map = {h["photo_id"]: float(h["similarity"]) for h in hits}
            keyword_q = None

        res = ctx.ws.db.query_studio_photos(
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
            thumbs_dir=ctx.ws.thumbs_dir,
            work_cache_dir=ctx.ws.work_cache_dir,
            sort_by=sort_by,
            limit=limit,
        )
        return {"ok": True, **res}

    @app.get("/api/v1/studio/fs/browse")
    def studio_browse_fs(
        path: str | None = Query(default=None),
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        default_start = (
            str(ctx.ws.library_dir)
            if (auth_enabled and sandbox is not None and not sandbox.has_wildcard_access(ctx.user))
            else os.environ.get("HOME", "/home/nvidia")
        )
        raw_target = (path or "").strip() or default_start
        target = Path(raw_target)
        try:
            exists_dir = target.exists() and target.is_dir()
        except OSError:
            exists_dir = False
        if not exists_dir:
            target = Path(default_start)

        if auth_enabled and sandbox is not None:
            ok, resolved_str, reason = sandbox.check_path_access(
                ctx.user, target, ctx.ws.library_dir
            )
            if not ok:
                # If caller requested an empty/stale path from a previous session, fall back to user's private library;
                # if caller explicitly requested a forbidden path, return 403!
                if path and path.strip():
                    raise HTTPException(status_code=403, detail=reason)
                resolved_str = resolve_safe_path(ctx.ws.library_dir)
            parent = sandbox.clamp_parent_for_browser(ctx.user, resolved_str, ctx.ws.library_dir)
            shortcuts = sandbox.build_shortcuts(ctx.user, ctx.ws.library_dir)
        else:
            resolved_str = normalize_fs_path(target)
            resolved_p = Path(resolved_str)
            parent = str(resolved_p.parent) if resolved_p.parent != resolved_p else None
            home = os.environ.get("HOME", "/home/nvidia")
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
                            if auth_enabled and sandbox is not None:
                                sub_ok, _, _ = sandbox.check_path_access(
                                    ctx.user, entry.path, ctx.ws.library_dir
                                )
                                if not sub_ok:
                                    continue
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
                        continue
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"目录暂时无法读取: {exc}") from exc

        dirs.sort(key=lambda d: d["name"].lower())

        return {
            "ok": True,
            "current": resolved_str,
            "parent": parent,
            "direct_images": direct_images,
            "truncated": truncated,
            "dirs": dirs,
            "shortcuts": shortcuts,
        }

    @app.post("/api/v1/studio/upload")
    async def studio_upload_photos(
        bg: BackgroundTasks,
        files: list[UploadFile] = File(...),
        album_name: str = Form(default=""),
        auto_scan: bool = Form(default=False),
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        if auth_enabled and auth_db is not None and ctx.user.get("role") != "admin":
            settings = auth_db.get_settings(mask_secrets=True)
            if not bool(settings.get("allow_user_upload", True)):
                raise HTTPException(status_code=403, detail="系统管理员已关闭网页上传功能")

        if not files:
            raise HTTPException(status_code=400, detail="请选择需要上传的照片文件")

        valid_img_exts = {
            e.lower()
            for e in app_cfg.taxonomy.get("scanner", {}).get("supported_image_exts", [])
        }
        valid_vid_exts = {e.lower() for e in LIVE_COMPANION_VIDEO_EXTS}
        allowed_exts = valid_img_exts | valid_vid_exts

        clean_album = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (album_name or "").strip()).strip(". ")
        if not clean_album:
            clean_album = datetime.now().strftime("上传相册_%Y-%m")

        dest_dir = ctx.ws.library_dir / clean_album
        dest_dir.mkdir(parents=True, exist_ok=True)

        saved_files = 0
        skipped_files = 0
        total_bytes = 0
        upload_chunk_bytes = 1024 * 1024  # 1 MiB streaming buffer (B1: flat memory, non-blocking event loop)

        def _finalize_atomic_upload(tmp_p: Path, dest_d: Path, base_stem: str, file_ext: str) -> Path:
            """Atomically claim a collision-free final filename via hardlink + unlink (B2: never leaves partial files)."""
            idx = 0
            while True:
                cand = dest_d / (f"{base_stem}{file_ext}" if idx == 0 else f"{base_stem}_{idx}{file_ext}")
                try:
                    os.link(tmp_p, cand)
                    tmp_p.unlink(missing_ok=True)
                    return cand
                except FileExistsError:
                    idx += 1
                except OSError:
                    # Fallback on filesystems without hardlinks (e.g. exFAT/SMB): atomic os.replace when non-existent
                    if not cand.exists():
                        os.replace(tmp_p, cand)
                        return cand
                    idx += 1

        def _write_chunk_sync(fh: Any, buf: bytes) -> None:
            fh.write(buf)

        def _flush_and_close_sync(fh: Any) -> None:
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()

        def _unlink_missing_ok_sync(p: Path) -> None:
            p.unlink(missing_ok=True)

        for uf in files:
            raw_name = Path(uf.filename or "").name.strip()
            if not raw_name or raw_name.startswith("."):
                skipped_files += 1
                continue
            ext = Path(raw_name).suffix.lower()
            if ext not in allowed_exts:
                skipped_files += 1
                continue

            stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(raw_name).stem).strip(". ") or "IMG"
            tmp_path = dest_dir / f".upload_{uuid.uuid4().hex}.part"
            file_written = 0
            tmp_fh: Any = None
            try:
                while True:
                    chunk = await uf.read(upload_chunk_bytes)
                    if not chunk:
                        break
                    if tmp_fh is None:
                        tmp_fh = await asyncio.to_thread(open, tmp_path, "wb")
                    await asyncio.to_thread(_write_chunk_sync, tmp_fh, chunk)
                    file_written += len(chunk)

                if tmp_fh is None or file_written == 0:
                    skipped_files += 1
                    continue

                await asyncio.to_thread(_flush_and_close_sync, tmp_fh)
                tmp_fh = None
                await asyncio.to_thread(_finalize_atomic_upload, tmp_path, dest_dir, stem, ext)
                saved_files += 1
                total_bytes += file_written
            finally:
                if tmp_fh is not None:
                    try:
                        await asyncio.to_thread(tmp_fh.close)
                    except Exception:
                        pass
                if tmp_path.exists():
                    try:
                        await asyncio.to_thread(_unlink_missing_ok_sync, tmp_path)
                    except Exception:
                        pass
                try:
                    await uf.close()
                except Exception:
                    pass

        if saved_files == 0:
            raise HTTPException(status_code=400, detail="未检测到受支持的照片格式（支持 JPG/PNG/WebP/HEIC/RAW 及实况 MOV）")

        resolved_lib = normalize_fs_path(ctx.ws.library_dir)
        folder = ctx.ws.db.add_or_get_folder(resolved_lib, "个人私有空间")
        disc = await asyncio.to_thread(ctx.ws.pipeline.fast_mount_folder, resolved_lib)

        job_id: str | None = None
        if auto_scan:
            job_id, is_new = ctx.ws.pipeline.register_or_reuse_scan_job(resolved_lib)
            if is_new:
                bg.add_task(
                    ctx.ws.pipeline.run_scan_and_classify,
                    resolved_lib,
                    job_id,
                    require_mounted_folder=True,
                    scope_to_target_folder=True,
                )

        folders_now = ctx.ws.db.list_folders_with_counts()
        folder_info = next((f for f in folders_now if f["id"] == folder["id"]), folder)
        return {
            "ok": True,
            "saved_files": saved_files,
            "skipped_files": skipped_files,
            "uploaded_bytes": total_bytes,
            "album_dir": str(dest_dir),
            "folder": folder_info,
            "discovery": disc,
            "auto_scan": auto_scan,
            "job_id": job_id,
        }

    @app.get("/api/v1/studio/folders")
    def studio_list_folders(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        return {"ok": True, "folders": ctx.ws.db.list_folders_with_counts()}

    @app.post("/api/v1/studio/folders")
    def studio_add_folder(
        req: AddFolderRequest,
        bg: BackgroundTasks,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        target = Path(req.path.strip())
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"目录不存在或无访问权限: {req.path}")
        resolved_str = _verify_user_path_or_403(ctx, target)
        is_own_lib = resolve_safe_path(resolved_str) == resolve_safe_path(ctx.ws.library_dir)
        disp_name = "个人私有空间" if is_own_lib else (os.path.basename(resolved_str.rstrip("/")) or resolved_str)

        db = ctx.ws.db
        pipeline = ctx.ws.pipeline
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

        if req.run_async:
            job_id, is_new = pipeline.register_or_reuse_scan_job(resolved_str)
            if is_new:
                bg.add_task(
                    pipeline.run_scan_and_classify,
                    resolved_str,
                    job_id,
                    require_mounted_folder=True,
                    scope_to_target_folder=True,
                )
            return {
                "ok": True,
                "folder": folder,
                "auto_scan": True,
                "job_id": job_id,
                "status": "running",
                "deduplicated": not is_new,
                "target_path": resolved_str,
            }
        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "scan", target_path=resolved_str)
        summary = pipeline.run_scan_and_classify(
            resolved_str,
            job_id,
            require_mounted_folder=True,
            scope_to_target_folder=True,
        )
        return {
            "ok": True,
            "folder": folder,
            "auto_scan": True,
            "job_id": job_id,
            "status": "completed",
            "summary": summary,
        }

    @app.post("/api/v1/studio/folders/{folder_id}/scan")
    def studio_rescan_folder(
        folder_id: int,
        bg: BackgroundTasks,
        run_async: bool = Query(default=True),
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        db = ctx.ws.db
        pipeline = ctx.ws.pipeline
        folder = db.get_folder(folder_id)
        if not folder:
            raise HTTPException(status_code=404, detail="文件夹不存在")
        _verify_user_path_or_403(ctx, folder["path"])
        target = Path(folder["path"])
        if not target.exists():
            raise HTTPException(status_code=400, detail=f"挂载目录当前不可达: {folder['path']}")
        pipeline.clear_path_cancellation(folder["path"])
        if run_async:
            job_id, is_new = pipeline.register_or_reuse_scan_job(folder["path"])
            if is_new:
                bg.add_task(
                    pipeline.run_scan_and_classify,
                    folder["path"],
                    job_id,
                    require_mounted_folder=True,
                    scope_to_target_folder=True,
                )
            return {
                "ok": True,
                "job_id": job_id,
                "status": "running",
                "deduplicated": not is_new,
                "target_path": folder["path"],
            }
        job_id = f"scan_{uuid.uuid4().hex[:10]}"
        db.create_job(job_id, "scan", target_path=folder["path"])
        summary = pipeline.run_scan_and_classify(
            folder["path"],
            job_id,
            require_mounted_folder=True,
            scope_to_target_folder=True,
        )
        return {"ok": True, "job_id": job_id, "status": "completed", "summary": summary}

    @app.post("/api/v1/studio/jobs/cancel")
    def studio_cancel_jobs(
        req: CancelJobRequest | None = None,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        target_jid = req.job_id if req else None
        cancelled = ctx.ws.pipeline.cancel_job(target_jid)
        return {"ok": True, "cancelled_jobs": cancelled}

    @app.delete("/api/v1/studio/folders/{folder_id}")
    def studio_remove_folder(
        folder_id: int,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        db = ctx.ws.db
        pipeline = ctx.ws.pipeline
        folder = db.get_folder(folder_id)
        if not folder:
            raise HTTPException(status_code=404, detail="文件夹不存在")

        cancelled_jobs = pipeline.cancel_jobs_for_path(folder["path"])
        removed = db.remove_folder(folder_id)
        if not removed:
            raise HTTPException(status_code=404, detail="文件夹不存在")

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
    def studio_batch_patch_tags(
        req: BatchTagPatchRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        for pid in req.photo_ids:
            ctx.ws.db.set_user_tag_override(
                photo_id=pid,
                tag=req.tag,
                state=req.state,
                schema_version=app_cfg.schema_version,
                note=req.note,
            )
        if req.tag in ("是否手机截图", "文档"):
            ctx.ws.pipeline.refresh_global_locations()
        probe_info = ctx.ws.pipeline.retrain_personal_probe()
        return {
            "ok": True,
            "updated": len(req.photo_ids),
            "tag": req.tag,
            "state": req.state,
            "personal_probe": probe_info,
        }

    @app.post("/api/v1/studio/photos/trash")
    def studio_trash_photos(
        req: PhotoIdsRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        cnt = ctx.ws.db.set_photos_trashed(req.photo_ids, True)
        return {"ok": True, "trashed": cnt}

    @app.post("/api/v1/studio/photos/restore")
    def studio_restore_photos(
        req: PhotoIdsRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        cnt = ctx.ws.db.set_photos_trashed(req.photo_ids, False)
        return {"ok": True, "restored": cnt}

    @app.post("/api/v1/studio/photos/remove")
    def studio_remove_photos(
        req: PhotoIdsRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        if req.delete_disk and auth_enabled:
            target_files: list[str] = []
            for pid in req.photo_ids:
                p = ctx.ws.db.get_photo(pid)
                if p:
                    target_files.extend(f["file_path"] for f in p.get("files", []) if not f.get("is_missing"))
            _verify_disk_delete_allowed_or_403(ctx, target_files)

        res = ctx.ws.db.remove_photos_from_library(req.photo_ids, delete_disk=req.delete_disk)
        if res.get("removed_from_db", 0) > 0:
            try:
                ctx.ws.pipeline.refresh_global_locations()
            except Exception:
                pass
        return {"ok": True, **res}

    @app.post("/api/v1/studio/reanalyze")
    def studio_reanalyze(
        req: ReanalyzeStudioRequest,
        bg: BackgroundTasks,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        job_id = f"reanalyze_{uuid.uuid4().hex[:10]}"
        ctx.ws.db.create_job(job_id, "reanalyze")
        if req.run_async:
            bg.add_task(
                ctx.ws.pipeline.reanalyze_photos,
                photo_ids=req.photo_ids,
                folder_id=req.folder_id,
                all_photos=req.all,
                job_id=job_id,
            )
            return {"ok": True, "job_id": job_id, "status": "running"}
        res = ctx.ws.pipeline.reanalyze_photos(
            photo_ids=req.photo_ids,
            folder_id=req.folder_id,
            all_photos=req.all,
            job_id=job_id,
        )
        return {"ok": True, **res}

    @app.get("/api/v1/studio/persons")
    def studio_list_persons(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        return {"ok": True, "persons": ctx.ws.db.list_persons()}

    @app.post("/api/v1/studio/persons/{person_id}/rename")
    def studio_rename_person(
        person_id: int,
        req: RenamePersonRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        if not req.name.strip():
            raise HTTPException(status_code=400, detail="人物名称不能为空")
        ctx.ws.db.rename_person(person_id, req.name.strip())
        return {"ok": True}

    @app.post("/api/v1/studio/persons/merge")
    def studio_merge_persons(
        req: MergePersonsRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        merged = ctx.ws.db.merge_persons(req.target_id, req.source_ids)
        return {"ok": True, "merged": merged}

    @app.get("/api/v1/studio/locations")
    def studio_list_locations(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        return {"ok": True, "locations": ctx.ws.db.list_locations()}

    @app.post("/api/v1/studio/locations/{location_id}/rename")
    def studio_rename_location(
        location_id: int,
        req: RenameLocationRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        if not req.name.strip():
            raise HTTPException(status_code=400, detail="地点名称不能为空")
        ctx.ws.db.rename_location(location_id, req.name.strip())
        return {"ok": True}

    @app.post("/api/v1/studio/locations/merge")
    def studio_merge_locations(
        req: MergeLocationsRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        merged = ctx.ws.db.merge_locations(req.target_id, req.source_ids)
        return {"ok": True, "merged": merged}

    @app.post("/api/v1/studio/photos/location")
    def studio_assign_photos_location(
        req: AssignPhotoLocationRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        res = ctx.ws.db.set_photos_location_manual(
            req.photo_ids, req.location_name, lat=req.lat, lon=req.lon
        )
        if not (req.location_name or "").strip() and req.lat is None and req.lon is None:
            ctx.ws.pipeline.refresh_global_locations()
        return {"ok": True, **res, "locations": ctx.ws.db.list_locations()}

    @app.get("/api/v1/studio/map/points")
    def studio_map_points(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        data = ctx.ws.db.get_map_photo_points(
            thumbs_dir=ctx.ws.thumbs_dir,
            work_cache_dir=ctx.ws.work_cache_dir,
        )
        return {"ok": True, **data}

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
        return [arcgis_street, arcgis_topo, osm_url]

    @app.get("/api/v1/studio/map/tiles/{style}/{z}/{x}/{y}")
    async def studio_map_tile(
        style: str,
        z: int,
        x: int,
        y: int,
        _ctx: AuthContext = Depends(require_auth),
    ) -> Response:
        safe_style = style if style in ("gaode", "immich", "satellite", "osm") else "gaode"
        if z < 0 or z > 19:
            raise HTTPException(status_code=400, detail="Invalid zoom level")
        n = 1 << z
        wrapped_x = ((x % n) + n) % n
        if y < 0 or y >= n:
            raise HTTPException(status_code=404, detail="Tile Y out of range")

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
    def studio_vlm_status(ctx: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        verifier = registry.get_verifier_provider()
        st = verifier.get_runtime_status() if hasattr(verifier, "get_runtime_status") else {"enabled": False}
        stats = ctx.ws.db.get_studio_stats()
        return {
            "ok": True,
            "vlm": st,
            "unified_memory": _read_meminfo_gib(),
            "untagged_count": stats.get("untagged_count", 0),
        }

    @app.post("/api/v1/studio/vlm/toggle")
    def studio_vlm_toggle(
        req: VLMToggleRequest,
        _ctx: AuthContext = Depends(require_admin),
    ) -> dict[str, Any]:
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
    def studio_vlm_analyze(
        req: VLMAnalyzeRequest,
        bg: BackgroundTasks,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        verifier = registry.get_verifier_provider()
        if not getattr(verifier, "enabled", False):
            raise HTTPException(status_code=400, detail="请先由管理员开启「快慢双系统 VLM」开关")
        if req.scope == "selected" and not req.photo_ids:
            raise HTTPException(status_code=400, detail="请先选择需要 VLM 精审的照片")

        job_id = f"vlm_{uuid.uuid4().hex[:10]}"
        ctx.ws.db.create_job(job_id, "vlm_assist")
        if req.run_async:
            bg.add_task(
                ctx.ws.pipeline.run_vlm_selective_assist,
                scope=req.scope,
                photo_ids=req.photo_ids,
                job_id=job_id,
            )
            return {"ok": True, "job_id": job_id, "status": "running"}
        summary = ctx.ws.pipeline.run_vlm_selective_assist(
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
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        from src.core.duplicates import detect_duplicate_groups

        safe_mode = mode if mode in ("exact", "strict", "burst") else "strict"
        emb_id = app_cfg.active_models["embedding"]
        report = detect_duplicate_groups(
            db=ctx.ws.db,
            vectors=ctx.ws.vectors,
            embedding_model_id=emb_id,
            mode=safe_mode,
            thumbs_dir=ctx.ws.thumbs_dir,
            work_cache_dir=ctx.ws.work_cache_dir,
        )
        return {"ok": True, **report}

    @app.post("/api/v1/studio/duplicates/resolve")
    def studio_resolve_duplicates(
        req: ResolveDuplicatesRequest,
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        from src.core.duplicates import resolve_duplicate_groups

        if not req.groups:
            raise HTTPException(status_code=400, detail="没有需要处理的重复照片组")

        if req.strategy == "delete_disk_duplicates" and auth_enabled:
            drop_paths: list[str] = []
            conn = ctx.ws.db._get_conn()
            for grp in req.groups:
                for dk in grp.drop_keys:
                    if dk.startswith("file:"):
                        fid = int(dk.split(":", 1)[1])
                        fr = conn.execute("SELECT file_path FROM photo_files WHERE file_id = ?", (fid,)).fetchone()
                        if fr:
                            drop_paths.append(fr["file_path"])
                    elif dk.startswith("photo:"):
                        pid = dk.split(":", 1)[1]
                        p = ctx.ws.db.get_photo(pid)
                        if p:
                            drop_paths.extend(f["file_path"] for f in p.get("files", []) if not f.get("is_missing"))
            _verify_disk_delete_allowed_or_403(ctx, drop_paths)

        payload_groups = [{"keep_key": g.keep_key, "drop_keys": g.drop_keys} for g in req.groups]
        summary = resolve_duplicate_groups(
            db=ctx.ws.db,
            groups_to_resolve=payload_groups,
            strategy=req.strategy,
            schema_version=app_cfg.schema_version,
        )
        ctx.ws.pipeline.refresh_global_locations()
        return {"ok": True, **summary}

    @app.post("/api/v1/studio/duplicates/restore-ignored")
    def studio_restore_ignored_duplicates(
        ctx: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        res = ctx.ws.db.restore_ignored_duplicate_files()
        ctx.ws.pipeline.refresh_global_locations()
        return {"ok": True, **res}

    @app.get("/api/v1/studio/events")
    async def studio_sse_events(
        ctx: AuthContext = Depends(require_auth),
    ) -> StreamingResponse:
        pipeline = ctx.ws.pipeline
        queue = pipeline.events.subscribe()

        async def event_generator():
            try:
                yield f"data: {json.dumps({'type': 'connected', 'user_id': ctx.user['user_id']}, ensure_ascii=False)}\n\n"
                while not pipeline.is_shutting_down:
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                        if ev.get("type") == "server_shutdown" or pipeline.is_shutting_down:
                            break
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        if pipeline.is_shutting_down:
                            break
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
    # 3. Authenticated Per-User Media Routes & Frontend Static Assets
    # ==================================================================
    @app.get("/media/thumbs/{rel_path:path}", include_in_schema=False)
    def serve_user_media_thumb(
        rel_path: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> FileResponse:
        root = ctx.ws.thumbs_dir.resolve()
        target = (root / rel_path).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(status_code=404, detail="Media thumbnail not found")
        media = "image/webp" if target.suffix.lower() == ".webp" else None
        return FileResponse(target, media_type=media, headers=_private_media_headers())

    @app.get("/media/work/{rel_path:path}", include_in_schema=False)
    def serve_user_media_work(
        rel_path: str,
        ctx: AuthContext = Depends(require_auth),
    ) -> FileResponse:
        root = ctx.ws.work_cache_dir.resolve()
        target = (root / rel_path).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(status_code=404, detail="Media preview not found")
        media = "image/webp" if target.suffix.lower() == ".webp" else None
        return FileResponse(target, media_type=media, headers=_private_media_headers())

    app.add_middleware(_make_asset_cache_middleware)

    web_dir = app_cfg.project_root / "web"
    if (web_dir / "css").is_dir():
        app.mount("/css", StaticFiles(directory=str(web_dir / "css")), name="web_css")
    if (web_dir / "js").is_dir():
        app.mount("/js", StaticFiles(directory=str(web_dir / "js")), name="web_js")
    if (web_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(web_dir / "assets")), name="web_assets")

    @app.get("/favicon.ico", include_in_schema=False)
    def serve_favicon() -> FileResponse:
        ico = web_dir / "assets" / "favicon.ico"
        if not ico.is_file():
            raise HTTPException(status_code=404, detail="Favicon not found")
        return FileResponse(ico, media_type="image/x-icon")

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
