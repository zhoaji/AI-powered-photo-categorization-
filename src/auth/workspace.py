"""Per-user isolated workspace vault manager sharing a single GPU ModelRegistry & SFace session."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any

from src.core.config import AppConfig
from src.core.db import PhotoDatabase
from src.core.person_cluster import SFaceIdentityExtractor
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry
from src.worker.pipeline import PhotoPipeline


@dataclass
class UserWorkspace:
    user_id: str
    root_dir: Path
    db_path: Path
    lancedb_dir: Path
    thumbs_dir: Path
    work_cache_dir: Path
    probe_dir: Path
    library_dir: Path
    db: PhotoDatabase
    vectors: VectorStore
    pipeline: PhotoPipeline


class UserWorkspaceManager:
    """
    Manages physically isolated per-user data vaults (`data/users/<user_id>/...`)
    while sharing ONE process-wide `ModelRegistry`, ONE `SFaceIdentityExtractor`,
    and ONE fair `gpu_infer_lock` so 16GB Jetson Orin memory stays flat regardless of user count.
    """

    def __init__(
        self,
        cfg: AppConfig,
        registry: ModelRegistry,
        *,
        users_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.registry = registry
        self.users_dir = users_dir
        self.users_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._gpu_infer_lock = threading.RLock()
        self._shared_sface = SFaceIdentityExtractor(
            models_dir=cfg.resolve_path(cfg.runtime["models_dir"]),
        )
        self._workspaces: dict[str, UserWorkspace] = {}

    def user_root(self, user_id: str) -> Path:
        return self.users_dir / user_id

    def user_library_dir(self, user_id: str) -> Path:
        lib = self.user_root(user_id) / "library"
        lib.mkdir(parents=True, exist_ok=True)
        return lib

    def migrate_legacy_library_to_initial_admin(self, admin_user_id: str) -> dict[str, Any]:
        """
        Seamlessly adopt any pre-existing single-tenant `data/db/photos.db`, `lancedb`,
        `thumbs`, `cache_work`, and `linear_probe_*.joblib` into the initial admin's vault,
        updating cached absolute paths in SQLite so 100% of existing scanned photos, tags,
        locations, and face avatars remain intact without re-scanning.
        """
        marker = self.users_dir / ".legacy_migrated"
        legacy_db = self.cfg.resolve_path(self.cfg.runtime["db_path"])
        if marker.exists() or not legacy_db.is_file():
            return {"migrated": False}

        target_root = self.user_root(admin_user_id)
        # Avoid self-migration if db_path already points inside users_dir
        try:
            if legacy_db.resolve().is_relative_to(self.users_dir.resolve()):
                return {"migrated": False}
        except Exception:
            pass

        target_db_dir = target_root / "db"
        target_db_path = target_db_dir / "photos.db"
        target_lancedb = target_db_dir / "lancedb"
        target_thumbs = target_root / "thumbs"
        target_work = target_root / "cache_work"
        target_probe = target_root / "probe"
        target_lib = target_root / "library"

        for d in (target_db_dir, target_probe, target_lib):
            d.mkdir(parents=True, exist_ok=True)

        legacy_lancedb = self.cfg.resolve_path(self.cfg.runtime["lancedb_dir"])
        legacy_thumbs = self.cfg.resolve_path(self.cfg.runtime["thumbs_dir"])
        legacy_work = self.cfg.resolve_path(self.cfg.runtime["work_cache_dir"])
        models_dir = self.cfg.resolve_path(self.cfg.runtime["models_dir"])

        # 1. Safely checkpoint & backup legacy SQLite WAL database into target_db_path
        src_conn = sqlite3.connect(str(legacy_db), timeout=30.0)
        try:
            try:
                src_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass
            dst_conn = sqlite3.connect(str(target_db_path), timeout=30.0)
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
        finally:
            src_conn.close()

        # Remove legacy db files after verified backup so workspace stays clean
        for suffix in ("", "-wal", "-shm"):
            cand = Path(f"{legacy_db}{suffix}")
            if cand.is_file():
                try:
                    cand.unlink()
                except OSError:
                    pass

        # 2. Move LanceDB vector store, thumbnails, working image cache, and personal linear probes
        if legacy_lancedb.is_dir() and not target_lancedb.exists():
            shutil.move(str(legacy_lancedb), str(target_lancedb))
        if legacy_thumbs.is_dir() and not target_thumbs.exists():
            shutil.move(str(legacy_thumbs), str(target_thumbs))
        if legacy_work.is_dir() and not target_work.exists():
            shutil.move(str(legacy_work), str(target_work))

        target_thumbs.mkdir(parents=True, exist_ok=True)
        target_work.mkdir(parents=True, exist_ok=True)

        if models_dir.is_dir():
            for probe_file in models_dir.glob("linear_probe_*.joblib"):
                shutil.move(str(probe_file), str(target_probe / probe_file.name))

        # 3. Rewrite cached media prefixes inside migrated photos.db
        old_thumbs_pfx = str(legacy_thumbs.resolve()).rstrip("/") + "/"
        new_thumbs_pfx = str(target_thumbs.resolve()).rstrip("/") + "/"
        old_work_pfx = str(legacy_work.resolve()).rstrip("/") + "/"
        new_work_pfx = str(target_work.resolve()).rstrip("/") + "/"

        fix_conn = sqlite3.connect(str(target_db_path), timeout=30.0)
        try:
            with fix_conn:
                fix_conn.execute(
                    """
                    UPDATE photos SET
                        thumb_path = CASE WHEN thumb_path LIKE ? THEN REPLACE(thumb_path, ?, ?) ELSE thumb_path END,
                        work_img_path = CASE WHEN work_img_path LIKE ? THEN REPLACE(work_img_path, ?, ?) ELSE work_img_path END,
                        upper_img_path = CASE WHEN upper_img_path LIKE ? THEN REPLACE(upper_img_path, ?, ?) ELSE upper_img_path END,
                        mid_img_path = CASE WHEN mid_img_path LIKE ? THEN REPLACE(mid_img_path, ?, ?) ELSE mid_img_path END
                    """,
                    (
                        f"{old_thumbs_pfx}%",
                        old_thumbs_pfx,
                        new_thumbs_pfx,
                        f"{old_work_pfx}%",
                        old_work_pfx,
                        new_work_pfx,
                        f"{old_work_pfx}%",
                        old_work_pfx,
                        new_work_pfx,
                        f"{old_work_pfx}%",
                        old_work_pfx,
                        new_work_pfx,
                    ),
                )
                fix_conn.execute(
                    """
                    UPDATE photo_faces
                    SET avatar_path = REPLACE(avatar_path, ?, ?)
                    WHERE avatar_path LIKE ?
                    """,
                    (old_thumbs_pfx, new_thumbs_pfx, f"{old_thumbs_pfx}%"),
                )
                fix_conn.execute(
                    """
                    UPDATE photo_signals
                    SET payload_json = REPLACE(payload_json, ?, ?)
                    WHERE signal_type = 'sface_identities' AND payload_json LIKE ?
                    """,
                    (old_thumbs_pfx, new_thumbs_pfx, f"%{old_thumbs_pfx}%"),
                )
        finally:
            fix_conn.close()

        marker.write_text(admin_user_id, encoding="utf-8")
        return {"migrated": True, "admin_user_id": admin_user_id}

    def get_workspace(self, user_id: str) -> UserWorkspace:
        with self._lock:
            existing = self._workspaces.get(user_id)
            if existing is not None:
                return existing

            root_dir = self.user_root(user_id)
            db_path = root_dir / "db" / "photos.db"
            lancedb_dir = root_dir / "db" / "lancedb"
            thumbs_dir = root_dir / "thumbs"
            work_cache_dir = root_dir / "cache_work"
            probe_dir = root_dir / "probe"
            library_dir = root_dir / "library"

            for d in (db_path.parent, lancedb_dir, thumbs_dir, work_cache_dir, probe_dir, library_dir):
                d.mkdir(parents=True, exist_ok=True)

            db = PhotoDatabase(db_path)
            vectors = VectorStore(lancedb_dir)
            pipeline = PhotoPipeline(
                self.cfg,
                db,
                vectors,
                self.registry,
                work_cache_dir=work_cache_dir,
                thumbs_dir=thumbs_dir,
                probe_dir=probe_dir,
                person_extractor=self._shared_sface,
                gpu_infer_lock=self._gpu_infer_lock,
            )

            # Clean orphaned running jobs & sync locations on initial lazy load of user's vault
            try:
                with db.transaction() as conn:
                    conn.execute("UPDATE jobs SET status = 'interrupted' WHERE status = 'running'")
                db.purge_unmounted_files()
                pipeline._refresh_global_trips()
                pipeline.refresh_global_locations()
            except Exception:
                pass

            ws = UserWorkspace(
                user_id=user_id,
                root_dir=root_dir,
                db_path=db_path,
                lancedb_dir=lancedb_dir,
                thumbs_dir=thumbs_dir,
                work_cache_dir=work_cache_dir,
                probe_dir=probe_dir,
                library_dir=library_dir,
                db=db,
                vectors=vectors,
                pipeline=pipeline,
            )
            self._workspaces[user_id] = ws
            return ws

    def get_user_quick_stats(self, user_id: str) -> dict[str, int]:
        """Lightweight summary of a user's isolated photo library for Admin User Management."""
        db_file = self.user_root(user_id) / "db" / "photos.db"
        if not db_file.is_file():
            return {"total_photos": 0, "total_bytes": 0, "folders_count": 0}
        try:
            ws = self.get_workspace(user_id)
            st = ws.db.get_studio_stats()
            folders = ws.db.list_folders_with_counts()
            return {
                "total_photos": int(st.get("total_photos", 0)),
                "total_bytes": int(st.get("total_bytes", 0)),
                "folders_count": len(folders),
            }
        except Exception:
            return {"total_photos": 0, "total_bytes": 0, "folders_count": 0}

    def delete_workspace(self, user_id: str, *, delete_private_library: bool = False) -> None:
        with self._lock:
            ws = self._workspaces.pop(user_id, None)
        if ws is not None:
            try:
                ws.pipeline.cancel_job(None)
            except Exception:
                pass

        root_dir = self.user_root(user_id)
        if not root_dir.exists():
            return

        if delete_private_library:
            shutil.rmtree(root_dir, ignore_errors=True)
        else:
            for sub in ("db", "thumbs", "cache_work", "probe"):
                sp = root_dir / sub
                if sp.exists():
                    shutil.rmtree(sp, ignore_errors=True)

    def refuse_all_loaded_workspaces(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._workspaces.items())
        out: dict[str, Any] = {}
        for uid, ws in items:
            out[uid] = ws.pipeline.refuse_all()
        return out

    def request_shutdown_all(self) -> None:
        """Signal all loaded user pipelines & SSE streams to stop immediately on SIGTERM/SIGINT."""
        with self._lock:
            items = list(self._workspaces.values())
        for ws in items:
            try:
                ws.pipeline.request_shutdown()
            except Exception:
                pass

    def close_all(self) -> None:
        """Flush LanceDB vectors and checkpoint/close all per-user SQLite WAL databases."""
        with self._lock:
            items = list(self._workspaces.values())
        for ws in items:
            try:
                ws.vectors.flush()
            except Exception:
                pass
            try:
                ws.db.close()
            except Exception:
                pass
