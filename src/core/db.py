"""SQLite WAL data access layer with content-hash deduplication, model versioning, user overrides,
person identity clustering, folder management, Live Photo pairing, and Studio multi-dimensional queries."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

HEIC_EXTS = {".heic", ".heif"}
RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def classify_format_group(filename: str, is_live: bool = False) -> tuple[str, str]:
    ext = Path(filename).suffix.lower()
    clean_ext = ext.lstrip(".") or "jpg"
    if is_live:
        return "live", clean_ext
    if ext in RAW_EXTS:
        return "raw", clean_ext
    if ext in HEIC_EXTS:
        return "heic", clean_ext
    return "standard", clean_ext


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS photos (
    photo_id        TEXT PRIMARY KEY,
    width           INTEGER,
    height          INTEGER,
    aspect_ratio    REAL,
    mime_type       TEXT,
    taken_at        TEXT,
    gps_lat         REAL,
    gps_lon         REAL,
    has_camera_exif INTEGER DEFAULT 0,
    exif_json       TEXT,
    trip_id         TEXT,
    work_img_path   TEXT,
    upper_img_path  TEXT,
    mid_img_path    TEXT,
    thumb_path      TEXT,
    is_long_image   INTEGER DEFAULT 0,
    is_trashed      INTEGER DEFAULT 0,
    location_id     INTEGER,
    location_source TEXT,
    location_override INTEGER DEFAULT 0,
    status          TEXT DEFAULT 'pending',
    error_msg       TEXT,
    updated_at      TEXT
);

CREATE TABLE IF NOT EXISTS photo_files (
    file_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path       TEXT NOT NULL UNIQUE,
    photo_id        TEXT NOT NULL REFERENCES photos(photo_id),
    file_size       INTEGER,
    mtime           REAL,
    folder_hint     TEXT,
    filename        TEXT,
    live_video_path TEXT,
    is_missing      INTEGER DEFAULT 0,
    is_ignored      INTEGER DEFAULT 0,
    last_seen_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_photo_files_photo_id ON photo_files(photo_id);
CREATE INDEX IF NOT EXISTS idx_photo_files_missing ON photo_files(is_missing);

CREATE TABLE IF NOT EXISTS folders (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    path            TEXT NOT NULL UNIQUE,
    name            TEXT NOT NULL,
    created_at      TEXT
);

CREATE TABLE IF NOT EXISTS trips (
    trip_id           TEXT PRIMARY KEY,
    start_at          TEXT NOT NULL,
    end_at            TEXT NOT NULL,
    center_lat        REAL,
    center_lon        REAL,
    dist_from_home_km REAL,
    photo_count       INTEGER
);

CREATE INDEX IF NOT EXISTS idx_photos_trip_id ON photos(trip_id);
CREATE INDEX IF NOT EXISTS idx_photos_taken_at ON photos(taken_at);

CREATE TABLE IF NOT EXISTS locations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    loc_key         TEXT NOT NULL UNIQUE,
    name            TEXT NOT NULL,
    region          TEXT,
    center_lat      REAL,
    center_lon      REAL,
    is_home         INTEGER DEFAULT 0,
    is_user_named   INTEGER DEFAULT 0,
    cover_photo_id  TEXT,
    created_at      TEXT
);

CREATE TABLE IF NOT EXISTS photo_signals (
    photo_id        TEXT NOT NULL,
    signal_type     TEXT NOT NULL,
    model_id        TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    created_at      TEXT,
    PRIMARY KEY (photo_id, signal_type, model_id)
);

CREATE TABLE IF NOT EXISTS photo_tags (
    photo_id         TEXT NOT NULL,
    tag              TEXT NOT NULL,
    state            TEXT DEFAULT 'active',
    confidence       REAL NOT NULL,
    source           TEXT NOT NULL,
    schema_version   TEXT NOT NULL,
    is_user_override INTEGER DEFAULT 0,
    evidence_json    TEXT,
    updated_at       TEXT,
    PRIMARY KEY (photo_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_photo_tags_tag_state ON photo_tags(tag, state);

CREATE TABLE IF NOT EXISTS persons (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    is_user_named   INTEGER DEFAULT 0,
    centroid_json   TEXT NOT NULL,
    sample_count    INTEGER DEFAULT 1,
    cover_face_id   INTEGER,
    created_at      TEXT
);

CREATE TABLE IF NOT EXISTS photo_faces (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id        TEXT NOT NULL REFERENCES photos(photo_id),
    person_id       INTEGER NOT NULL REFERENCES persons(id),
    bbox_json       TEXT NOT NULL,
    score           REAL NOT NULL,
    avatar_path     TEXT NOT NULL,
    embedding_json  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_photo_faces_photo_id ON photo_faces(photo_id);
CREATE INDEX IF NOT EXISTS idx_photo_faces_person_id ON photo_faces(person_id);

CREATE TABLE IF NOT EXISTS review_queue (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id        TEXT NOT NULL,
    reason          TEXT NOT NULL,
    crop_bbox_json  TEXT,
    status          TEXT DEFAULT 'queued',
    result_json     TEXT,
    created_at      TEXT,
    updated_at      TEXT
);

CREATE INDEX IF NOT EXISTS idx_review_queue_status ON review_queue(status);

CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    job_type        TEXT NOT NULL,
    target_path     TEXT,
    model_id        TEXT,
    status          TEXT NOT NULL,
    total_items     INTEGER DEFAULT 0,
    processed_items INTEGER DEFAULT 0,
    detail_json     TEXT,
    created_at      TEXT,
    updated_at      TEXT
);
"""


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return -1.0
    return sum(x * y for x, y in zip(a, b))


def _l2_norm_list(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    if n <= 1e-8:
        return vec
    return [x / n for x in vec]


class PhotoDatabase:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._conns_lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            self._local.conn = conn
            with self._conns_lock:
                self._conns.append(conn)
        return conn

    def close(self) -> None:
        """Close all thread-local connections and truncate WAL so -wal/-shm files are cleanly folded & removed."""
        with self._write_lock:
            with self._conns_lock:
                conns = list(self._conns)
                self._conns.clear()
            self._local = threading.local()
            for c in conns:
                try:
                    c.close()
                except Exception:
                    pass
            if self.db_path.is_file():
                try:
                    ckpt = sqlite3.connect(str(self.db_path), timeout=5.0)
                    try:
                        ckpt.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    finally:
                        ckpt.close()
                except Exception:
                    pass

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._get_conn()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            # Idempotent column migrations for databases created before frontend merge
            p_cols = {r["name"] for r in conn.execute("PRAGMA table_info(photos)").fetchall()}
            if "is_trashed" not in p_cols:
                conn.execute("ALTER TABLE photos ADD COLUMN is_trashed INTEGER DEFAULT 0")
            if "location_id" not in p_cols:
                conn.execute("ALTER TABLE photos ADD COLUMN location_id INTEGER")
            if "location_source" not in p_cols:
                conn.execute("ALTER TABLE photos ADD COLUMN location_source TEXT")
            if "location_override" not in p_cols:
                conn.execute("ALTER TABLE photos ADD COLUMN location_override INTEGER DEFAULT 0")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_location_id ON photos(location_id)")
            pf_cols = {r["name"] for r in conn.execute("PRAGMA table_info(photo_files)").fetchall()}
            if "live_video_path" not in pf_cols:
                conn.execute("ALTER TABLE photo_files ADD COLUMN live_video_path TEXT")
            if "is_ignored" not in pf_cols:
                conn.execute("ALTER TABLE photo_files ADD COLUMN is_ignored INTEGER DEFAULT 0")
            pe_cols = {r["name"] for r in conn.execute("PRAGMA table_info(persons)").fetchall()}
            if "is_user_named" not in pe_cols:
                conn.execute("ALTER TABLE persons ADD COLUMN is_user_named INTEGER DEFAULT 0")
                conn.execute(
                    "UPDATE persons SET is_user_named = 1 WHERE TRIM(name) NOT GLOB '人物 [0-9]*' AND TRIM(name) NOT GLOB '人物[0-9]*'"
                )

    # ------------------------------------------------------------------
    # Photo & File Path Deduplication Layer
    # ------------------------------------------------------------------
    def get_file_record(self, file_path: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM photo_files WHERE file_path = ?", (file_path,)
        ).fetchone()
        return dict(row) if row else None

    def get_photo_thumb_path(self, photo_id: str) -> str | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT thumb_path FROM photos WHERE photo_id = ?", (photo_id,)
        ).fetchone()
        return str(row["thumb_path"]) if row and row["thumb_path"] else None

    def get_photo_preview_paths(self, photo_id: str) -> tuple[str | None, str | None] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT work_img_path, thumb_path FROM photos WHERE photo_id = ?", (photo_id,)
        ).fetchone()
        if not row:
            return None
        work = str(row["work_img_path"]) if row["work_img_path"] else None
        thumb = str(row["thumb_path"]) if row["thumb_path"] else None
        return (work, thumb)

    def get_photo_primary_file_path(self, photo_id: str) -> str | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT file_path FROM photo_files WHERE photo_id = ? AND is_missing = 0 ORDER BY file_id ASC LIMIT 1",
            (photo_id,),
        ).fetchone()
        return str(row["file_path"]) if row and row["file_path"] else None

    def update_lazy_media_cache(
        self,
        photo_id: str,
        *,
        width: int = 0,
        height: int = 0,
        mime_type: str | None = None,
        thumb_path: str | None = None,
        work_img_path: str | None = None,
    ) -> None:
        aspect = round(max(width, height) / max(1, min(width, height)), 4) if (width > 0 and height > 0) else None
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE photos SET
                    width = CASE WHEN (width IS NULL OR width = 0) AND ? > 0 THEN ? ELSE width END,
                    height = CASE WHEN (height IS NULL OR height = 0) AND ? > 0 THEN ? ELSE height END,
                    aspect_ratio = COALESCE(aspect_ratio, ?),
                    mime_type = COALESCE(mime_type, ?),
                    thumb_path = COALESCE(?, thumb_path),
                    work_img_path = COALESCE(?, work_img_path)
                WHERE photo_id = ?
                """,
                (width, width, height, height, aspect, mime_type, thumb_path, work_img_path, photo_id),
            )

    @staticmethod
    def _conn_mounted_prefixes(conn: sqlite3.Connection) -> list[str]:
        rows = conn.execute("SELECT path FROM folders").fetchall()
        return [str(r["path"]).rstrip("/") for r in rows if r["path"]]

    @staticmethod
    def _is_path_under_prefixes(file_path: str, prefixes: list[str]) -> bool:
        if not prefixes:
            return False
        norm = str(file_path).rstrip("/")
        return any(norm == p or norm.startswith(f"{p}/") for p in prefixes)

    def is_path_under_mounted_folders(self, target_path: str) -> bool:
        conn = self._get_conn()
        prefixes = self._conn_mounted_prefixes(conn)
        return self._is_path_under_prefixes(target_path, prefixes)

    def photo_has_active_file(self, photo_id: str, require_mounted_folder: bool = False) -> bool:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT file_path FROM photo_files WHERE photo_id = ? AND is_missing = 0",
            (photo_id,),
        ).fetchall()
        if not rows:
            return False
        if not require_mounted_folder:
            return True
        prefixes = self._conn_mounted_prefixes(conn)
        return any(self._is_path_under_prefixes(r["file_path"], prefixes) for r in rows)

    def get_photo(self, photo_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM photos WHERE photo_id = ?", (photo_id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        files = conn.execute(
            "SELECT file_path, folder_hint, filename, file_size, live_video_path, is_missing "
            "FROM photo_files WHERE photo_id = ?",
            (photo_id,),
        ).fetchall()
        data["files"] = [dict(f) for f in files]
        tags = conn.execute(
            "SELECT tag, state, confidence, source, schema_version, is_user_override, evidence_json, updated_at "
            "FROM photo_tags WHERE photo_id = ? ORDER BY confidence DESC",
            (photo_id,),
        ).fetchall()
        data["tags"] = [
            {
                **dict(t),
                "evidence": json.loads(t["evidence_json"]) if t["evidence_json"] else None,
            }
            for t in tags
        ]
        loc_info = None
        if data.get("location_id"):
            lrow = conn.execute(
                "SELECT id, name, region, center_lat, center_lon, is_home FROM locations WHERE id = ?",
                (data["location_id"],),
            ).fetchone()
            if lrow:
                loc_info = {
                    "id": int(lrow["id"]),
                    "name": lrow["name"],
                    "region": lrow["region"] or "",
                    "center_lat": lrow["center_lat"],
                    "center_lon": lrow["center_lon"],
                    "is_home": bool(lrow["is_home"]),
                    "source": data.get("location_source") or "gps",
                    "is_user_override": bool(data.get("location_override")),
                }
        data["location"] = loc_info
        return data

    def upsert_photo_and_file(
        self,
        *,
        photo_id: str,
        file_path: str,
        file_size: int,
        mtime: float,
        folder_hint: str,
        filename: str,
        live_video_path: str | None = None,
        width: int | None = None,
        height: int | None = None,
        mime_type: str | None = None,
        taken_at: str | None = None,
        gps_lat: float | None = None,
        gps_lon: float | None = None,
        has_camera_exif: bool = False,
        exif_dict: dict[str, Any] | None = None,
        work_img_path: str | None = None,
        upper_img_path: str | None = None,
        mid_img_path: str | None = None,
        thumb_path: str | None = None,
        is_long_image: bool = False,
        require_mounted_folder: bool = False,
    ) -> bool:
        """Upsert content-addressed photo and file mapping. Returns True if photo already indexed."""
        now = utc_now_iso()
        aspect = round(max(width, height) / max(1, min(width, height)), 4) if (width and height) else None
        with self.transaction() as conn:
            if require_mounted_folder:
                prefixes = self._conn_mounted_prefixes(conn)
                if not self._is_path_under_prefixes(file_path, prefixes):
                    return False
            existing = conn.execute(
                "SELECT status FROM photos WHERE photo_id = ?", (photo_id,)
            ).fetchone()
            already_indexed = bool(existing and existing["status"] == "indexed")

            if existing is None:
                conn.execute(
                    """
                    INSERT INTO photos (
                        photo_id, width, height, aspect_ratio, mime_type, taken_at,
                        gps_lat, gps_lon, has_camera_exif, exif_json,
                        work_img_path, upper_img_path, mid_img_path, thumb_path,
                        is_long_image, is_trashed, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'pending', ?)
                    """,
                    (
                        photo_id,
                        width,
                        height,
                        aspect,
                        mime_type,
                        taken_at,
                        gps_lat,
                        gps_lon,
                        int(has_camera_exif),
                        json.dumps(exif_dict or {}, ensure_ascii=False),
                        work_img_path,
                        upper_img_path,
                        mid_img_path,
                        thumb_path,
                        int(is_long_image),
                        now,
                    ),
                )
            elif width and height:
                conn.execute(
                    """
                    UPDATE photos SET
                        width = COALESCE(?, width),
                        height = COALESCE(?, height),
                        aspect_ratio = COALESCE(?, aspect_ratio),
                        mime_type = COALESCE(?, mime_type),
                        taken_at = COALESCE(?, taken_at),
                        gps_lat = COALESCE(?, gps_lat),
                        gps_lon = COALESCE(?, gps_lon),
                        has_camera_exif = CASE WHEN ? = 1 THEN 1 ELSE has_camera_exif END,
                        work_img_path = COALESCE(?, work_img_path),
                        upper_img_path = COALESCE(?, upper_img_path),
                        mid_img_path = COALESCE(?, mid_img_path),
                        thumb_path = COALESCE(?, thumb_path),
                        is_long_image = ?,
                        status = CASE WHEN status = 'error' THEN 'pending' ELSE status END,
                        error_msg = CASE WHEN status = 'error' THEN NULL ELSE error_msg END,
                        updated_at = ?
                    WHERE photo_id = ?
                    """,
                    (
                        width,
                        height,
                        aspect,
                        mime_type,
                        taken_at,
                        gps_lat,
                        gps_lon,
                        int(has_camera_exif),
                        work_img_path,
                        upper_img_path,
                        mid_img_path,
                        thumb_path,
                        int(is_long_image),
                        now,
                        photo_id,
                    ),
                )

            conn.execute(
                """
                INSERT INTO photo_files (
                    file_path, photo_id, file_size, mtime, folder_hint, filename, live_video_path, is_missing, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    photo_id = excluded.photo_id,
                    file_size = excluded.file_size,
                    mtime = excluded.mtime,
                    folder_hint = excluded.folder_hint,
                    filename = excluded.filename,
                    live_video_path = COALESCE(excluded.live_video_path, photo_files.live_video_path),
                    is_missing = 0,
                    last_seen_at = excluded.last_seen_at
                """,
                (file_path, photo_id, file_size, mtime, folder_hint, filename, live_video_path, now),
            )
        return already_indexed

    def bulk_register_discovered_files(
        self,
        entries: list[dict[str, Any]],
        require_mounted_folder: bool = True,
    ) -> dict[str, int]:
        """
        Zero-Scan Instant Folder Discovery bulk registration:
        Inserts newly discovered files as `status = 'unscanned'` in a single fast SQLite transaction
        so all photos in an added folder can be viewed immediately without running Pass-1/Pass-2 scanning.
        """
        if not entries:
            return {"newly_registered": 0, "already_present": 0}

        now = utc_now_iso()
        newly_registered = 0
        already_present = 0

        with self.transaction() as conn:
            prefixes = self._conn_mounted_prefixes(conn) if require_mounted_folder else []

            # Pre-fetch existing file mappings in 500-path chunks
            all_paths = [e["file_path"] for e in entries]
            existing_by_path: dict[str, sqlite3.Row] = {}
            for i in range(0, len(all_paths), 500):
                sub = all_paths[i : i + 500]
                ph = ",".join("?" for _ in sub)
                for row in conn.execute(
                    f"SELECT file_path, photo_id, is_missing, COALESCE(is_ignored, 0) AS is_ignored FROM photo_files WHERE file_path IN ({ph})",
                    sub,
                ).fetchall():
                    existing_by_path[row["file_path"]] = row

            for e in entries:
                fpath = e["file_path"]
                if require_mounted_folder and not self._is_path_under_prefixes(fpath, prefixes):
                    continue
                ex = existing_by_path.get(fpath)
                if ex is not None:
                    already_present += 1
                    if int(ex["is_ignored"] or 0) == 1:
                        continue
                    if int(ex["is_missing"] or 0) == 1 or e.get("live_video_path"):
                        conn.execute(
                            """
                            UPDATE photo_files
                            SET is_missing = 0,
                                file_size = ?,
                                mtime = ?,
                                live_video_path = COALESCE(?, live_video_path),
                                last_seen_at = ?
                            WHERE file_path = ?
                            """,
                            (e["file_size"], e["mtime"], e.get("live_video_path"), now, fpath),
                        )
                    continue

                temp_pid = e["temp_photo_id"]
                conn.execute(
                    """
                    INSERT OR IGNORE INTO photos (
                        photo_id, width, height, taken_at, is_trashed, status, updated_at
                    ) VALUES (?, 0, 0, ?, 0, 'unscanned', ?)
                    """,
                    (temp_pid, e.get("taken_at") or None, now),
                )
                conn.execute(
                    """
                    INSERT INTO photo_files (
                        file_path, photo_id, file_size, mtime, folder_hint, filename, live_video_path, is_missing, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                    ON CONFLICT(file_path) DO UPDATE SET
                        photo_id = excluded.photo_id,
                        file_size = excluded.file_size,
                        mtime = excluded.mtime,
                        folder_hint = excluded.folder_hint,
                        filename = excluded.filename,
                        live_video_path = COALESCE(excluded.live_video_path, photo_files.live_video_path),
                        is_missing = 0,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        fpath,
                        temp_pid,
                        e["file_size"],
                        e["mtime"],
                        e["folder_hint"],
                        e["filename"],
                        e.get("live_video_path"),
                        now,
                    ),
                )
                newly_registered += 1

        return {"newly_registered": newly_registered, "already_present": already_present}

    def promote_unscanned_photo(
        self,
        *,
        old_photo_id: str,
        new_photo_id: str,
        file_path: str,
        file_size: int,
        mtime: float,
        folder_hint: str,
        filename: str,
        live_video_path: str | None = None,
        width: int | None = None,
        height: int | None = None,
        mime_type: str | None = None,
        taken_at: str | None = None,
        gps_lat: float | None = None,
        gps_lon: float | None = None,
        has_camera_exif: bool = False,
        exif_dict: dict[str, Any] | None = None,
        work_img_path: str | None = None,
        upper_img_path: str | None = None,
        mid_img_path: str | None = None,
        thumb_path: str | None = None,
        is_long_image: bool = False,
        require_mounted_folder: bool = False,
    ) -> bool:
        """
        Promote a temporary `_unscanned_` photo record to its true blake3 content hash ID when user starts scanning,
        preserving any manual user tags, trash state, or manual map location overrides applied before scanning!
        """
        if old_photo_id == new_photo_id:
            return self.upsert_photo_and_file(
                photo_id=new_photo_id,
                file_path=file_path,
                file_size=file_size,
                mtime=mtime,
                folder_hint=folder_hint,
                filename=filename,
                live_video_path=live_video_path,
                width=width,
                height=height,
                mime_type=mime_type,
                taken_at=taken_at,
                gps_lat=gps_lat,
                gps_lon=gps_lon,
                has_camera_exif=has_camera_exif,
                exif_dict=exif_dict,
                work_img_path=work_img_path,
                upper_img_path=upper_img_path,
                mid_img_path=mid_img_path,
                thumb_path=thumb_path,
                is_long_image=is_long_image,
                require_mounted_folder=require_mounted_folder,
            )

        now = utc_now_iso()
        aspect = round(max(width, height) / max(1, min(width, height)), 4) if (width and height) else None
        old_lazy_caches: list[str] = []

        with self.transaction() as conn:
            if require_mounted_folder:
                prefixes = self._conn_mounted_prefixes(conn)
                if not self._is_path_under_prefixes(file_path, prefixes):
                    return False

            old_row = conn.execute(
                """
                SELECT is_trashed, location_id, location_source, COALESCE(location_override, 0) AS location_override,
                       thumb_path, work_img_path
                FROM photos WHERE photo_id = ?
                """,
                (old_photo_id,),
            ).fetchone()
            if old_row:
                for col in ("thumb_path", "work_img_path"):
                    cp = old_row[col]
                    if cp and cp not in (thumb_path, work_img_path):
                        old_lazy_caches.append(str(cp))

            existing_new = conn.execute(
                "SELECT status, is_trashed, location_id, COALESCE(location_override, 0) AS location_override FROM photos WHERE photo_id = ?",
                (new_photo_id,),
            ).fetchone()
            already_indexed = bool(existing_new and existing_new["status"] == "indexed")

            old_trashed = int(old_row["is_trashed"] or 0) if old_row else 0
            old_loc_id = old_row["location_id"] if old_row else None
            old_loc_src = old_row["location_source"] if old_row else None
            old_loc_ov = int(old_row["location_override"] or 0) if old_row else 0

            if existing_new is None:
                conn.execute(
                    """
                    INSERT INTO photos (
                        photo_id, width, height, aspect_ratio, mime_type, taken_at,
                        gps_lat, gps_lon, has_camera_exif, exif_json,
                        location_id, location_source, location_override,
                        work_img_path, upper_img_path, mid_img_path, thumb_path,
                        is_long_image, is_trashed, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        new_photo_id,
                        width,
                        height,
                        aspect,
                        mime_type,
                        taken_at,
                        gps_lat,
                        gps_lon,
                        int(has_camera_exif),
                        json.dumps(exif_dict or {}, ensure_ascii=False),
                        old_loc_id,
                        old_loc_src,
                        old_loc_ov,
                        work_img_path,
                        upper_img_path,
                        mid_img_path,
                        thumb_path,
                        int(is_long_image),
                        old_trashed,
                        now,
                    ),
                )
            else:
                if width and height:
                    conn.execute(
                        """
                        UPDATE photos SET
                            width = COALESCE(?, width),
                            height = COALESCE(?, height),
                            aspect_ratio = COALESCE(?, aspect_ratio),
                            mime_type = COALESCE(?, mime_type),
                            taken_at = COALESCE(?, taken_at),
                            gps_lat = COALESCE(?, gps_lat),
                            gps_lon = COALESCE(?, gps_lon),
                            has_camera_exif = CASE WHEN ? = 1 THEN 1 ELSE has_camera_exif END,
                            work_img_path = COALESCE(?, work_img_path),
                            upper_img_path = COALESCE(?, upper_img_path),
                            mid_img_path = COALESCE(?, mid_img_path),
                            thumb_path = COALESCE(?, thumb_path),
                            is_long_image = ?,
                            location_id = CASE WHEN COALESCE(location_override, 0) = 0 AND ? = 1 THEN ? ELSE COALESCE(location_id, ?) END,
                            location_source = CASE WHEN COALESCE(location_override, 0) = 0 AND ? = 1 THEN ? ELSE COALESCE(location_source, ?) END,
                            location_override = CASE WHEN ? = 1 THEN 1 ELSE location_override END,
                            status = CASE WHEN status = 'error' THEN 'pending' ELSE status END,
                            error_msg = CASE WHEN status = 'error' THEN NULL ELSE error_msg END,
                            updated_at = ?
                        WHERE photo_id = ?
                        """,
                        (
                            width,
                            height,
                            aspect,
                            mime_type,
                            taken_at,
                            gps_lat,
                            gps_lon,
                            int(has_camera_exif),
                            work_img_path,
                            upper_img_path,
                            mid_img_path,
                            thumb_path,
                            int(is_long_image),
                            old_loc_ov,
                            old_loc_id,
                            old_loc_id,
                            old_loc_ov,
                            old_loc_src,
                            old_loc_src,
                            old_loc_ov,
                            now,
                            new_photo_id,
                        ),
                    )

            # Migrate any manual user tags set on the unscanned photo onto new_photo_id
            for tr in conn.execute(
                "SELECT tag, state, confidence, source, schema_version, is_user_override, evidence_json, updated_at FROM photo_tags WHERE photo_id = ?",
                (old_photo_id,),
            ).fetchall():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO photo_tags (
                        photo_id, tag, state, confidence, source, schema_version, is_user_override, evidence_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_photo_id,
                        tr["tag"],
                        tr["state"],
                        tr["confidence"],
                        tr["source"],
                        tr["schema_version"],
                        tr["is_user_override"],
                        tr["evidence_json"],
                        tr["updated_at"],
                    ),
                )

            conn.execute(
                """
                INSERT INTO photo_files (
                    file_path, photo_id, file_size, mtime, folder_hint, filename, live_video_path, is_missing, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    photo_id = excluded.photo_id,
                    file_size = excluded.file_size,
                    mtime = excluded.mtime,
                    folder_hint = excluded.folder_hint,
                    filename = excluded.filename,
                    live_video_path = COALESCE(excluded.live_video_path, photo_files.live_video_path),
                    is_missing = 0,
                    last_seen_at = excluded.last_seen_at
                """,
                (file_path, new_photo_id, file_size, mtime, folder_hint, filename, live_video_path, now),
            )

            # Clean up old temporary photo record if no other files still point to it
            rem = conn.execute(
                "SELECT COUNT(*) AS cnt FROM photo_files WHERE photo_id = ?", (old_photo_id,)
            ).fetchone()
            if not rem or int(rem["cnt"] or 0) == 0:
                conn.execute("DELETE FROM photo_tags WHERE photo_id = ?", (old_photo_id,))
                conn.execute("DELETE FROM photo_faces WHERE photo_id = ?", (old_photo_id,))
                conn.execute("DELETE FROM photo_signals WHERE photo_id = ?", (old_photo_id,))
                conn.execute("DELETE FROM review_queue WHERE photo_id = ?", (old_photo_id,))
                conn.execute("DELETE FROM photos WHERE photo_id = ?", (old_photo_id,))

        for cp in old_lazy_caches:
            if os.path.isfile(cp):
                try:
                    os.unlink(cp)
                except OSError:
                    pass

        return already_indexed

    def reconcile_missing_files(
        self, root_prefix: str, seen_paths: set[str], abort_drop_ratio: float = 0.50
    ) -> dict[str, Any]:
        """Soft-mark missing files under root_prefix with NAS disconnect fuse protection."""
        conn = self._get_conn()
        prefix = str(Path(root_prefix).resolve())
        rows = conn.execute(
            "SELECT file_path FROM photo_files WHERE file_path LIKE ? AND is_missing = 0",
            (f"{prefix}%",),
        ).fetchall()
        prev_active = {r["file_path"] for r in rows}
        if not prev_active:
            return {"status": "ok", "marked_missing": 0}

        missing = prev_active - seen_paths
        drop_ratio = len(missing) / len(prev_active)
        if len(prev_active) >= 10 and drop_ratio > abort_drop_ratio:
            return {
                "status": "aborted_nas_drop_fuse",
                "prev_active": len(prev_active),
                "seen": len(seen_paths),
                "drop_ratio": round(drop_ratio, 3),
                "marked_missing": 0,
            }

        if missing:
            with self.transaction() as tx:
                tx.executemany(
                    "UPDATE photo_files SET is_missing = 1 WHERE file_path = ?",
                    [(p,) for p in missing],
                )
        return {"status": "ok", "marked_missing": len(missing)}

    def mark_photo_status(self, photo_id: str, status: str, error_msg: str | None = None) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE photos SET status = ?, error_msg = ?, updated_at = ? WHERE photo_id = ?",
                (status, error_msg, utc_now_iso(), photo_id),
            )

    def mark_photos_status_bulk(self, photo_ids: list[str], status: str, error_msg: str | None = None) -> None:
        if not photo_ids:
            return
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.executemany(
                "UPDATE photos SET status = ?, error_msg = ?, updated_at = ? WHERE photo_id = ?",
                [(status, error_msg, now, pid) for pid in photo_ids],
            )

    # ------------------------------------------------------------------
    # Mounted Folders Management (Studio Sidebar)
    # ------------------------------------------------------------------
    def add_or_get_folder(self, folder_path: str, name: str | None = None) -> dict[str, Any]:
        resolved = str(Path(folder_path).resolve())
        disp_name = name or Path(resolved).name or resolved
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO folders (path, name, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET name = excluded.name
                """,
                (resolved, disp_name, now),
            )
            row = conn.execute("SELECT * FROM folders WHERE path = ?", (resolved,)).fetchone()
            assert row is not None
            return dict(row)

    def get_folder(self, folder_id: int) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM folders WHERE id = ?", (folder_id,)).fetchone()
        return dict(row) if row else None

    def list_folders_with_counts(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute("SELECT * FROM folders ORDER BY id ASC").fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            prefix = r["path"].rstrip("/")
            like_prefix = f"{prefix}/%"
            stat = conn.execute(
                """
                SELECT COUNT(DISTINCT p.photo_id) AS photo_count,
                       COUNT(DISTINCT CASE WHEN p.status = 'indexed' THEN p.photo_id END) AS indexed_count,
                       COUNT(DISTINCT CASE WHEN p.status != 'indexed' AND p.status != 'error' THEN p.photo_id END) AS unscanned_count
                FROM photos p
                JOIN photo_files pf ON pf.photo_id = p.photo_id
                WHERE pf.is_missing = 0
                  AND COALESCE(p.is_trashed, 0) = 0
                  AND (pf.file_path = ? OR pf.file_path LIKE ?)
                """,
                (prefix, like_prefix),
            ).fetchone()
            result.append(
                {
                    "id": int(r["id"]),
                    "path": r["path"],
                    "name": r["name"],
                    "photo_count": int(stat["photo_count"] or 0) if stat else 0,
                    "analyzed_count": int(stat["indexed_count"] or 0) if stat else 0,
                    "unscanned_count": int(stat["unscanned_count"] or 0) if stat else 0,
                }
            )
        return result

    def _cleanup_orphaned_library_records_tx(self, conn: sqlite3.Connection) -> int:
        """Delete any `photos` (and dependent tags/faces/signals/persons/locations) with zero active `photo_files`."""
        orphan_rows = conn.execute(
            """
            SELECT p.photo_id
            FROM photos p
            WHERE NOT EXISTS (
                SELECT 1 FROM photo_files pf
                WHERE pf.photo_id = p.photo_id AND pf.is_missing = 0
            )
            """
        ).fetchall()
        orphan_pids = [r["photo_id"] for r in orphan_rows]
        for i in range(0, len(orphan_pids), 500):
            sub = orphan_pids[i : i + 500]
            ph = ",".join("?" for _ in sub)
            conn.execute(f"DELETE FROM photo_faces WHERE photo_id IN ({ph})", sub)
            conn.execute(f"DELETE FROM photo_tags WHERE photo_id IN ({ph})", sub)
            conn.execute(f"DELETE FROM photo_signals WHERE photo_id IN ({ph})", sub)
            conn.execute(f"DELETE FROM review_queue WHERE photo_id IN ({ph})", sub)
            conn.execute(f"DELETE FROM photo_files WHERE photo_id IN ({ph})", sub)
            conn.execute(f"DELETE FROM photos WHERE photo_id IN ({ph})", sub)

        conn.execute(
            "DELETE FROM persons WHERE NOT EXISTS (SELECT 1 FROM photo_faces pf WHERE pf.person_id = persons.id)"
        )
        conn.execute(
            "DELETE FROM locations WHERE NOT EXISTS (SELECT 1 FROM photos p WHERE p.location_id = locations.id)"
        )
        return len(orphan_pids)

    def purge_unmounted_files(self) -> dict[str, int]:
        """
        Purge all `photo_files` and orphaned `photos` whose paths do not belong to any currently mounted `folders` row.
        Never touches files on disk — strictly cleans leftover DB index records from removed storage sources.
        """
        with self.transaction() as conn:
            prefixes = self._conn_mounted_prefixes(conn)
            all_files = conn.execute("SELECT file_id, file_path FROM photo_files").fetchall()
            unmounted_fids = [
                int(fr["file_id"])
                for fr in all_files
                if not self._is_path_under_prefixes(fr["file_path"], prefixes)
            ]
            for i in range(0, len(unmounted_fids), 500):
                sub = unmounted_fids[i : i + 500]
                ph = ",".join("?" for _ in sub)
                conn.execute(f"DELETE FROM photo_files WHERE file_id IN ({ph})", sub)

            purged_photos = self._cleanup_orphaned_library_records_tx(conn)
            return {
                "unlinked_files": len(unmounted_fids),
                "purged_photos": purged_photos,
            }

    def remove_folder(self, folder_id: int) -> dict[str, Any] | None:
        folder = self.get_folder(folder_id)
        if not folder:
            return None
        prefix = folder["path"].rstrip("/")
        like_prefix = f"{prefix}/%"
        with self.transaction() as conn:
            conn.execute("DELETE FROM folders WHERE id = ?", (folder_id,))
            remaining_prefixes = self._conn_mounted_prefixes(conn)
            cand_files = conn.execute(
                "SELECT file_id, file_path FROM photo_files WHERE file_path = ? OR file_path LIKE ?",
                (prefix, like_prefix),
            ).fetchall()
            to_delete_fids = [
                int(fr["file_id"])
                for fr in cand_files
                if not self._is_path_under_prefixes(fr["file_path"], remaining_prefixes)
            ]
            for i in range(0, len(to_delete_fids), 500):
                sub = to_delete_fids[i : i + 500]
                ph = ",".join("?" for _ in sub)
                conn.execute(f"DELETE FROM photo_files WHERE file_id IN ({ph})", sub)

            purged_photos = self._cleanup_orphaned_library_records_tx(conn)
            return {
                "folder_id": folder_id,
                "path": folder["path"],
                "unlinked_files": len(to_delete_fids),
                "purged_photos": purged_photos,
            }

    # ------------------------------------------------------------------
    # Trips Layer (Pass 1 Spatiotemporal Travel Clustering)
    # ------------------------------------------------------------------
    def replace_trips_and_assignments(
        self, trips: list[dict[str, Any]], photo_to_trip: dict[str, str]
    ) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM trips")
            conn.execute("UPDATE photos SET trip_id = NULL")
            for t in trips:
                conn.execute(
                    """
                    INSERT INTO trips (
                        trip_id, start_at, end_at, center_lat, center_lon, dist_from_home_km, photo_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        t["trip_id"],
                        t["start_at"],
                        t["end_at"],
                        t["center_lat"],
                        t["center_lon"],
                        t["dist_from_home_km"],
                        t["photo_count"],
                    ),
                )
            if photo_to_trip:
                conn.executemany(
                    "UPDATE photos SET trip_id = ? WHERE photo_id = ?",
                    [(tid, pid) for pid, tid in photo_to_trip.items()],
                )

    def list_all_photos_metadata(self, folder_prefix: str | None = None) -> list[dict[str, Any]]:
        conn = self._get_conn()
        if folder_prefix:
            raw_pfx = str(folder_prefix).strip()
            pfx = (os.path.abspath(raw_pfx) if "/gvfs" in raw_pfx else str(Path(raw_pfx).resolve())).rstrip("/")
            rows = conn.execute(
                """
                SELECT p.*,
                       GROUP_CONCAT(pf.folder_hint, ' | ') AS folder_hints,
                       GROUP_CONCAT(pf.filename, ' | ') AS filenames
                FROM photos p
                JOIN photo_files pf ON p.photo_id = pf.photo_id AND pf.is_missing = 0
                WHERE COALESCE(p.is_trashed, 0) = 0
                  AND EXISTS (
                    SELECT 1 FROM photo_files pf2
                    WHERE pf2.photo_id = p.photo_id
                      AND pf2.is_missing = 0
                      AND (pf2.file_path = ? OR pf2.file_path LIKE ?)
                )
                GROUP BY p.photo_id
                ORDER BY COALESCE(p.taken_at, '') ASC
                """,
                (pfx, f"{pfx}/%"),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT p.*,
                       GROUP_CONCAT(pf.folder_hint, ' | ') AS folder_hints,
                       GROUP_CONCAT(pf.filename, ' | ') AS filenames
                FROM photos p
                JOIN photo_files pf ON p.photo_id = pf.photo_id AND pf.is_missing = 0
                WHERE COALESCE(p.is_trashed, 0) = 0
                GROUP BY p.photo_id
                ORDER BY COALESCE(p.taken_at, '') ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Versioned Model Signals Layer
    # ------------------------------------------------------------------
    def save_signal(
        self, photo_id: str, signal_type: str, model_id: str, payload: dict[str, Any]
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO photo_signals (photo_id, signal_type, model_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(photo_id, signal_type, model_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (
                    photo_id,
                    signal_type,
                    model_id,
                    json.dumps(payload, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )

    def get_signals_for_photo(
        self, photo_id: str, model_filter: dict[str, str] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Fetch signals for a photo, optionally filtered by {signal_type: model_id}."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT signal_type, model_id, payload_json FROM photo_signals WHERE photo_id = ?",
            (photo_id,),
        ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for r in rows:
            st = r["signal_type"]
            mid = r["model_id"]
            if model_filter and st in model_filter and model_filter[st] != mid:
                continue
            result[st] = {
                "model_id": mid,
                "payload": json.loads(r["payload_json"]),
            }
        return result

    def has_signal(self, photo_id: str, signal_type: str, model_id: str) -> bool:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT 1 FROM photo_signals WHERE photo_id = ? AND signal_type = ? AND model_id = ?",
            (photo_id, signal_type, model_id),
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Business Tags & User Positive/Negative Lock Layer
    # ------------------------------------------------------------------
    def apply_fused_tags(
        self,
        photo_id: str,
        predicted_tags: list[dict[str, Any]],
        schema_version: str,
    ) -> list[dict[str, Any]]:
        """Apply fusion engine tags while strictly preserving user positive/negative overrides."""
        now = utc_now_iso()
        with self.transaction() as conn:
            overrides = conn.execute(
                "SELECT tag, state, confidence, source, evidence_json FROM photo_tags "
                "WHERE photo_id = ? AND is_user_override = 1",
                (photo_id,),
            ).fetchall()
            locked_map = {r["tag"]: dict(r) for r in overrides}

            conn.execute(
                "DELETE FROM photo_tags WHERE photo_id = ? AND is_user_override = 0",
                (photo_id,),
            )

            for item in predicted_tags:
                tag = item["tag"]
                if tag in locked_map:
                    continue
                conn.execute(
                    """
                    INSERT INTO photo_tags (
                        photo_id, tag, state, confidence, source, schema_version,
                        is_user_override, evidence_json, updated_at
                    ) VALUES (?, ?, 'active', ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        photo_id,
                        tag,
                        round(float(item["confidence"]), 4),
                        item.get("source", "fusion"),
                        schema_version,
                        json.dumps(item.get("evidence", {}), ensure_ascii=False),
                        now,
                    ),
                )

            final_rows = conn.execute(
                "SELECT tag, state, confidence, source, schema_version, is_user_override, evidence_json "
                "FROM photo_tags WHERE photo_id = ? AND state = 'active' ORDER BY confidence DESC",
                (photo_id,),
            ).fetchall()
            return [dict(r) for r in final_rows]

    def set_user_tag_override(
        self,
        photo_id: str,
        tag: str,
        state: str = "active",
        schema_version: str = "user",
        note: str = "manual_user_override",
    ) -> None:
        if state not in ("active", "rejected"):
            raise ValueError("state must be 'active' or 'rejected'")
        now = utc_now_iso()
        conf = 1.0 if state == "active" else 0.0
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO photo_tags (
                    photo_id, tag, state, confidence, source, schema_version,
                    is_user_override, evidence_json, updated_at
                ) VALUES (?, ?, ?, ?, 'user', ?, 1, ?, ?)
                ON CONFLICT(photo_id, tag) DO UPDATE SET
                    state = excluded.state,
                    confidence = excluded.confidence,
                    source = 'user',
                    is_user_override = 1,
                    evidence_json = excluded.evidence_json,
                    updated_at = excluded.updated_at
                """,
                (
                    photo_id,
                    tag,
                    state,
                    conf,
                    schema_version,
                    json.dumps({"reason": note}, ensure_ascii=False),
                    now,
                ),
            )

    def clear_user_tag_override(self, photo_id: str, tag: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "DELETE FROM photo_tags WHERE photo_id = ? AND tag = ? AND is_user_override = 1",
                (photo_id, tag),
            )

    def list_user_overrides(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT photo_id, tag, state FROM photo_tags WHERE is_user_override = 1"
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Person Identity Clustering Layer (Gate-2-Verified Real Humans)
    # ------------------------------------------------------------------
    def clear_photo_faces(self, photo_id: str) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM photo_faces WHERE photo_id = ?", (photo_id,))

    def assign_photo_faces_and_cluster(
        self,
        photo_id: str,
        faces: list[dict[str, Any]],
        match_threshold: float = 0.395,
    ) -> int:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute("DELETE FROM photo_faces WHERE photo_id = ?", (photo_id,))
            if not faces:
                return 0

            p_rows = conn.execute(
                "SELECT id, centroid_json, sample_count FROM persons ORDER BY id ASC"
            ).fetchall()
            centroids: list[list[Any]] = [
                [int(r["id"]), json.loads(r["centroid_json"]), int(r["sample_count"])]
                for r in p_rows
            ]

            used_person_ids: set[int] = set()
            for face in faces:
                raw_emb = face.get("embedding") or []
                if not raw_emb:
                    continue
                emb = _l2_norm_list([float(x) for x in raw_emb])
                score = float(face.get("score", 0.8))

                best_idx = -1
                best_pid = -1
                best_sim = -1.0
                for idx, (pid, cent, _cnt) in enumerate(centroids):
                    if pid in used_person_ids:
                        continue
                    sim = _cosine_sim(emb, cent)
                    if sim >= match_threshold and sim > best_sim:
                        best_idx = idx
                        best_pid = pid
                        best_sim = sim

                if best_pid > 0:
                    if score >= 0.76:
                        _, cent, cnt = centroids[best_idx]
                        w_old = float(min(cnt, 25))
                        updated = _l2_norm_list(
                            [(c * w_old + e) / (w_old + 1.0) for c, e in zip(cent, emb)]
                        )
                        centroids[best_idx][1] = updated
                        centroids[best_idx][2] = cnt + 1
                        conn.execute(
                            "UPDATE persons SET centroid_json = ?, sample_count = ? WHERE id = ?",
                            (json.dumps([round(v, 6) for v in updated]), cnt + 1, best_pid),
                        )
                    assigned_pid = best_pid
                else:
                    next_num_row = conn.execute(
                        "SELECT COALESCE(MAX(id), 0) + 1 AS nxt FROM persons"
                    ).fetchone()
                    next_num = int(next_num_row["nxt"]) if next_num_row else 1
                    cur = conn.execute(
                        "INSERT INTO persons (name, centroid_json, sample_count, created_at) VALUES (?, ?, 1, ?)",
                        (f"人物 {next_num}", json.dumps([round(v, 6) for v in emb]), now),
                    )
                    assigned_pid = int(cur.lastrowid)
                    centroids.append([assigned_pid, emb, 1])

                used_person_ids.add(assigned_pid)
                cur_face = conn.execute(
                    """
                    INSERT INTO photo_faces (photo_id, person_id, bbox_json, score, avatar_path, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        photo_id,
                        assigned_pid,
                        json.dumps(face.get("norm_bbox") or face.get("bbox_xyxy") or []),
                        score,
                        face["avatar_path"],
                        json.dumps([round(v, 5) for v in emb]),
                    ),
                )
                face_id = int(cur_face.lastrowid)
                conn.execute(
                    """
                    UPDATE persons SET cover_face_id = ?
                    WHERE id = ?
                      AND (cover_face_id IS NULL OR NOT EXISTS (SELECT 1 FROM photo_faces WHERE id = persons.cover_face_id))
                    """,
                    (face_id, assigned_pid),
                )
            return len(used_person_ids)

    def list_persons(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT pe.id,
                   pe.name,
                   COALESCE(pe.is_user_named, 0) AS is_user_named,
                   COALESCE(
                       (SELECT pf2.id FROM photo_faces pf2 WHERE pf2.id = pe.cover_face_id),
                       (SELECT pf3.id FROM photo_faces pf3 WHERE pf3.person_id = pe.id ORDER BY pf3.score DESC LIMIT 1)
                   ) AS avatar_face_id,
                   COALESCE(
                       (SELECT pf2.avatar_path FROM photo_faces pf2 WHERE pf2.id = pe.cover_face_id),
                       (SELECT pf3.avatar_path FROM photo_faces pf3 WHERE pf3.person_id = pe.id ORDER BY pf3.score DESC LIMIT 1)
                   ) AS avatar_path,
                   COUNT(DISTINCT pf.photo_id) AS photo_count
            FROM persons pe
            JOIN photo_faces pf ON pf.person_id = pe.id
            JOIN photos p ON p.photo_id = pf.photo_id
            WHERE COALESCE(p.is_trashed, 0) = 0
              AND EXISTS (SELECT 1 FROM photo_files f WHERE f.photo_id = p.photo_id AND f.is_missing = 0)
            GROUP BY pe.id
            HAVING photo_count > 0
            ORDER BY COALESCE(pe.is_user_named, 0) DESC, photo_count DESC, pe.id ASC
            """
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "name": r["name"],
                "is_user_named": bool(r["is_user_named"]),
                "avatar_face_id": int(r["avatar_face_id"]) if r["avatar_face_id"] else None,
                "avatar_path": str(r["avatar_path"]) if r["avatar_path"] else "",
                "photo_count": int(r["photo_count"]),
            }
            for r in rows
        ]

    def get_photo_faces(self, photo_id: str) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT pf.id, pf.person_id, pe.name AS person_name, pf.bbox_json, pf.score
            FROM photo_faces pf
            JOIN persons pe ON pe.id = pf.person_id
            WHERE pf.photo_id = ?
            ORDER BY pf.score DESC
            """,
            (photo_id,),
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "person_id": int(r["person_id"]),
                "person_name": r["person_name"],
                "bbox": json.loads(r["bbox_json"]) if r["bbox_json"] else [],
                "score": float(r["score"]),
            }
            for r in rows
        ]

    def get_face_avatar_path(self, face_id: int) -> str | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT avatar_path FROM photo_faces WHERE id = ?", (face_id,)
        ).fetchone()
        return str(row["avatar_path"]) if row and row["avatar_path"] else None

    def rename_person(self, person_id: int, new_name: str) -> None:
        clean = new_name.strip()
        is_named = 0 if re.fullmatch(r"人物\s*\d+", clean) else 1
        with self.transaction() as conn:
            conn.execute(
                "UPDATE persons SET name = ?, is_user_named = ? WHERE id = ?",
                (clean, is_named, person_id),
            )

    def merge_persons(self, target_id: int, source_ids: list[int]) -> int:
        clean_sources = [int(sid) for sid in source_ids if int(sid) != int(target_id)]
        if not clean_sources:
            return 0
        placeholders = ",".join("?" for _ in clean_sources)
        with self.transaction() as conn:
            target = conn.execute(
                "SELECT id, name, COALESCE(is_user_named, 0) AS is_user_named, centroid_json, sample_count FROM persons WHERE id = ?",
                (target_id,),
            ).fetchone()
            if not target:
                raise ValueError(f"Target person {target_id} not found")
            t_cent = json.loads(target["centroid_json"])
            t_cnt = max(1, int(target["sample_count"]))

            src_rows = conn.execute(
                f"SELECT id, name, COALESCE(is_user_named, 0) AS is_user_named, centroid_json, sample_count FROM persons WHERE id IN ({placeholders})",
                clean_sources,
            ).fetchall()
            if not src_rows:
                return 0

            final_name = target["name"]
            final_named = int(target["is_user_named"])
            if not final_named:
                for sr in src_rows:
                    if int(sr["is_user_named"]):
                        final_name = sr["name"]
                        final_named = 1
                        break

            acc = [c * t_cnt for c in t_cent]
            total_cnt = t_cnt
            for sr in src_rows:
                s_cent = json.loads(sr["centroid_json"])
                s_cnt = max(1, int(sr["sample_count"]))
                if len(s_cent) == len(acc):
                    acc = [a + s * s_cnt for a, s in zip(acc, s_cent)]
                    total_cnt += s_cnt

            merged_cent = _l2_norm_list(acc)
            conn.execute(
                "UPDATE persons SET name = ?, is_user_named = ?, centroid_json = ?, sample_count = ? WHERE id = ?",
                (final_name, final_named, json.dumps([round(v, 6) for v in merged_cent]), total_cnt, target_id),
            )
            conn.execute(
                f"UPDATE photo_faces SET person_id = ? WHERE person_id IN ({placeholders})",
                [target_id, *clean_sources],
            )
            conn.execute(
                f"DELETE FROM persons WHERE id IN ({placeholders})",
                clean_sources,
            )
            return len(src_rows)

    # ------------------------------------------------------------------
    # Location Albums & Spatiotemporal Place Clustering Layer
    # ------------------------------------------------------------------
    def list_trips(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute("SELECT * FROM trips ORDER BY start_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_all_active_tags_map(self) -> dict[str, set[str]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT photo_id, tag FROM photo_tags WHERE state = 'active'"
        ).fetchall()
        out: dict[str, set[str]] = {}
        for r in rows:
            out.setdefault(r["photo_id"], set()).add(r["tag"])
        return out

    def apply_computed_locations(
        self,
        locations: list[dict[str, Any]],
        photo_assignments: dict[str, tuple[str, str]],
    ) -> dict[str, int]:
        """
        Sync auto-clustered locations into SQLite while strictly preserving:
        - user-renamed location titles (is_user_named = 1)
        - user-overridden photo->location assignments (location_override = 1)
        """
        now = utc_now_iso()
        with self.transaction() as conn:
            key_to_id: dict[str, int] = {}
            for loc in locations:
                lkey = loc["loc_key"]
                existing = conn.execute(
                    "SELECT id, is_user_named FROM locations WHERE loc_key = ?", (lkey,)
                ).fetchone()
                if existing is None:
                    # Also check if a location with the exact same display name already exists so same-city photos unite!
                    by_name = conn.execute(
                        "SELECT id, loc_key FROM locations WHERE name = ? ORDER BY id ASC LIMIT 1",
                        (loc["name"],),
                    ).fetchone()
                    if by_name is not None:
                        key_to_id[lkey] = int(by_name["id"])
                        continue
                    cur = conn.execute(
                        """
                        INSERT INTO locations (
                            loc_key, name, region, center_lat, center_lon,
                            is_home, is_user_named, cover_photo_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                        """,
                        (
                            lkey,
                            loc["name"],
                            loc.get("region") or "",
                            loc.get("center_lat"),
                            loc.get("center_lon"),
                            int(loc.get("is_home") or 0),
                            loc.get("cover_photo_id"),
                            now,
                        ),
                    )
                    key_to_id[lkey] = int(cur.lastrowid)
                else:
                    lid = int(existing["id"])
                    if existing["is_user_named"]:
                        conn.execute(
                            """
                            UPDATE locations SET
                                center_lat = COALESCE(?, center_lat),
                                center_lon = COALESCE(?, center_lon),
                                is_home = ?,
                                cover_photo_id = COALESCE(cover_photo_id, ?)
                            WHERE id = ?
                            """,
                            (
                                loc.get("center_lat"),
                                loc.get("center_lon"),
                                int(loc.get("is_home") or 0),
                                loc.get("cover_photo_id"),
                                lid,
                            ),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE locations SET
                                name = ?,
                                region = COALESCE(?, region),
                                center_lat = COALESCE(?, center_lat),
                                center_lon = COALESCE(?, center_lon),
                                is_home = ?,
                                cover_photo_id = COALESCE(cover_photo_id, ?)
                            WHERE id = ?
                            """,
                            (
                                loc["name"],
                                loc.get("region") or "",
                                loc.get("center_lat"),
                                loc.get("center_lon"),
                                int(loc.get("is_home") or 0),
                                loc.get("cover_photo_id"),
                                lid,
                            ),
                        )
                    key_to_id[lkey] = lid

            # Reset non-overridden photo location links before applying updated auto clusters
            conn.execute(
                "UPDATE photos SET location_id = NULL, location_source = NULL WHERE COALESCE(location_override, 0) = 0"
            )
            assigned_count = 0
            for pid, (lkey, src) in photo_assignments.items():
                lid = key_to_id.get(lkey)
                if not lid:
                    continue
                cur = conn.execute(
                    """
                    UPDATE photos
                    SET location_id = ?, location_source = ?
                    WHERE photo_id = ? AND COALESCE(location_override, 0) = 0
                    """,
                    (lid, src, pid),
                )
                assigned_count += int(cur.rowcount)

            return {"locations_total": len(key_to_id), "photos_assigned": assigned_count}

    def list_locations(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT loc.id,
                   loc.name,
                   loc.region,
                   loc.center_lat,
                   loc.center_lon,
                   loc.is_home,
                   loc.is_user_named,
                   COALESCE(
                       (SELECT p2.photo_id FROM photos p2
                        WHERE p2.photo_id = loc.cover_photo_id
                          AND p2.location_id = loc.id
                          AND COALESCE(p2.is_trashed, 0) = 0
                          AND EXISTS (SELECT 1 FROM photo_files f2 WHERE f2.photo_id = p2.photo_id AND f2.is_missing = 0)),
                       (SELECT p3.photo_id FROM photos p3
                        WHERE p3.location_id = loc.id
                          AND COALESCE(p3.is_trashed, 0) = 0
                          AND EXISTS (SELECT 1 FROM photo_files f3 WHERE f3.photo_id = p3.photo_id AND f3.is_missing = 0)
                        ORDER BY COALESCE(p3.taken_at, p3.updated_at) DESC LIMIT 1)
                   ) AS active_cover_pid,
                   COUNT(DISTINCT p.photo_id) AS photo_count
            FROM locations loc
            JOIN photos p ON p.location_id = loc.id
            WHERE COALESCE(p.is_trashed, 0) = 0
              AND EXISTS (SELECT 1 FROM photo_files f WHERE f.photo_id = p.photo_id AND f.is_missing = 0)
            GROUP BY loc.id
            HAVING photo_count > 0
            ORDER BY photo_count DESC, loc.is_home DESC, loc.id ASC
            """
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "name": r["name"],
                "region": r["region"] or "",
                "center_lat": r["center_lat"],
                "center_lon": r["center_lon"],
                "is_home": bool(r["is_home"]),
                "is_user_named": bool(r["is_user_named"]),
                "photo_count": int(r["photo_count"]),
                "cover_photo_id": r["active_cover_pid"],
                "cover_thumbnail_url": (
                    f"/api/v1/photos/{r['active_cover_pid']}/thumbnail"
                    if r["active_cover_pid"]
                    else None
                ),
            }
            for r in rows
        ]

    def rename_location(self, location_id: int, new_name: str) -> None:
        clean = new_name.strip()
        if not clean:
            raise ValueError("Location name cannot be empty")
        with self.transaction() as conn:
            conn.execute(
                "UPDATE locations SET name = ?, is_user_named = 1 WHERE id = ?",
                (clean, location_id),
            )

    def merge_locations(self, target_id: int, source_ids: list[int]) -> int:
        clean_sources = [int(sid) for sid in source_ids if int(sid) != int(target_id)]
        if not clean_sources:
            return 0
        placeholders = ",".join("?" for _ in clean_sources)
        with self.transaction() as conn:
            target = conn.execute(
                "SELECT id FROM locations WHERE id = ?", (target_id,)
            ).fetchone()
            if not target:
                raise ValueError(f"Target location {target_id} not found")
            conn.execute(
                f"""
                UPDATE photos
                SET location_id = ?, location_override = 1, location_source = 'user'
                WHERE location_id IN ({placeholders})
                """,
                [target_id, *clean_sources],
            )
            cur = conn.execute(
                f"DELETE FROM locations WHERE id IN ({placeholders})",
                clean_sources,
            )
            return int(cur.rowcount)

    def set_photos_location_manual(
        self,
        photo_ids: list[str],
        location_name: str | None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> dict[str, Any]:
        """
        Manually assign/lock photos to an existing or newly created location name and/or map (lat, lon),
        or pass empty string / None (without lat/lon) to unlock back to automatic GPS/Trip inference.
        """
        if not photo_ids:
            return {"updated": 0, "location_id": None, "location_name": None}
        from src.core.location_cluster import match_folder_or_filename_place, resolve_gps_to_place

        clean = (location_name or "").strip()
        resolved_region = "自定义地点"
        resolved_lat = float(lat) if lat is not None else None
        resolved_lon = float(lon) if lon is not None else None

        if resolved_lat is not None and resolved_lon is not None:
            geo = resolve_gps_to_place(resolved_lat, resolved_lon)
            if not clean:
                clean = str(geo["name"])
            resolved_region = str(geo.get("region") or "地图选点")
        elif clean:
            matched = match_folder_or_filename_place(clean)
            if matched:
                resolved_lat = float(matched["center_lat"])
                resolved_lon = float(matched["center_lon"])
                resolved_region = str(matched.get("region") or "地点相册")

        placeholders = ",".join("?" for _ in photo_ids)
        now = utc_now_iso()

        with self.transaction() as conn:
            if not clean:
                cur = conn.execute(
                    f"""
                    UPDATE photos
                    SET location_id = NULL, location_source = NULL, location_override = 0, updated_at = ?
                    WHERE photo_id IN ({placeholders})
                    """,
                    [now, *photo_ids],
                )
                return {"updated": int(cur.rowcount), "location_id": None, "location_name": None}

            row = conn.execute(
                "SELECT id, name, center_lat, center_lon FROM locations WHERE name = ? ORDER BY id ASC LIMIT 1",
                (clean,),
            ).fetchone()
            if row is not None:
                lid = int(row["id"])
                if resolved_lat is not None and resolved_lon is not None and (
                    row["center_lat"] is None or lat is not None
                ):
                    conn.execute(
                        "UPDATE locations SET center_lat = ?, center_lon = ?, region = COALESCE(NULLIF(region, '自定义地点'), ?) WHERE id = ?",
                        (round(resolved_lat, 5), round(resolved_lon, 5), resolved_region, lid),
                    )
            else:
                lkey = f"user:{clean}"
                cur_ins = conn.execute(
                    """
                    INSERT INTO locations (
                        loc_key, name, region, center_lat, center_lon, is_home, is_user_named, cover_photo_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, 0, 1, ?, ?)
                    ON CONFLICT(loc_key) DO UPDATE SET
                        name = excluded.name,
                        center_lat = COALESCE(excluded.center_lat, locations.center_lat),
                        center_lon = COALESCE(excluded.center_lon, locations.center_lon),
                        is_user_named = 1
                    """,
                    (
                        lkey,
                        clean,
                        resolved_region,
                        round(resolved_lat, 5) if resolved_lat is not None else None,
                        round(resolved_lon, 5) if resolved_lon is not None else None,
                        photo_ids[0],
                        now,
                    ),
                )
                if cur_ins.lastrowid:
                    lid = int(cur_ins.lastrowid)
                else:
                    r2 = conn.execute("SELECT id FROM locations WHERE loc_key = ?", (lkey,)).fetchone()
                    lid = int(r2["id"])

            cur = conn.execute(
                f"""
                UPDATE photos
                SET location_id = ?, location_source = 'user', location_override = 1, updated_at = ?
                WHERE photo_id IN ({placeholders})
                """,
                [lid, now, *photo_ids],
            )
            return {
                "updated": int(cur.rowcount),
                "location_id": lid,
                "location_name": clean,
                "center_lat": resolved_lat,
                "center_lon": resolved_lon,
            }

    def get_map_photo_points(
        self,
        thumbs_dir: Path | None = None,
        work_cache_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Return all coordinates-enabled photo markers for the Immich-style interactive Map view."""
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT p.photo_id, p.taken_at, p.gps_lat, p.gps_lon, p.location_id, p.location_source,
                   p.location_override, p.thumb_path, p.work_img_path, p.width, p.height,
                   loc.name AS loc_name, loc.region AS loc_region, loc.is_home AS loc_is_home,
                   loc.center_lat AS loc_lat, loc.center_lon AS loc_lon
            FROM photos p
            LEFT JOIN locations loc ON loc.id = p.location_id
            WHERE COALESCE(p.is_trashed, 0) = 0
              AND EXISTS (SELECT 1 FROM photo_files pf WHERE pf.photo_id = p.photo_id AND pf.is_missing = 0)
            ORDER BY COALESCE(p.taken_at, p.updated_at) DESC
            """
        ).fetchall()

        file_rows = conn.execute(
            "SELECT photo_id, filename, live_video_path FROM photo_files WHERE is_missing = 0"
        ).fetchall()
        first_file: dict[str, tuple[str, bool]] = {}
        for fr in file_rows:
            pid = fr["photo_id"]
            if pid not in first_file:
                lv = fr["live_video_path"]
                first_file[pid] = (fr["filename"], bool(lv and os.path.isfile(lv)))

        tag_rows = conn.execute(
            "SELECT photo_id, tag FROM photo_tags WHERE state = 'active' ORDER BY confidence DESC"
        ).fetchall()
        tags_map: dict[str, list[str]] = {}
        for tr in tag_rows:
            tags_map.setdefault(tr["photo_id"], []).append(tr["tag"])

        thumbs_prefix = (str(thumbs_dir.resolve()) + "/") if thumbs_dir else ""
        work_prefix = (str(work_cache_dir.resolve()) + "/") if work_cache_dir else ""

        points: list[dict[str, Any]] = []
        unlocated_count = 0
        loc_jitter_counter: dict[int, int] = {}

        for r in rows:
            pid = r["photo_id"]
            p_lat = r["gps_lat"]
            p_lon = r["gps_lon"]
            l_lat = r["loc_lat"]
            l_lon = r["loc_lon"]

            exact_gps = p_lat is not None and p_lon is not None
            if exact_gps:
                lat_val = float(p_lat)
                lon_val = float(p_lon)
            elif l_lat is not None and l_lon is not None:
                lid_key = int(r["location_id"] or 0)
                idx = loc_jitter_counter.get(lid_key, 0)
                loc_jitter_counter[lid_key] = idx + 1
                if idx == 0:
                    lat_val = float(l_lat)
                    lon_val = float(l_lon)
                else:
                    # Golden-angle micro-spiral (~150m-600m) so multiple non-GPS photos in a city separate cleanly at high zoom
                    angle = idx * 2.3999632
                    radius = 0.0014 * math.sqrt(idx)
                    lat_val = float(l_lat) + radius * math.cos(angle)
                    lon_val = float(l_lon) + radius * math.sin(angle)
            else:
                unlocated_count += 1
                continue

            fname, is_live = first_file.get(pid, (f"{pid[:10]}.jpg", False))
            tp = r["thumb_path"] or ""
            wp = r["work_img_path"] or ""
            thumb_url = (
                f"/media/thumbs/{tp[len(thumbs_prefix):]}"
                if thumbs_prefix and tp.startswith(thumbs_prefix)
                else f"/api/v1/photos/{pid}/thumbnail"
            )
            prev_url = (
                f"/media/work/{wp[len(work_prefix):]}"
                if work_prefix and wp.startswith(work_prefix)
                else f"/api/v1/photos/{pid}/preview"
            )

            points.append(
                {
                    "id": pid,
                    "lat": round(lat_val, 6),
                    "lon": round(lon_val, 6),
                    "exact_gps": exact_gps,
                    "location_id": int(r["location_id"]) if r["location_id"] is not None else None,
                    "location_name": r["loc_name"] or "已定位地点",
                    "location_region": r["loc_region"] or "",
                    "is_home": bool(r["loc_is_home"]),
                    "file_name": fname,
                    "taken_at": r["taken_at"] or "",
                    "is_live": is_live,
                    "tag_names": tags_map.get(pid, []),
                    "thumbnail_url": thumb_url,
                    "preview_url": prev_url,
                }
            )

        return {
            "points": points,
            "located_on_map": len(points),
            "unlocated_count": unlocated_count,
            "locations": self.list_locations(),
        }

    # ------------------------------------------------------------------
    # Safe Trash / Restore / Remove Layer (NAS Read-Only Safe & 100% Closed-Loop!)
    # ------------------------------------------------------------------
    @staticmethod
    def split_file_into_trashed_duplicate_tx(
        conn: sqlite3.Connection,
        source_photo_id: str,
        file_id: int,
    ) -> str | None:
        """
        Split a redundant exact-duplicate `photo_files` row off its shared parent `photos` row into
        its own dedicated `is_trashed = 1` photo record (`{base_pid}__dup__{file_id}`) so it is visible,
        restorable, and individually deletable inside the Recycle Bin without affecting the kept primary file!
        """
        src = conn.execute("SELECT * FROM photos WHERE photo_id = ?", (source_photo_id,)).fetchone()
        frow = conn.execute("SELECT file_id, photo_id FROM photo_files WHERE file_id = ?", (file_id,)).fetchone()
        if not src or not frow:
            return None

        base_pid = source_photo_id.split("__dup__", 1)[0]
        dup_pid = f"{base_pid}__dup__{file_id}"
        now = utc_now_iso()

        conn.execute(
            """
            INSERT OR REPLACE INTO photos (
                photo_id, width, height, aspect_ratio, mime_type, taken_at,
                gps_lat, gps_lon, has_camera_exif, exif_json, trip_id,
                location_id, location_source, location_override,
                work_img_path, upper_img_path, mid_img_path, thumb_path,
                is_long_image, is_trashed, status, error_msg, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
            (
                dup_pid,
                src["width"],
                src["height"],
                src["aspect_ratio"],
                src["mime_type"],
                src["taken_at"],
                src["gps_lat"],
                src["gps_lon"],
                src["has_camera_exif"],
                src["exif_json"],
                src["trip_id"],
                src["location_id"],
                src["location_source"],
                src["location_override"],
                src["work_img_path"],
                src["upper_img_path"],
                src["mid_img_path"],
                src["thumb_path"],
                src["is_long_image"],
                src["status"],
                src["error_msg"],
                now,
            ),
        )

        # Copy active tags so category display in Recycle Bin stays rich and informative
        for tr in conn.execute(
            "SELECT tag, state, confidence, source, schema_version, is_user_override, evidence_json FROM photo_tags WHERE photo_id = ? AND state = 'active'",
            (source_photo_id,),
        ).fetchall():
            conn.execute(
                """
                INSERT OR IGNORE INTO photo_tags (
                    photo_id, tag, state, confidence, source, schema_version, is_user_override, evidence_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dup_pid,
                    tr["tag"],
                    tr["state"],
                    tr["confidence"],
                    tr["source"],
                    tr["schema_version"],
                    tr["is_user_override"],
                    tr["evidence_json"],
                    now,
                ),
            )

        conn.execute(
            "UPDATE photo_files SET photo_id = ?, is_missing = 0, is_ignored = 0 WHERE file_id = ?",
            (dup_pid, file_id),
        )
        return dup_pid

    def set_photos_trashed(self, photo_ids: list[str], trashed: bool) -> int:
        if not photo_ids:
            return 0
        now = utc_now_iso()
        with self.transaction() as conn:
            if trashed:
                placeholders = ",".join("?" for _ in photo_ids)
                cur = conn.execute(
                    f"UPDATE photos SET is_trashed = 1, updated_at = ? WHERE photo_id IN ({placeholders})",
                    [now, *photo_ids],
                )
                changed = int(cur.rowcount)
                # If a trashed photo had multiple active exact-duplicate files, split extra files so each file shows 1-to-1 in Recycle Bin
                for pid in photo_ids:
                    frows = conn.execute(
                        "SELECT file_id FROM photo_files WHERE photo_id = ? AND is_missing = 0 AND COALESCE(is_ignored, 0) = 0 ORDER BY file_id ASC",
                        (pid,),
                    ).fetchall()
                    if len(frows) > 1:
                        for extra_fr in frows[1:]:
                            if self.split_file_into_trashed_duplicate_tx(conn, pid, int(extra_fr["file_id"])):
                                changed += 1
                return changed

            # Restore (`trashed = False`): reunite split `__dup__` exact duplicates back to their active primary photo if present!
            restored = 0
            normal_pids: list[str] = []
            for pid in photo_ids:
                if "__dup__" in pid:
                    orig_pid = pid.split("__dup__", 1)[0]
                    orig_row = conn.execute(
                        "SELECT photo_id, COALESCE(is_trashed, 0) AS is_trashed FROM photos WHERE photo_id = ?",
                        (orig_pid,),
                    ).fetchone()
                    if orig_row and int(orig_row["is_trashed"]) == 0:
                        conn.execute(
                            "UPDATE photo_files SET photo_id = ?, is_missing = 0, is_ignored = 0 WHERE photo_id = ?",
                            (orig_pid, pid),
                        )
                        conn.execute("DELETE FROM photo_tags WHERE photo_id = ?", (pid,))
                        conn.execute("DELETE FROM photo_faces WHERE photo_id = ?", (pid,))
                        conn.execute("DELETE FROM photo_signals WHERE photo_id = ?", (pid,))
                        conn.execute("DELETE FROM review_queue WHERE photo_id = ?", (pid,))
                        conn.execute("DELETE FROM photos WHERE photo_id = ?", (pid,))
                        restored += 1
                    else:
                        normal_pids.append(pid)
                else:
                    normal_pids.append(pid)

            if normal_pids:
                placeholders = ",".join("?" for _ in normal_pids)
                cur = conn.execute(
                    f"UPDATE photos SET is_trashed = 0, updated_at = ? WHERE photo_id IN ({placeholders})",
                    [now, *normal_pids],
                )
                restored += int(cur.rowcount)
            return restored

    def restore_ignored_duplicate_files(self) -> dict[str, int]:
        """
        Closed-loop recovery for Mode 2 ('仅移除图库索引'):
        Re-activates `is_ignored = 1` files whose disk files still exist, and removes stale entries whose disk files no longer exist.
        """
        now = utc_now_iso()
        restored_files = 0
        purged_missing = 0
        with self.transaction() as conn:
            prefixes = self._conn_mounted_prefixes(conn)
            ig_rows = conn.execute(
                "SELECT file_id, photo_id, file_path FROM photo_files WHERE COALESCE(is_ignored, 0) = 1"
            ).fetchall()
            for fr in ig_rows:
                fid = int(fr["file_id"])
                fpath = str(fr["file_path"] or "")
                pid = str(fr["photo_id"] or "")
                if fpath and os.path.isfile(fpath) and (not prefixes or self._is_path_under_prefixes(fpath, prefixes)):
                    conn.execute(
                        "UPDATE photo_files SET is_missing = 0, is_ignored = 0, last_seen_at = ? WHERE file_id = ?",
                        (now, fid),
                    )
                    # If the parent photo had no active files and was marked is_trashed=1 by Mode 2 unlink, restore it to active
                    conn.execute(
                        "UPDATE photos SET is_trashed = 0, updated_at = ? WHERE photo_id = ? AND COALESCE(is_trashed, 0) = 1",
                        (now, pid),
                    )
                    restored_files += 1
                else:
                    conn.execute("DELETE FROM photo_files WHERE file_id = ?", (fid,))
                    purged_missing += 1
            self._cleanup_orphaned_library_records_tx(conn)
        return {"restored_files": restored_files, "purged_missing": purged_missing}

    def remove_photos_from_library(self, photo_ids: list[str], delete_disk: bool = False) -> dict[str, int]:
        if not photo_ids:
            return {
                "removed_from_db": 0,
                "deleted_disk_files": 0,
                "freed_bytes": 0,
                "failed_disk_files": 0,
                "skipped_not_in_trash": 0,
            }

        conn = self._get_conn()
        placeholders = ",".join("?" for _ in photo_ids)

        if not delete_disk:
            with self.transaction() as tx:
                tx.execute(f"DELETE FROM photo_faces WHERE photo_id IN ({placeholders})", photo_ids)
                tx.execute(
                    f"UPDATE photo_files SET is_missing = 1, is_ignored = 1 WHERE photo_id IN ({placeholders})",
                    photo_ids,
                )
                tx.execute(
                    f"UPDATE photos SET is_trashed = 1, updated_at = ? WHERE photo_id IN ({placeholders})",
                    [utc_now_iso(), *photo_ids],
                )
            return {
                "removed_from_db": len(photo_ids),
                "deleted_disk_files": 0,
                "freed_bytes": 0,
                "failed_disk_files": 0,
                "skipped_not_in_trash": 0,
            }

        # Strict Two-Stage Recycle Bin Safety Guard:
        # Physical disk deletion via Recycle Bin is ONLY permitted for photos ALREADY in `is_trashed = 1`.
        # Any photo not in the Recycle Bin (or not explicitly passed in photo_ids) is never touched!
        p_rows = conn.execute(
            f"""
            SELECT photo_id, is_trashed, work_img_path, upper_img_path, mid_img_path, thumb_path
            FROM photos WHERE photo_id IN ({placeholders})
            """,
            photo_ids,
        ).fetchall()

        trashed_rows = [r for r in p_rows if int(r["is_trashed"] or 0) == 1]
        skipped_not_in_trash = len(p_rows) - len(trashed_rows)
        if not trashed_rows:
            return {
                "removed_from_db": 0,
                "deleted_disk_files": 0,
                "freed_bytes": 0,
                "failed_disk_files": 0,
                "skipped_not_in_trash": skipped_not_in_trash,
            }

        trashed_pids = [r["photo_id"] for r in trashed_rows]
        t_placeholders = ",".join("?" for _ in trashed_pids)
        f_rows = conn.execute(
            f"""
            SELECT file_id, photo_id, file_path, live_video_path
            FROM photo_files
            WHERE photo_id IN ({t_placeholders}) AND COALESCE(is_ignored, 0) = 0
            """,
            trashed_pids,
        ).fetchall()

        target_fids = [int(fr["file_id"]) for fr in f_rows]
        target_fid_ph = ",".join("?" for _ in target_fids) if target_fids else ""

        disk_deleted = 0
        freed_bytes = 0
        failed_disk = 0
        failed_pids: set[str] = set()
        deleted_file_ids: list[int] = []

        for fr in f_rows:
            f_path = fr["file_path"]
            lv_path = fr["live_video_path"]
            primary_ok = True

            if f_path and os.path.exists(f_path):
                try:
                    sz = os.path.getsize(f_path) if os.path.isfile(f_path) else 0
                    os.unlink(f_path)
                    disk_deleted += 1
                    freed_bytes += int(sz)
                except OSError:
                    primary_ok = False
                    failed_disk += 1
                    failed_pids.add(fr["photo_id"])

            if primary_ok and lv_path and os.path.isfile(lv_path):
                # Protect shared Live Photo companion video if another kept file (e.g. sibling HEIC/JPG) still uses it!
                shared_lv = False
                if target_fids:
                    sh_row = conn.execute(
                        f"SELECT 1 FROM photo_files WHERE live_video_path = ? AND is_missing = 0 AND file_id NOT IN ({target_fid_ph}) LIMIT 1",
                        [lv_path, *target_fids],
                    ).fetchone()
                    shared_lv = sh_row is not None
                if not shared_lv:
                    try:
                        lv_sz = os.path.getsize(lv_path)
                        os.unlink(lv_path)
                        disk_deleted += 1
                        freed_bytes += int(lv_sz)
                    except OSError:
                        pass

            if primary_ok:
                deleted_file_ids.append(int(fr["file_id"]))

        fully_purged_rows = [r for r in trashed_rows if r["photo_id"] not in failed_pids]
        fully_purged_pids = [r["photo_id"] for r in fully_purged_rows]

        # 1. Remove DB rows FIRST so we can check whether any surviving kept photo still shares local NVMe cache files!
        with self.transaction() as tx:
            if deleted_file_ids:
                fid_ph = ",".join("?" for _ in deleted_file_ids)
                tx.execute(f"DELETE FROM photo_files WHERE file_id IN ({fid_ph})", deleted_file_ids)

            if fully_purged_pids:
                fp_ph = ",".join("?" for _ in fully_purged_pids)
                tx.execute(f"DELETE FROM photo_faces WHERE photo_id IN ({fp_ph})", fully_purged_pids)
                tx.execute(f"DELETE FROM photo_tags WHERE photo_id IN ({fp_ph})", fully_purged_pids)
                tx.execute(f"DELETE FROM photo_signals WHERE photo_id IN ({fp_ph})", fully_purged_pids)
                tx.execute(f"DELETE FROM review_queue WHERE photo_id IN ({fp_ph})", fully_purged_pids)
                tx.execute(
                    f"""
                    DELETE FROM photos
                    WHERE photo_id IN ({fp_ph})
                      AND NOT EXISTS (SELECT 1 FROM photo_files pf WHERE pf.photo_id = photos.photo_id)
                    """,
                    fully_purged_pids,
                )
                tx.execute(
                    "DELETE FROM persons WHERE NOT EXISTS (SELECT 1 FROM photo_faces pf WHERE pf.person_id = persons.id)"
                )

        # 2. Clean local NVMe thumbnail / working image caches ONLY when no surviving photo (e.g. primary keeper of an exact duplicate!) shares them!
        checked_caches: set[str] = set()
        for r in fully_purged_rows:
            for c_col in ("thumb_path", "work_img_path", "upper_img_path", "mid_img_path"):
                c_path = str(r[c_col] or "")
                if not c_path or c_path in checked_caches or not os.path.isfile(c_path):
                    continue
                checked_caches.add(c_path)
                still_used = conn.execute(
                    """
                    SELECT 1 FROM photos
                    WHERE thumb_path = ? OR work_img_path = ? OR upper_img_path = ? OR mid_img_path = ?
                    LIMIT 1
                    """,
                    (c_path, c_path, c_path, c_path),
                ).fetchone()
                if still_used is None:
                    try:
                        os.unlink(c_path)
                    except OSError:
                        pass

        return {
            "removed_from_db": len(fully_purged_pids),
            "deleted_disk_files": disk_deleted,
            "freed_bytes": freed_bytes,
            "failed_disk_files": failed_disk,
            "skipped_not_in_trash": skipped_not_in_trash,
        }

    # ------------------------------------------------------------------
    # Standard Decoupled API Queries (v1 Contract Preserved)
    # ------------------------------------------------------------------
    def query_photos(
        self,
        tags: list[str] | None = None,
        match: str = "all",
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        conn = self._get_conn()
        offset = max(0, (page - 1) * page_size)
        params: list[Any] = []

        base_where = """
            COALESCE(p.is_trashed, 0) = 0
            AND EXISTS (
                SELECT 1 FROM photo_files pf
                WHERE pf.photo_id = p.photo_id AND pf.is_missing = 0
            )
        """

        if tags:
            placeholders = ",".join("?" for _ in tags)
            if match == "all":
                tag_clause = f"""
                    AND p.photo_id IN (
                        SELECT photo_id FROM photo_tags
                        WHERE state = 'active' AND tag IN ({placeholders})
                        GROUP BY photo_id
                        HAVING COUNT(DISTINCT tag) = ?
                    )
                """
                params.extend(tags)
                params.append(len(set(tags)))
            else:
                tag_clause = f"""
                    AND p.photo_id IN (
                        SELECT DISTINCT photo_id FROM photo_tags
                        WHERE state = 'active' AND tag IN ({placeholders})
                    )
                """
                params.extend(tags)
        else:
            tag_clause = ""

        total_row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM photos p WHERE {base_where} {tag_clause}",
            params,
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        rows = conn.execute(
            f"""
            SELECT p.photo_id, p.width, p.height, p.taken_at, p.gps_lat, p.gps_lon,
                   p.trip_id, p.thumb_path, p.status, p.updated_at
            FROM photos p
            WHERE {base_where} {tag_clause}
            ORDER BY COALESCE(p.taken_at, p.updated_at) DESC
            LIMIT ? OFFSET ?
            """,
            [*params, page_size, offset],
        ).fetchall()

        items = []
        for r in rows:
            pid = r["photo_id"]
            t_rows = conn.execute(
                "SELECT tag, confidence, source, is_user_override FROM photo_tags "
                "WHERE photo_id = ? AND state = 'active' ORDER BY confidence DESC",
                (pid,),
            ).fetchall()
            f_rows = conn.execute(
                "SELECT file_path FROM photo_files WHERE photo_id = ? AND is_missing = 0",
                (pid,),
            ).fetchall()
            items.append(
                {
                    **dict(r),
                    "file_paths": [fr["file_path"] for fr in f_rows],
                    "tags": [dict(tr) for tr in t_rows],
                }
            )

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": items,
        }

    def get_tag_statistics(self) -> dict[str, int]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT pt.tag, COUNT(DISTINCT pt.photo_id) AS cnt
            FROM photo_tags pt
            JOIN photos p ON p.photo_id = pt.photo_id
            WHERE pt.state = 'active'
              AND COALESCE(p.is_trashed, 0) = 0
              AND EXISTS (SELECT 1 FROM photo_files pf WHERE pf.photo_id = pt.photo_id AND pf.is_missing = 0)
            GROUP BY pt.tag
            ORDER BY cnt DESC
            """
        ).fetchall()
        return {r["tag"]: int(r["cnt"]) for r in rows}

    # ------------------------------------------------------------------
    # Studio Rich Statistics, Facets, and Virtual-Grid Query Engine
    # ------------------------------------------------------------------
    def get_studio_stats(self) -> dict[str, Any]:
        conn = self._get_conn()
        active_rows = conn.execute(
            """
            SELECT p.photo_id,
                   p.status,
                   COALESCE(p.is_trashed, 0) AS is_trashed,
                   MIN(pf.filename) AS primary_filename,
                   MAX(pf.file_size) AS primary_size,
                   MAX(CASE WHEN pf.live_video_path IS NOT NULL AND pf.live_video_path != '' THEN 1 ELSE 0 END) AS is_live
            FROM photos p
            JOIN photo_files pf ON pf.photo_id = p.photo_id AND pf.is_missing = 0
            GROUP BY p.photo_id
            """
        ).fetchall()

        total_photos = 0
        total_bytes = 0
        live_count = 0
        heic_count = 0
        raw_count = 0
        trashed_count = 0
        indexed_count = 0
        pending_count = 0
        unscanned_count = 0

        for r in active_rows:
            if r["is_trashed"]:
                trashed_count += 1
                continue
            total_photos += 1
            total_bytes += int(r["primary_size"] or 0)
            if r["status"] == "indexed":
                indexed_count += 1
            elif r["status"] == "pending":
                pending_count += 1
                unscanned_count += 1
            elif r["status"] == "unscanned":
                unscanned_count += 1

            fname = str(r["primary_filename"] or "")
            ext = Path(fname).suffix.lower()
            if r["is_live"]:
                live_count += 1
            if ext in HEIC_EXTS:
                heic_count += 1
            elif ext in RAW_EXTS:
                raw_count += 1

        untagged_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM photos p
            WHERE COALESCE(p.is_trashed, 0) = 0
              AND p.status = 'indexed'
              AND EXISTS (SELECT 1 FROM photo_files pf WHERE pf.photo_id = p.photo_id AND pf.is_missing = 0)
              AND NOT EXISTS (SELECT 1 FROM photo_tags pt WHERE pt.photo_id = p.photo_id AND pt.state = 'active')
            """
        ).fetchone()
        untagged_count = int(untagged_row["cnt"] or 0) if untagged_row else 0

        trip_row = conn.execute("SELECT COUNT(*) AS cnt FROM trips").fetchone()
        trip_count = int(trip_row["cnt"] or 0) if trip_row else 0

        located_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM photos p
            WHERE COALESCE(p.is_trashed, 0) = 0
              AND p.location_id IS NOT NULL
              AND EXISTS (SELECT 1 FROM photo_files pf WHERE pf.photo_id = p.photo_id AND pf.is_missing = 0)
            """
        ).fetchone()
        located_count = int(located_row["cnt"] or 0) if located_row else 0
        unlocated_count = max(0, total_photos - located_count)

        exact_dup_row = conn.execute(
            """
            SELECT COUNT(*) AS grp_cnt
            FROM (
                SELECT pf.photo_id
                FROM photo_files pf
                JOIN photos p ON p.photo_id = pf.photo_id
                WHERE pf.is_missing = 0
                  AND COALESCE(pf.is_ignored, 0) = 0
                  AND COALESCE(p.is_trashed, 0) = 0
                GROUP BY pf.photo_id
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()
        exact_duplicate_groups = int(exact_dup_row["grp_cnt"] or 0) if exact_dup_row else 0

        return {
            "total_photos": total_photos,
            "total_bytes": total_bytes,
            "live_count": live_count,
            "heic_count": heic_count,
            "raw_count": raw_count,
            "trashed_count": trashed_count,
            "untagged_count": untagged_count,
            "indexed_count": indexed_count,
            "pending_count": pending_count,
            "unscanned_count": unscanned_count,
            "trip_count": trip_count,
            "located_count": located_count,
            "unlocated_count": unlocated_count,
            "exact_duplicate_groups": exact_duplicate_groups,
            "categories": self.get_tag_statistics(),
        }

    def get_studio_facets(self) -> dict[str, Any]:
        conn = self._get_conn()
        exif_rows = conn.execute(
            """
            SELECT p.exif_json
            FROM photos p
            WHERE COALESCE(p.is_trashed, 0) = 0
              AND p.exif_json IS NOT NULL
              AND EXISTS (SELECT 1 FROM photo_files pf WHERE pf.photo_id = p.photo_id AND pf.is_missing = 0)
            """
        ).fetchall()
        cam_counts: dict[str, int] = {}
        for r in exif_rows:
            try:
                ex = json.loads(r["exif_json"])
                model = str(ex.get("model") or ex.get("make") or "").strip()
                if model:
                    cam_counts[model] = cam_counts.get(model, 0) + 1
            except Exception:
                continue
        cameras = [
            {"model": m, "count": c}
            for m, c in sorted(cam_counts.items(), key=lambda x: (-x[1], x[0]))[:12]
        ]

        trips_rows = conn.execute(
            "SELECT trip_id, start_at, end_at, dist_from_home_km, photo_count FROM trips ORDER BY start_at DESC"
        ).fetchall()
        trips = [dict(tr) for tr in trips_rows]

        tag_stats = self.get_tag_statistics()
        top_tags = [{"tag": k, "count": v} for k, v in tag_stats.items()]

        return {
            "cameras": cameras,
            "trips": trips,
            "top_tags": top_tags,
        }

    def query_studio_photos(
        self,
        *,
        tags: list[str] | None = None,
        match: str = "all",
        untagged_only: bool = False,
        trashed: bool = False,
        format_group: str | None = None,
        orientation: str | None = None,
        ai_status: str | None = None,
        min_faces: int = 0,
        date_from: str | None = None,
        date_to: str | None = None,
        folder_id: int | None = None,
        person_ids: list[int] | None = None,
        location_id: int | None = None,
        unlocated_only: bool = False,
        trip_id: str | None = None,
        keyword_q: str | None = None,
        semantic_rank_map: dict[str, float] | None = None,
        thumbs_dir: Path | None = None,
        work_cache_dir: Path | None = None,
        sort_by: str = "taken_desc",
        limit: int = 20000,
    ) -> dict[str, Any]:
        conn = self._get_conn()
        clauses: list[str] = [
            "COALESCE(p.is_trashed, 0) = ?",
            "EXISTS (SELECT 1 FROM photo_files pf0 WHERE pf0.photo_id = p.photo_id AND pf0.is_missing = 0)",
        ]
        params: list[Any] = [1 if trashed else 0]

        if folder_id:
            folder = self.get_folder(folder_id)
            if folder:
                prefix = folder["path"].rstrip("/")
                clauses.append(
                    """
                    EXISTS (
                        SELECT 1 FROM photo_files pff
                        WHERE pff.photo_id = p.photo_id
                          AND pff.is_missing = 0
                          AND (pff.file_path = ? OR pff.file_path LIKE ?)
                    )
                    """
                )
                params.extend([prefix, f"{prefix}/%"])

        if untagged_only:
            clauses.append(
                "p.status = 'indexed' AND NOT EXISTS (SELECT 1 FROM photo_tags ptu WHERE ptu.photo_id = p.photo_id AND ptu.state = 'active')"
            )
        elif tags:
            placeholders = ",".join("?" for _ in tags)
            if match == "all":
                clauses.append(
                    f"""
                    p.photo_id IN (
                        SELECT photo_id FROM photo_tags
                        WHERE state = 'active' AND tag IN ({placeholders})
                        GROUP BY photo_id
                        HAVING COUNT(DISTINCT tag) = ?
                    )
                    """
                )
                params.extend(tags)
                params.append(len(set(tags)))
            else:
                clauses.append(
                    f"""
                    p.photo_id IN (
                        SELECT DISTINCT photo_id FROM photo_tags
                        WHERE state = 'active' AND tag IN ({placeholders})
                    )
                    """
                )
                params.extend(tags)

        if person_ids:
            clean_pids = sorted(set(int(x) for x in person_ids))
            placeholders = ",".join("?" for _ in clean_pids)
            clauses.append(
                f"""
                p.photo_id IN (
                    SELECT photo_id FROM photo_faces
                    WHERE person_id IN ({placeholders})
                    GROUP BY photo_id
                    HAVING COUNT(DISTINCT person_id) = ?
                )
                """
            )
            params.extend(clean_pids)
            params.append(len(clean_pids))

        if trip_id:
            clauses.append("p.trip_id = ?")
            params.append(trip_id)

        if unlocated_only:
            clauses.append("p.location_id IS NULL")
        elif location_id is not None and location_id > 0:
            clauses.append("p.location_id = ?")
            params.append(int(location_id))

        if orientation == "landscape":
            clauses.append("p.width > p.height")
        elif orientation == "portrait":
            clauses.append("p.height > p.width")
        elif orientation == "square":
            clauses.append("p.width = p.height AND p.width > 0")

        if ai_status == "done":
            clauses.append("p.status = 'indexed'")
        elif ai_status == "pending":
            clauses.append("p.status != 'indexed'")

        if date_from:
            clauses.append("SUBSTR(COALESCE(p.taken_at, ''), 1, 10) >= ?")
            params.append(date_from[:10])
        if date_to:
            clauses.append("SUBSTR(COALESCE(p.taken_at, ''), 1, 10) <= ?")
            params.append(date_to[:10])

        if semantic_rank_map is not None:
            if not semantic_rank_map:
                return {"total": 0, "total_bytes": 0, "items": []}
            sem_ids = list(semantic_rank_map.keys())
            placeholders = ",".join("?" for _ in sem_ids)
            clauses.append(f"p.photo_id IN ({placeholders})")
            params.extend(sem_ids)

        where_sql = " AND ".join(clauses)
        rows = conn.execute(
            f"""
            SELECT p.photo_id, p.width, p.height, p.mime_type, p.taken_at,
                   p.gps_lat, p.gps_lon, p.has_camera_exif, p.exif_json,
                   p.trip_id, p.location_id, p.location_source, COALESCE(p.location_override, 0) AS location_override,
                   loc.name AS location_name, loc.region AS location_region, COALESCE(loc.is_home, 0) AS location_is_home,
                   p.thumb_path, p.work_img_path,
                   p.status, p.updated_at,
                   (SELECT COUNT(*) FROM photo_faces pfc WHERE pfc.photo_id = p.photo_id) AS clustered_face_count
            FROM photos p
            LEFT JOIN locations loc ON loc.id = p.location_id
            WHERE {where_sql}
            LIMIT ?
            """,
            [*params, limit],
        ).fetchall()

        if not rows:
            return {"total": 0, "total_bytes": 0, "items": []}

        pids = [r["photo_id"] for r in rows]

        # Batch fetch files, active tags, and person names to avoid N+1 SQL round-trips on 10k+ photos
        files_by_pid: dict[str, list[dict[str, Any]]] = {pid: [] for pid in pids}
        tags_by_pid: dict[str, list[dict[str, Any]]] = {pid: [] for pid in pids}
        persons_by_pid: dict[str, list[dict[str, Any]]] = {pid: [] for pid in pids}

        chunk_sz = 500
        for i in range(0, len(pids), chunk_sz):
            sub_ids = pids[i : i + chunk_sz]
            ph = ",".join("?" for _ in sub_ids)
            for fr in conn.execute(
                f"""
                SELECT photo_id, file_path, filename, folder_hint, file_size, live_video_path
                FROM photo_files
                WHERE is_missing = 0 AND photo_id IN ({ph})
                ORDER BY file_id ASC
                """,
                sub_ids,
            ).fetchall():
                files_by_pid[fr["photo_id"]].append(dict(fr))

            for tr in conn.execute(
                f"""
                SELECT photo_id, tag, confidence, source, is_user_override
                FROM photo_tags
                WHERE state = 'active' AND photo_id IN ({ph})
                ORDER BY confidence DESC
                """,
                sub_ids,
            ).fetchall():
                tags_by_pid[tr["photo_id"]].append(dict(tr))

            for pr in conn.execute(
                f"""
                SELECT pf.photo_id, pe.id AS person_id, pe.name, pf.id AS face_id
                FROM photo_faces pf
                JOIN persons pe ON pe.id = pf.person_id
                WHERE pf.photo_id IN ({ph})
                """,
                sub_ids,
            ).fetchall():
                persons_by_pid[pr["photo_id"]].append(
                    {"id": int(pr["person_id"]), "name": pr["name"], "avatar_face_id": int(pr["face_id"])}
                )

        thumbs_prefix = (str(thumbs_dir.resolve()).rstrip("/") + "/") if thumbs_dir else ""
        work_prefix = (str(work_cache_dir.resolve()).rstrip("/") + "/") if work_cache_dir else ""

        kw_tokens = [t.lower() for t in (keyword_q or "").split() if t.strip()]
        items: list[dict[str, Any]] = []
        total_bytes = 0

        for r in rows:
            pid = r["photo_id"]
            p_files = files_by_pid.get(pid) or []
            if not p_files:
                continue
            primary_f = p_files[0]
            fname = str(primary_f.get("filename") or Path(primary_f["file_path"]).name)
            fsize = int(primary_f.get("file_size") or 0)
            live_vid = next((f["live_video_path"] for f in p_files if f.get("live_video_path")), None)
            is_live = bool(live_vid)
            fg, fext = classify_format_group(fname, is_live=is_live)

            if format_group:
                if format_group == "live" and not is_live:
                    continue
                if format_group == "heic" and Path(fname).suffix.lower() not in HEIC_EXTS:
                    continue
                if format_group == "raw" and Path(fname).suffix.lower() not in RAW_EXTS:
                    continue
                if format_group == "standard" and (
                    is_live or Path(fname).suffix.lower() in (HEIC_EXTS | RAW_EXTS)
                ):
                    continue

            p_tags = tags_by_pid.get(pid) or []
            p_persons = persons_by_pid.get(pid) or []
            face_count = int(r["clustered_face_count"] or 0)
            if face_count == 0 and any(t["tag"] == "合照" for t in p_tags):
                face_count = 2
            elif face_count == 0 and any(t["tag"] == "人物" for t in p_tags):
                face_count = 1

            if min_faces > 0 and face_count < min_faces:
                continue

            if kw_tokens:
                exif_str = str(r["exif_json"] or "")
                haystack = " ".join(
                    [
                        fname,
                        primary_f["file_path"],
                        str(primary_f.get("folder_hint") or ""),
                        str(r["taken_at"] or ""),
                        str(r["trip_id"] or ""),
                        str(r["location_name"] or ""),
                        str(r["location_region"] or ""),
                        exif_str,
                        " ".join(t["tag"] for t in p_tags),
                        " ".join(pe["name"] for pe in p_persons),
                    ]
                ).lower()
                if not all(tok in haystack for tok in kw_tokens):
                    continue

            taken_at = r["taken_at"] or ""
            taken_date = taken_at[:10] if len(taken_at) >= 10 else "未知日期"
            tag_names = [t["tag"] for t in p_tags]
            if tag_names:
                primary_cat = tag_names[0]
            elif r["status"] == "indexed":
                primary_cat = "未命中分类"
            elif r["status"] == "unscanned":
                primary_cat = "待扫描"
            else:
                primary_cat = "待识别"

            raw_thumb = str(r["thumb_path"] or "")
            if thumbs_prefix and raw_thumb.startswith(thumbs_prefix) and os.path.isfile(raw_thumb):
                thumb_url = f"/media/thumbs/{raw_thumb[len(thumbs_prefix):]}"
            else:
                thumb_url = f"/api/v1/photos/{pid}/thumbnail"

            raw_work = str(r["work_img_path"] or "")
            if work_prefix and raw_work.startswith(work_prefix) and os.path.isfile(raw_work):
                preview_url = f"/media/work/{raw_work[len(work_prefix):]}"
            else:
                preview_url = f"/api/v1/photos/{pid}/preview"

            total_bytes += fsize
            items.append(
                {
                    "id": pid,
                    "photo_id": pid,
                    "width": r["width"] or 0,
                    "height": r["height"] or 0,
                    "taken_at": taken_at,
                    "taken_date": taken_date,
                    "gps_lat": r["gps_lat"],
                    "gps_lon": r["gps_lon"],
                    "trip_id": r["trip_id"],
                    "location_id": int(r["location_id"]) if r["location_id"] else None,
                    "location_name": r["location_name"] or "",
                    "location_region": r["location_region"] or "",
                    "location_source": r["location_source"] or "",
                    "location_override": bool(r["location_override"]),
                    "location_is_home": bool(r["location_is_home"]),
                    "file_name": fname,
                    "file_ext": fext,
                    "file_path": primary_f["file_path"],
                    "file_paths": [f["file_path"] for f in p_files],
                    "file_size": fsize,
                    "format_group": fg,
                    "is_live": is_live,
                    "has_live_video": is_live,
                    "status": r["status"],
                    "ai_status": "done" if r["status"] == "indexed" else "pending",
                    "category": primary_cat,
                    "tags": p_tags,
                    "tag_names": tag_names,
                    "persons": p_persons,
                    "face_count": face_count,
                    "similarity": round(float(semantic_rank_map[pid]), 4) if (semantic_rank_map and pid in semantic_rank_map) else None,
                    "updated_at": r["updated_at"] or "",
                    "thumbnail_url": thumb_url,
                    "preview_url": preview_url,
                    "live_url": f"/api/v1/photos/{pid}/live" if is_live else None,
                }
            )

        if semantic_rank_map is not None:
            items.sort(key=lambda x: -(x["similarity"] or -1.0))
        elif sort_by == "taken_asc":
            items.sort(key=lambda x: (x["taken_at"] or "9999", x["file_name"]))
        elif sort_by == "added_desc":
            items.sort(key=lambda x: (x["updated_at"], x["taken_at"]), reverse=True)
        elif sort_by == "size_desc":
            items.sort(key=lambda x: x["file_size"], reverse=True)
        elif sort_by == "name_asc":
            items.sort(key=lambda x: x["file_name"].lower())
        else:
            items.sort(key=lambda x: (x["taken_at"] or "", x["updated_at"]), reverse=True)

        return {
            "total": len(items),
            "total_bytes": total_bytes,
            "items": items,
        }

    def export_user_golden_set(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT photo_id, tag, state, updated_at FROM photo_tags WHERE is_user_override = 1"
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Review Queue & Jobs Layer
    # ------------------------------------------------------------------
    def enqueue_review(self, photo_id: str, reason: str, crop_bbox: list[float]) -> None:
        now = utc_now_iso()
        bbox_str = json.dumps([round(x, 1) for x in crop_bbox])
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT id FROM review_queue WHERE photo_id = ? AND crop_bbox_json = ? AND status = 'queued'",
                (photo_id, bbox_str),
            ).fetchone()
            if not existing:
                conn.execute(
                    """
                    INSERT INTO review_queue (photo_id, reason, crop_bbox_json, status, created_at, updated_at)
                    VALUES (?, ?, ?, 'queued', ?, ?)
                    """,
                    (photo_id, reason, bbox_str, now, now),
                )

    def fetch_queued_reviews(self, limit: int = 50) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM review_queue WHERE status = 'queued' ORDER BY id ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def complete_review(self, review_id: int, status: str, result: dict[str, Any]) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE review_queue SET status = ?, result_json = ?, updated_at = ? WHERE id = ?",
                (status, json.dumps(result, ensure_ascii=False), utc_now_iso(), review_id),
            )

    def create_job(
        self, job_id: str, job_type: str, target_path: str | None = None, model_id: str | None = None
    ) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, job_type, target_path, model_id, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'running', ?, ?)
                """,
                (job_id, job_type, target_path, model_id, now, now),
            )

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        total_items: int | None = None,
        processed_items: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE jobs SET
                    status = COALESCE(?, status),
                    total_items = COALESCE(?, total_items),
                    processed_items = COALESCE(?, processed_items),
                    detail_json = COALESCE(?, detail_json),
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    total_items,
                    processed_items,
                    json.dumps(detail, ensure_ascii=False) if detail is not None else None,
                    now,
                    job_id,
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["detail"] = json.loads(d["detail_json"]) if d["detail_json"] else None
        return d

    def get_latest_job(self) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM jobs ORDER BY CASE WHEN status = 'running' THEN 0 ELSE 1 END, created_at DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["detail"] = json.loads(d["detail_json"]) if d["detail_json"] else None
        return d

    def list_running_jobs(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute("SELECT * FROM jobs WHERE status = 'running' ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]
