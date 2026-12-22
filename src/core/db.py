"""SQLite WAL data access layer with content-hash deduplication, model versioning, and user overrides."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
    is_missing      INTEGER DEFAULT 0,
    last_seen_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_photo_files_photo_id ON photo_files(photo_id);
CREATE INDEX IF NOT EXISTS idx_photo_files_missing ON photo_files(is_missing);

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


class PhotoDatabase:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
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
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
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

    # ------------------------------------------------------------------
    # Photo & File Path Deduplication Layer
    # ------------------------------------------------------------------
    def get_file_record(self, file_path: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM photo_files WHERE file_path = ?", (file_path,)
        ).fetchone()
        return dict(row) if row else None

    def get_photo(self, photo_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM photos WHERE photo_id = ?", (photo_id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        files = conn.execute(
            "SELECT file_path, folder_hint, filename, is_missing FROM photo_files WHERE photo_id = ?",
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
    ) -> bool:
        """Upsert content-addressed photo and file mapping. Returns True if photo already indexed."""
        now = utc_now_iso()
        aspect = round(max(width, height) / max(1, min(width, height)), 4) if (width and height) else None
        with self.transaction() as conn:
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
                        is_long_image, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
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
                    file_path, photo_id, file_size, mtime, folder_hint, filename, is_missing, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    photo_id = excluded.photo_id,
                    file_size = excluded.file_size,
                    mtime = excluded.mtime,
                    folder_hint = excluded.folder_hint,
                    filename = excluded.filename,
                    is_missing = 0,
                    last_seen_at = excluded.last_seen_at
                """,
                (file_path, photo_id, file_size, mtime, folder_hint, filename, now),
            )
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

    def list_all_photos_metadata(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT p.*,
                   GROUP_CONCAT(pf.folder_hint, ' | ') AS folder_hints,
                   GROUP_CONCAT(pf.filename, ' | ') AS filenames
            FROM photos p
            LEFT JOIN photo_files pf ON p.photo_id = pf.photo_id AND pf.is_missing = 0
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

            # Remove all non-user-overridden tags first so removed predictions don't linger
            conn.execute(
                "DELETE FROM photo_tags WHERE photo_id = ? AND is_user_override = 0",
                (photo_id,),
            )

            for item in predicted_tags:
                tag = item["tag"]
                if tag in locked_map:
                    # User explicitly locked this tag (active OR rejected) -> never overwrite!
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
            EXISTS (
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
            WHERE pt.state = 'active'
              AND EXISTS (SELECT 1 FROM photo_files pf WHERE pf.photo_id = pt.photo_id AND pf.is_missing = 0)
            GROUP BY pt.tag
            ORDER BY cnt DESC
            """
        ).fetchall()
        return {r["tag"]: int(r["cnt"]) for r in rows}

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
