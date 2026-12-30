"""Central SQLite WAL authentication, account application, session management, and password recovery database."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Iterator
import uuid

from src.auth.security import (
    generate_admin_reset_code,
    generate_email_otp,
    generate_invite_code,
    generate_recovery_key,
    generate_session_token,
    hash_secret,
    hash_token_sha256,
    normalize_otp_code,
    normalize_recovery_key,
    normalize_username,
    validate_password,
    verify_secret,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat(timespec="seconds")


AUTH_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id            TEXT PRIMARY KEY,
    username           TEXT NOT NULL UNIQUE,
    display_name       TEXT NOT NULL,
    email              TEXT DEFAULT '',
    password_hash      TEXT NOT NULL,
    recovery_key_hash  TEXT NOT NULL,
    role               TEXT NOT NULL DEFAULT 'user',
    status             TEXT NOT NULL DEFAULT 'pending',
    allowed_roots_json TEXT NOT NULL DEFAULT '[]',
    can_delete_disk    INTEGER NOT NULL DEFAULT 0,
    must_change_pw     INTEGER NOT NULL DEFAULT 0,
    apply_note         TEXT DEFAULT '',
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    last_login_at      TEXT
);

CREATE INDEX IF NOT EXISTS idx_users_status ON users(status);
CREATE INDEX IF NOT EXISTS idx_users_role ON users(role);

CREATE TABLE IF NOT EXISTS user_sessions (
    session_id   TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    token_sha256 TEXT NOT NULL UNIQUE,
    user_agent   TEXT DEFAULT '',
    ip_addr      TEXT DEFAULT '',
    created_at   TEXT NOT NULL,
    expires_at   TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_user_sessions_user_id ON user_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_user_sessions_token ON user_sessions(token_sha256);

CREATE TABLE IF NOT EXISTS password_reset_requests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    channel       TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'pending',
    request_note  TEXT DEFAULT '',
    otp_hash      TEXT DEFAULT '',
    attempt_count INTEGER NOT NULL DEFAULT 0,
    expires_at    TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    handled_by    TEXT
);

CREATE INDEX IF NOT EXISTS idx_pw_reset_user_status ON password_reset_requests(user_id, status);

CREATE TABLE IF NOT EXISTS invite_codes (
    code               TEXT PRIMARY KEY,
    note               TEXT DEFAULT '',
    default_roots_json TEXT NOT NULL DEFAULT '[]',
    can_delete_disk    INTEGER NOT NULL DEFAULT 0,
    max_uses           INTEGER NOT NULL DEFAULT 1,
    used_count         INTEGER NOT NULL DEFAULT 0,
    expires_at         TEXT,
    created_by         TEXT,
    created_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_settings (
    key        TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


DEFAULT_AUTH_SETTINGS: dict[str, Any] = {
    "registration_mode": "approval",  # "approval" | "invite_code" | "open"
    "session_ttl_days": 14,
    "allow_user_upload": True,
    "smtp": {
        "enabled": False,
        "host": "",
        "port": 465,
        "use_ssl": True,
        "username": "",
        "password": "",
        "from_email": "",
    },
}


class AuthError(Exception):
    """Domain error with explicit HTTP status code for clean API responses."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class AuthDatabase:
    def __init__(
        self,
        db_path: str | Path,
        *,
        initial_registration_mode: str = "approval",
        initial_session_ttl_days: int = 14,
        allow_user_upload: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._conns_lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._cache_lock = threading.Lock()
        # token_sha256 -> (expires_monotonic, user_public_dict, session_dict)
        self._session_cache: dict[str, tuple[float, dict[str, Any], dict[str, Any]]] = {}
        self._init_defaults = {
            **DEFAULT_AUTH_SETTINGS,
            "registration_mode": initial_registration_mode
            if initial_registration_mode in ("approval", "invite_code", "open")
            else "approval",
            "session_ttl_days": max(1, int(initial_session_ttl_days)),
            "allow_user_upload": bool(allow_user_upload),
        }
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

    def close(self) -> None:
        """Close all thread-local auth SQLite connections and truncate WAL so -wal/-shm are cleanly removed."""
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

    def _invalidate_cache(self, user_id: str | None = None) -> None:
        with self._cache_lock:
            if user_id is None:
                self._session_cache.clear()
            else:
                to_drop = [
                    k for k, (_, u, _) in self._session_cache.items() if u.get("user_id") == user_id
                ]
                for k in to_drop:
                    self._session_cache.pop(k, None)

    def _init_schema(self) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.executescript(AUTH_SCHEMA_SQL)
            for k, val in self._init_defaults.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO auth_settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (k, json.dumps(val, ensure_ascii=False), now),
                )

    @staticmethod
    def _row_to_public_user(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        try:
            roots = json.loads(d.get("allowed_roots_json") or "[]")
            if not isinstance(roots, list):
                roots = []
        except Exception:
            roots = []
        return {
            "user_id": d["user_id"],
            "username": d["username"],
            "display_name": d["display_name"],
            "email": d.get("email") or "",
            "role": d["role"],
            "status": d["status"],
            "allowed_roots": [str(x) for x in roots],
            "can_delete_disk": bool(d.get("can_delete_disk", 0)),
            "must_change_pw": bool(d.get("must_change_pw", 0)),
            "apply_note": d.get("apply_note") or "",
            "created_at": d["created_at"],
            "updated_at": d.get("updated_at") or d["created_at"],
            "last_login_at": d.get("last_login_at"),
        }

    # ------------------------------------------------------------------
    # System Settings & Bootstrap State
    # ------------------------------------------------------------------
    def count_users(self) -> int:
        conn = self._get_conn()
        row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
        return int(row["cnt"] or 0) if row else 0

    def is_setup_required(self) -> bool:
        return self.count_users() == 0

    def get_settings(self, mask_secrets: bool = True) -> dict[str, Any]:
        conn = self._get_conn()
        rows = conn.execute("SELECT key, value_json FROM auth_settings").fetchall()
        out = json.loads(json.dumps(self._init_defaults))
        for r in rows:
            try:
                out[r["key"]] = json.loads(r["value_json"])
            except Exception:
                continue
        if mask_secrets and isinstance(out.get("smtp"), dict):
            smtp = dict(out["smtp"])
            has_pw = bool(smtp.get("password"))
            smtp["has_password"] = has_pw
            smtp["password"] = "********" if has_pw else ""
            out["smtp"] = smtp
        return out

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        current_raw = self.get_settings(mask_secrets=False)

        with self.transaction() as conn:
            if "registration_mode" in updates:
                mode = str(updates["registration_mode"])
                if mode not in ("approval", "invite_code", "open"):
                    raise AuthError("不支持的注册准入模式")
                conn.execute(
                    "INSERT OR REPLACE INTO auth_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("registration_mode", json.dumps(mode), now),
                )

            if "session_ttl_days" in updates:
                ttl = max(1, min(365, int(updates["session_ttl_days"])))
                conn.execute(
                    "INSERT OR REPLACE INTO auth_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("session_ttl_days", json.dumps(ttl), now),
                )

            if "allow_user_upload" in updates:
                allow_up = bool(updates["allow_user_upload"])
                conn.execute(
                    "INSERT OR REPLACE INTO auth_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("allow_user_upload", json.dumps(allow_up), now),
                )

            if "smtp" in updates and isinstance(updates["smtp"], dict):
                old_smtp = dict(current_raw.get("smtp") or {})
                new_in = updates["smtp"]
                merged_smtp = {
                    "enabled": bool(new_in.get("enabled", old_smtp.get("enabled", False))),
                    "host": str(new_in.get("host", old_smtp.get("host", ""))).strip(),
                    "port": int(new_in.get("port", old_smtp.get("port", 465)) or 465),
                    "use_ssl": bool(new_in.get("use_ssl", old_smtp.get("use_ssl", True))),
                    "username": str(new_in.get("username", old_smtp.get("username", ""))).strip(),
                    "from_email": str(new_in.get("from_email", old_smtp.get("from_email", ""))).strip(),
                    "password": old_smtp.get("password", ""),
                }
                if "password" in new_in and new_in["password"] not in (None, "********"):
                    merged_smtp["password"] = str(new_in["password"])
                conn.execute(
                    "INSERT OR REPLACE INTO auth_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("smtp", json.dumps(merged_smtp, ensure_ascii=False), now),
                )

        return self.get_settings(mask_secrets=True)

    # ------------------------------------------------------------------
    # First-Run Admin Setup & Account Application / Registration
    # ------------------------------------------------------------------
    def setup_initial_admin(
        self,
        *,
        username: str,
        password: str,
        display_name: str = "",
        email: str = "",
    ) -> tuple[dict[str, Any], str]:
        try:
            uname = normalize_username(username)
            validate_password(password)
        except ValueError as exc:
            raise AuthError(str(exc), 400) from exc

        disp = (display_name or "").strip() or uname
        clean_email = (email or "").strip()
        raw_rk = generate_recovery_key()
        pw_hash = hash_secret(password)
        rk_hash = hash_secret(normalize_recovery_key(raw_rk))
        uid = f"u_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()

        with self.transaction() as conn:
            cnt = int(conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()["cnt"] or 0)
            if cnt > 0:
                raise AuthError("系统已完成初始化，请直接登录或申请账号", 409)

            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, display_name, email, password_hash, recovery_key_hash,
                    role, status, allowed_roots_json, can_delete_disk, must_change_pw,
                    apply_note, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'admin', 'active', '["*"]', 1, 0, 'initial_system_admin', ?, ?)
                """,
                (uid, uname, disp, clean_email, pw_hash, rk_hash, now, now),
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            assert row is not None
            return self._row_to_public_user(row), raw_rk

    def register_account(
        self,
        *,
        username: str,
        password: str,
        display_name: str = "",
        email: str = "",
        apply_note: str = "",
        invite_code: str = "",
    ) -> dict[str, Any]:
        if self.is_setup_required():
            # If no admin exists yet, guide caller or auto-reject register in favor of setup
            raise AuthError("系统尚未初始化管理员账号，请先完成首次管理员初始化", 400)

        try:
            uname = normalize_username(username)
            validate_password(password)
        except ValueError as exc:
            raise AuthError(str(exc), 400) from exc

        disp = (display_name or "").strip() or uname
        clean_email = (email or "").strip()
        clean_note = (apply_note or "").strip()[:300]
        clean_inv = (invite_code or "").strip().upper()
        settings = self.get_settings(mask_secrets=False)
        reg_mode = settings.get("registration_mode", "approval")

        raw_rk = generate_recovery_key()
        pw_hash = hash_secret(password)
        rk_hash = hash_secret(normalize_recovery_key(raw_rk))
        uid = f"u_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()

        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT status FROM users WHERE username = ?", (uname,)
            ).fetchone()
            if existing is not None:
                if existing["status"] == "pending":
                    raise AuthError("该用户名已提交过申请，正在等待管理员审核", 409)
                raise AuthError("该用户名已被占用，请更换其他用户名", 409)

            status = "pending"
            granted_roots: list[str] = []
            can_del = 0

            if clean_inv:
                inv_row = conn.execute(
                    "SELECT * FROM invite_codes WHERE code = ?", (clean_inv,)
                ).fetchone()
                if inv_row is None:
                    raise AuthError("邀请码无效或不存在", 400)
                if inv_row["expires_at"] and inv_row["expires_at"] < now:
                    raise AuthError("该邀请码已过期", 400)
                if int(inv_row["used_count"]) >= int(inv_row["max_uses"]):
                    raise AuthError("该邀请码已达到最大使用次数", 400)

                conn.execute(
                    "UPDATE invite_codes SET used_count = used_count + 1 WHERE code = ?",
                    (clean_inv,),
                )
                status = "active"
                try:
                    granted_roots = json.loads(inv_row["default_roots_json"] or "[]")
                except Exception:
                    granted_roots = []
                can_del = int(inv_row["can_delete_disk"] or 0)
            elif reg_mode == "invite_code":
                raise AuthError("当前系统仅限凭邀请码开通账号，请输入有效邀请码", 403)
            elif reg_mode == "open":
                status = "active"
            else:
                status = "pending"

            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, display_name, email, password_hash, recovery_key_hash,
                    role, status, allowed_roots_json, can_delete_disk, must_change_pw,
                    apply_note, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'user', ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    uid,
                    uname,
                    disp,
                    clean_email,
                    pw_hash,
                    rk_hash,
                    status,
                    json.dumps(granted_roots, ensure_ascii=False),
                    can_del,
                    clean_note,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            assert row is not None
            return {
                "user": self._row_to_public_user(row),
                "recovery_key": raw_rk,
                "active_immediately": status == "active",
            }

    # ------------------------------------------------------------------
    # Authentication & Session Lifecycle
    # ------------------------------------------------------------------
    def authenticate_user(self, username: str, password: str) -> dict[str, Any]:
        clean_uname = (username or "").strip().lower()
        if not clean_uname or not password:
            raise AuthError("请输入用户名和密码", 400)

        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_uname,)).fetchone()
        if row is None or not verify_secret(password, row["password_hash"]):
            raise AuthError("用户名或密码错误", 401)

        if row["status"] == "pending":
            raise AuthError("您的账号申请已提交，正在等待管理员审核通过", 403)
        if row["status"] != "active":
            raise AuthError("该账号已被停用，请联系系统管理员", 403)

        now = utc_now_iso()
        with self.transaction() as tx:
            tx.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?", (now, row["user_id"]))
        updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (row["user_id"],)).fetchone()
        assert updated is not None
        return self._row_to_public_user(updated)

    def create_session(
        self,
        user_id: str,
        *,
        user_agent: str = "",
        ip_addr: str = "",
        ttl_days: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        settings = self.get_settings(mask_secrets=False)
        days = ttl_days if ttl_days is not None else int(settings.get("session_ttl_days", 14))
        now_dt = utc_now()
        now_iso = now_dt.isoformat(timespec="seconds")
        exp_iso = (now_dt + timedelta(days=max(1, days))).isoformat(timespec="seconds")
        raw_token, tok_hash = generate_session_token()
        sid = f"sess_{uuid.uuid4().hex[:14]}"

        with self.transaction() as conn:
            # Opportunistically clean expired sessions for this user
            conn.execute(
                "DELETE FROM user_sessions WHERE user_id = ? AND expires_at < ?",
                (user_id, now_iso),
            )
            conn.execute(
                """
                INSERT INTO user_sessions (
                    session_id, user_id, token_sha256, user_agent, ip_addr,
                    created_at, expires_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    user_id,
                    tok_hash,
                    (user_agent or "")[:240],
                    (ip_addr or "")[:64],
                    now_iso,
                    exp_iso,
                    now_iso,
                ),
            )

        sess_info = {
            "session_id": sid,
            "user_id": user_id,
            "expires_at": exp_iso,
            "created_at": now_iso,
        }
        return raw_token, sess_info

    def get_user_by_session_token(
        self, raw_token: str | None
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if not raw_token:
            return None
        tok_hash = hash_token_sha256(raw_token)
        now_mono = time.monotonic()

        with self._cache_lock:
            cached = self._session_cache.get(tok_hash)
            if cached and cached[0] > now_mono:
                return cached[1], cached[2]

        conn = self._get_conn()
        now_iso = utc_now_iso()
        row = conn.execute(
            """
            SELECT s.session_id, s.expires_at, s.created_at AS sess_created_at,
                   s.user_agent, s.ip_addr, s.last_seen_at,
                   u.*
            FROM user_sessions s
            JOIN users u ON u.user_id = s.user_id
            WHERE s.token_sha256 = ?
            """,
            (tok_hash,),
        ).fetchone()
        if row is None:
            return None

        if row["expires_at"] < now_iso or row["status"] != "active":
            with self.transaction() as tx:
                tx.execute("DELETE FROM user_sessions WHERE session_id = ?", (row["session_id"],))
            return None

        user_pub = self._row_to_public_user(row)
        sess_pub = {
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "expires_at": row["expires_at"],
            "created_at": row["sess_created_at"],
            "user_agent": row["user_agent"],
            "ip_addr": row["ip_addr"],
            "last_seen_at": row["last_seen_at"],
        }

        with self._cache_lock:
            if len(self._session_cache) > 1024:
                self._session_cache.clear()
            self._session_cache[tok_hash] = (now_mono + 15.0, user_pub, sess_pub)
        return user_pub, sess_pub

    def revoke_token(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        tok_hash = hash_token_sha256(raw_token)
        with self._cache_lock:
            self._session_cache.pop(tok_hash, None)
        with self.transaction() as conn:
            conn.execute("DELETE FROM user_sessions WHERE token_sha256 = ?", (tok_hash,))

    def list_user_sessions(
        self, user_id: str, current_session_id: str | None = None
    ) -> list[dict[str, Any]]:
        conn = self._get_conn()
        now_iso = utc_now_iso()
        rows = conn.execute(
            """
            SELECT session_id, user_agent, ip_addr, created_at, expires_at, last_seen_at
            FROM user_sessions
            WHERE user_id = ? AND expires_at >= ?
            ORDER BY last_seen_at DESC, created_at DESC
            """,
            (user_id, now_iso),
        ).fetchall()
        return [
            {
                **dict(r),
                "is_current": bool(current_session_id and r["session_id"] == current_session_id),
            }
            for r in rows
        ]

    def revoke_session_by_id(self, user_id: str, session_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM user_sessions WHERE session_id = ? AND user_id = ?",
                (session_id, user_id),
            )
        self._invalidate_cache(user_id)
        return cur.rowcount > 0

    def revoke_other_sessions(self, user_id: str, keep_session_id: str | None = None) -> int:
        with self.transaction() as conn:
            if keep_session_id:
                cur = conn.execute(
                    "DELETE FROM user_sessions WHERE user_id = ? AND session_id != ?",
                    (user_id, keep_session_id),
                )
            else:
                cur = conn.execute("DELETE FROM user_sessions WHERE user_id = ?", (user_id,))
        self._invalidate_cache(user_id)
        return int(cur.rowcount or 0)

    # ------------------------------------------------------------------
    # Password Change, Recovery Key Rotation & 3-Channel Forgot Password
    # ------------------------------------------------------------------
    def update_own_profile(
        self, user_id: str, *, display_name: str | None = None, email: str | None = None
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if not row:
                raise AuthError("用户不存在", 404)
            new_disp = (display_name.strip() if display_name is not None else row["display_name"]) or row["username"]
            new_email = email.strip() if email is not None else (row["email"] or "")
            conn.execute(
                "UPDATE users SET display_name = ?, email = ?, updated_at = ? WHERE user_id = ?",
                (new_disp, new_email, now, user_id),
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert updated is not None
        self._invalidate_cache(user_id)
        return self._row_to_public_user(updated)

    def change_password(
        self,
        user_id: str,
        *,
        old_password: str,
        new_password: str,
        keep_session_id: str | None = None,
    ) -> int:
        try:
            validate_password(new_password)
        except ValueError as exc:
            raise AuthError(str(exc), 400) from exc

        if old_password == new_password:
            raise AuthError("新密码不能与当前密码相同", 400)

        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if not row:
            raise AuthError("用户不存在", 404)
        if not verify_secret(old_password, row["password_hash"]):
            raise AuthError("当前密码验证失败", 400)

        new_hash = hash_secret(new_password)
        now = utc_now_iso()
        with self.transaction() as tx:
            tx.execute(
                "UPDATE users SET password_hash = ?, must_change_pw = 0, updated_at = ? WHERE user_id = ?",
                (new_hash, now, user_id),
            )
        revoked = self.revoke_other_sessions(user_id, keep_session_id=keep_session_id)
        self._invalidate_cache(user_id)
        return revoked

    def rotate_recovery_key(self, user_id: str, current_password: str) -> str:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if not row:
            raise AuthError("用户不存在", 404)
        if not verify_secret(current_password, row["password_hash"]):
            raise AuthError("当前密码错误，无法重新生成恢复密钥", 400)

        raw_rk = generate_recovery_key()
        rk_hash = hash_secret(normalize_recovery_key(raw_rk))
        with self.transaction() as tx:
            tx.execute(
                "UPDATE users SET recovery_key_hash = ?, updated_at = ? WHERE user_id = ?",
                (rk_hash, utc_now_iso(), user_id),
            )
        return raw_rk

    def reset_password_with_recovery_key(
        self,
        *,
        username: str,
        recovery_key: str,
        new_password: str,
    ) -> tuple[dict[str, Any], str]:
        """Channel 1: Offline zero-dependency self-service reset via personal Recovery Key."""
        clean_uname = (username or "").strip().lower()
        norm_rk = normalize_recovery_key(recovery_key)
        if not clean_uname or not norm_rk:
            raise AuthError("请输入用户名和完整的恢复密钥", 400)
        try:
            validate_password(new_password)
        except ValueError as exc:
            raise AuthError(str(exc), 400) from exc

        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_uname,)).fetchone()
        if row is None or not verify_secret(norm_rk, row["recovery_key_hash"]):
            raise AuthError("用户名或恢复密钥不正确", 401)
        if row["status"] == "disabled":
            raise AuthError("该账号已被管理员停用，无法自助重置密码", 403)

        new_pw_hash = hash_secret(new_password)
        new_raw_rk = generate_recovery_key()
        new_rk_hash = hash_secret(normalize_recovery_key(new_raw_rk))
        now = utc_now_iso()

        with self.transaction() as tx:
            tx.execute(
                """
                UPDATE users SET
                    password_hash = ?,
                    recovery_key_hash = ?,
                    must_change_pw = 0,
                    updated_at = ?
                WHERE user_id = ?
                """,
                (new_pw_hash, new_rk_hash, now, row["user_id"]),
            )
            tx.execute("DELETE FROM user_sessions WHERE user_id = ?", (row["user_id"],))
            tx.execute(
                "UPDATE password_reset_requests SET status = 'completed', updated_at = ? WHERE user_id = ? AND status IN ('pending', 'code_issued')",
                (now, row["user_id"]),
            )
            updated = tx.execute("SELECT * FROM users WHERE user_id = ?", (row["user_id"],)).fetchone()
            assert updated is not None

        self._invalidate_cache(row["user_id"])
        return self._row_to_public_user(updated), new_raw_rk

    def create_admin_reset_request(self, *, username: str, request_note: str = "") -> dict[str, Any]:
        """Channel 2 (Step 1): User submits a password reset ticket for an Admin to approve."""
        clean_uname = (username or "").strip().lower()
        if not clean_uname:
            raise AuthError("请输入需要找回密码的用户名", 400)

        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_uname,)).fetchone()
        if row is None:
            raise AuthError("未找到该用户名对应的账号", 404)
        if row["status"] == "disabled":
            raise AuthError("该账号已被停用，请直接联系管理员", 403)

        now = utc_now_iso()
        note = (request_note or "").strip()[:300]
        uid = row["user_id"]

        with self.transaction() as tx:
            existing = tx.execute(
                """
                SELECT id FROM password_reset_requests
                WHERE user_id = ? AND channel = 'admin_assist' AND status IN ('pending', 'code_issued')
                ORDER BY id DESC LIMIT 1
                """,
                (uid,),
            ).fetchone()
            if existing:
                tx.execute(
                    """
                    UPDATE password_reset_requests
                    SET status = 'pending', request_note = ?, otp_hash = '', attempt_count = 0, expires_at = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (note, now, existing["id"]),
                )
                req_id = int(existing["id"])
            else:
                cur = tx.execute(
                    """
                    INSERT INTO password_reset_requests (
                        user_id, channel, status, request_note, created_at, updated_at
                    ) VALUES (?, 'admin_assist', 'pending', ?, ?, ?)
                    """,
                    (uid, note, now, now),
                )
                req_id = int(cur.lastrowid)

        return {"request_id": req_id, "username": clean_uname, "status": "pending"}

    def approve_reset_request(
        self, req_id: int, *, admin_user_id: str, ttl_minutes: int = 15
    ) -> dict[str, Any]:
        """Channel 2 (Admin Action): Issue a 15-minute one-time 8-digit reset code for the user."""
        raw_code = generate_admin_reset_code()
        code_hash = hash_secret(normalize_otp_code(raw_code))
        now_dt = utc_now()
        now_iso = now_dt.isoformat(timespec="seconds")
        exp_iso = (now_dt + timedelta(minutes=max(5, ttl_minutes))).isoformat(timespec="seconds")

        with self.transaction() as conn:
            req = conn.execute(
                """
                SELECT r.*, u.username, u.display_name
                FROM password_reset_requests r
                JOIN users u ON u.user_id = r.user_id
                WHERE r.id = ?
                """,
                (req_id,),
            ).fetchone()
            if not req:
                raise AuthError("密码重置申请不存在", 404)
            if req["status"] not in ("pending", "code_issued"):
                raise AuthError("该重置申请已处理或已失效", 400)

            conn.execute(
                """
                UPDATE password_reset_requests
                SET status = 'code_issued',
                    otp_hash = ?,
                    attempt_count = 0,
                    expires_at = ?,
                    updated_at = ?,
                    handled_by = ?
                WHERE id = ?
                """,
                (code_hash, exp_iso, now_iso, admin_user_id, req_id),
            )

        return {
            "request_id": req_id,
            "username": req["username"],
            "display_name": req["display_name"],
            "reset_code": raw_code,
            "expires_at": exp_iso,
            "ttl_minutes": ttl_minutes,
        }

    def reject_reset_request(self, req_id: int, *, admin_user_id: str) -> None:
        now_iso = utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE password_reset_requests
                SET status = 'rejected', updated_at = ?, handled_by = ?
                WHERE id = ? AND status IN ('pending', 'code_issued')
                """,
                (now_iso, admin_user_id, req_id),
            )
            if cur.rowcount == 0:
                raise AuthError("未找到待处理的密码重置申请", 404)

    def create_email_otp_request(
        self, *, username: str, ttl_minutes: int = 10
    ) -> tuple[dict[str, Any], str]:
        """Channel 3 (Optional SMTP): Issue a 6-digit email OTP with 60s send cooldown."""
        clean_uname = (username or "").strip().lower()
        if not clean_uname:
            raise AuthError("请输入用户名", 400)

        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_uname,)).fetchone()
        if not row:
            raise AuthError("未找到该用户名对应的账号", 404)
        if row["status"] == "disabled":
            raise AuthError("该账号已被停用", 403)
        email = (row["email"] or "").strip()
        if not email or "@" not in email:
            raise AuthError("该账号未绑定邮箱，请使用「恢复密钥」或「向管理员申请重置」", 400)

        now_dt = utc_now()
        now_iso = now_dt.isoformat(timespec="seconds")
        cooldown_cutoff = (now_dt - timedelta(seconds=55)).isoformat(timespec="seconds")

        recent = conn.execute(
            """
            SELECT updated_at FROM password_reset_requests
            WHERE user_id = ? AND channel = 'email_otp' AND updated_at > ?
            ORDER BY id DESC LIMIT 1
            """,
            (row["user_id"], cooldown_cutoff),
        ).fetchone()
        if recent:
            raise AuthError("验证码发送过于频繁，请稍候 1 分钟再试", 429)

        otp = generate_email_otp()
        otp_hash = hash_secret(normalize_otp_code(otp))
        exp_iso = (now_dt + timedelta(minutes=max(3, ttl_minutes))).isoformat(timespec="seconds")

        with self.transaction() as tx:
            tx.execute(
                "UPDATE password_reset_requests SET status = 'expired', updated_at = ? WHERE user_id = ? AND channel = 'email_otp' AND status = 'code_issued'",
                (now_iso, row["user_id"]),
            )
            tx.execute(
                """
                INSERT INTO password_reset_requests (
                    user_id, channel, status, otp_hash, attempt_count, expires_at, created_at, updated_at
                ) VALUES (?, 'email_otp', 'code_issued', ?, 0, ?, ?, ?)
                """,
                (row["user_id"], otp_hash, exp_iso, now_iso, now_iso),
            )

        return self._row_to_public_user(row), otp

    def confirm_reset_code(
        self,
        *,
        username: str,
        reset_code: str,
        new_password: str,
    ) -> dict[str, Any]:
        """Channel 2 & 3 (Step 2): Redeem admin-issued 8-digit code or 6-digit email OTP to set new password."""
        clean_uname = (username or "").strip().lower()
        norm_code = normalize_otp_code(reset_code)
        if not clean_uname or not norm_code:
            raise AuthError("请输入用户名与重置验证码", 400)
        try:
            validate_password(new_password)
        except ValueError as exc:
            raise AuthError(str(exc), 400) from exc

        conn = self._get_conn()
        user_row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_uname,)).fetchone()
        if not user_row:
            raise AuthError("用户名或重置码无效", 401)
        if user_row["status"] == "disabled":
            raise AuthError("该账号已被停用", 403)

        now_iso = utc_now_iso()
        uid = user_row["user_id"]
        reqs = conn.execute(
            """
            SELECT * FROM password_reset_requests
            WHERE user_id = ? AND status = 'code_issued'
            ORDER BY id DESC
            """,
            (uid,),
        ).fetchall()

        if not reqs:
            raise AuthError("当前没有已签发的有效重置码（若已提交管理员重置申请，请等待管理员批准并告知重置码）", 400)

        matched_req_id: int | None = None
        for rq in reqs:
            if rq["expires_at"] and rq["expires_at"] < now_iso:
                with self.transaction() as tx:
                    tx.execute(
                        "UPDATE password_reset_requests SET status = 'expired', updated_at = ? WHERE id = ?",
                        (now_iso, rq["id"]),
                    )
                continue
            if int(rq["attempt_count"]) >= 5:
                with self.transaction() as tx:
                    tx.execute(
                        "UPDATE password_reset_requests SET status = 'expired', updated_at = ? WHERE id = ?",
                        (now_iso, rq["id"]),
                    )
                continue
            if verify_secret(norm_code, rq["otp_hash"]):
                matched_req_id = int(rq["id"])
                break
            else:
                with self.transaction() as tx:
                    new_att = int(rq["attempt_count"]) + 1
                    new_st = "expired" if new_att >= 5 else "code_issued"
                    tx.execute(
                        "UPDATE password_reset_requests SET attempt_count = ?, status = ?, updated_at = ? WHERE id = ?",
                        (new_att, new_st, now_iso, rq["id"]),
                    )

        if matched_req_id is None:
            raise AuthError("重置码不正确或已过期", 401)

        new_pw_hash = hash_secret(new_password)
        with self.transaction() as tx:
            tx.execute(
                "UPDATE users SET password_hash = ?, must_change_pw = 0, updated_at = ? WHERE user_id = ?",
                (new_pw_hash, now_iso, uid),
            )
            tx.execute(
                "UPDATE password_reset_requests SET status = 'completed', updated_at = ? WHERE user_id = ? AND status IN ('pending', 'code_issued')",
                (now_iso, uid),
            )
            tx.execute("DELETE FROM user_sessions WHERE user_id = ?", (uid,))
            updated = tx.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            assert updated is not None

        self._invalidate_cache(uid)
        return self._row_to_public_user(updated)

    # ------------------------------------------------------------------
    # Admin User Management, Reset Queue & Invite Codes
    # ------------------------------------------------------------------
    def get_user(self, user_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return self._row_to_public_user(row) if row else None

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", ((username or "").strip().lower(),)
        ).fetchone()
        return self._row_to_public_user(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT * FROM users
            ORDER BY
                CASE WHEN status = 'pending' THEN 0 WHEN status = 'active' THEN 1 ELSE 2 END,
                CASE WHEN role = 'admin' THEN 0 ELSE 1 END,
                created_at ASC
            """
        ).fetchall()
        return [self._row_to_public_user(r) for r in rows]

    def get_admin_pending_counts(self) -> dict[str, int]:
        conn = self._get_conn()
        u_cnt = int(
            conn.execute("SELECT COUNT(*) AS cnt FROM users WHERE status = 'pending'").fetchone()["cnt"] or 0
        )
        r_cnt = int(
            conn.execute(
                "SELECT COUNT(*) AS cnt FROM password_reset_requests WHERE channel = 'admin_assist' AND status = 'pending'"
            ).fetchone()["cnt"]
            or 0
        )
        return {
            "pending_accounts": u_cnt,
            "pending_resets": r_cnt,
            "total_pending": u_cnt + r_cnt,
        }

    def admin_create_user(
        self,
        *,
        username: str,
        password: str,
        display_name: str = "",
        email: str = "",
        role: str = "user",
        allowed_roots: list[str] | None = None,
        can_delete_disk: bool = False,
    ) -> tuple[dict[str, Any], str]:
        try:
            uname = normalize_username(username)
            validate_password(password)
        except ValueError as exc:
            raise AuthError(str(exc), 400) from exc

        if role not in ("admin", "user"):
            raise AuthError("无效的用户角色", 400)

        disp = (display_name or "").strip() or uname
        clean_email = (email or "").strip()
        roots = ["*"] if (role == "admin" and allowed_roots is None) else list(allowed_roots or [])
        can_del = 1 if (role == "admin" and not allowed_roots) else int(bool(can_delete_disk))

        raw_rk = generate_recovery_key()
        pw_hash = hash_secret(password)
        rk_hash = hash_secret(normalize_recovery_key(raw_rk))
        uid = f"u_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()

        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM users WHERE username = ?", (uname,)).fetchone():
                raise AuthError("该用户名已存在", 409)
            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, display_name, email, password_hash, recovery_key_hash,
                    role, status, allowed_roots_json, can_delete_disk, must_change_pw,
                    apply_note, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, 0, 'created_by_admin', ?, ?)
                """,
                (
                    uid,
                    uname,
                    disp,
                    clean_email,
                    pw_hash,
                    rk_hash,
                    role,
                    json.dumps(roots, ensure_ascii=False),
                    can_del,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            assert row is not None
            return self._row_to_public_user(row), raw_rk

    def admin_update_user(
        self,
        user_id: str,
        *,
        acting_admin_id: str,
        display_name: str | None = None,
        email: str | None = None,
        role: str | None = None,
        status: str | None = None,
        allowed_roots: list[str] | None = None,
        can_delete_disk: bool | None = None,
        reset_password: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if not row:
                raise AuthError("目标用户不存在", 404)

            next_role = role if role is not None else row["role"]
            next_status = status if status is not None else row["status"]
            if next_role not in ("admin", "user"):
                raise AuthError("无效的角色类型", 400)
            if next_status not in ("pending", "active", "disabled"):
                raise AuthError("无效的用户状态", 400)

            # Prevent locking out the last active admin!
            if row["role"] == "admin" and (next_role != "admin" or next_status != "active"):
                other_admins = int(
                    conn.execute(
                        "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND status = 'active' AND user_id != ?",
                        (user_id,),
                    ).fetchone()["cnt"]
                    or 0
                )
                if other_admins == 0:
                    raise AuthError("系统必须至少保留一名处于启用状态的管理员", 400)

            if user_id == acting_admin_id and next_status != "active":
                raise AuthError("不能停用当前正在登录的管理员自身账号", 400)

            next_disp = (display_name.strip() if display_name is not None else row["display_name"]) or row["username"]
            next_email = email.strip() if email is not None else (row["email"] or "")
            if allowed_roots is not None:
                clean_roots = [str(x).strip() for x in allowed_roots if str(x).strip()]
            else:
                try:
                    clean_roots = json.loads(row["allowed_roots_json"] or "[]")
                except Exception:
                    clean_roots = []
                if row["role"] != "admin" and next_role == "admin" and not clean_roots:
                    clean_roots = ["*"]

            next_can_del = int(bool(can_delete_disk)) if can_delete_disk is not None else int(row["can_delete_disk"] or 0)
            next_pw_hash = row["password_hash"]
            revoke_all = next_status != "active"

            if reset_password is not None and reset_password != "":
                try:
                    validate_password(reset_password)
                except ValueError as exc:
                    raise AuthError(str(exc), 400) from exc
                next_pw_hash = hash_secret(reset_password)
                revoke_all = True

            conn.execute(
                """
                UPDATE users SET
                    display_name = ?,
                    email = ?,
                    role = ?,
                    status = ?,
                    allowed_roots_json = ?,
                    can_delete_disk = ?,
                    password_hash = ?,
                    updated_at = ?
                WHERE user_id = ?
                """,
                (
                    next_disp,
                    next_email,
                    next_role,
                    next_status,
                    json.dumps(clean_roots, ensure_ascii=False),
                    next_can_del,
                    next_pw_hash,
                    now,
                    user_id,
                ),
            )
            if revoke_all:
                conn.execute("DELETE FROM user_sessions WHERE user_id = ?", (user_id,))
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert updated is not None

        self._invalidate_cache(user_id)
        return self._row_to_public_user(updated)

    def admin_delete_user(self, user_id: str, *, acting_admin_id: str) -> dict[str, Any]:
        if user_id == acting_admin_id:
            raise AuthError("不能删除当前正在登录的管理员自身账号", 400)

        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if not row:
                raise AuthError("用户不存在", 404)
            if row["role"] == "admin" and row["status"] == "active":
                other_admins = int(
                    conn.execute(
                        "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND status = 'active' AND user_id != ?",
                        (user_id,),
                    ).fetchone()["cnt"]
                    or 0
                )
                if other_admins == 0:
                    raise AuthError("系统必须至少保留一名活跃管理员", 400)
            pub = self._row_to_public_user(row)
            conn.execute("DELETE FROM user_sessions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM password_reset_requests WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))

        self._invalidate_cache(user_id)
        return pub

    def list_reset_requests(self, only_active: bool = False) -> list[dict[str, Any]]:
        conn = self._get_conn()
        where = "WHERE r.status IN ('pending', 'code_issued')" if only_active else ""
        rows = conn.execute(
            f"""
            SELECT r.*, u.username, u.display_name, u.email
            FROM password_reset_requests r
            JOIN users u ON u.user_id = r.user_id
            {where}
            ORDER BY
                CASE WHEN r.status = 'pending' THEN 0 WHEN r.status = 'code_issued' THEN 1 ELSE 2 END,
                r.updated_at DESC
            LIMIT 100
            """
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "user_id": r["user_id"],
                "username": r["username"],
                "display_name": r["display_name"],
                "email": r["email"] or "",
                "channel": r["channel"],
                "status": r["status"],
                "request_note": r["request_note"] or "",
                "attempt_count": int(r["attempt_count"] or 0),
                "expires_at": r["expires_at"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def create_invite_code(
        self,
        *,
        created_by: str,
        max_uses: int = 1,
        ttl_days: int = 7,
        note: str = "",
        default_roots: list[str] | None = None,
        can_delete_disk: bool = False,
    ) -> dict[str, Any]:
        code = generate_invite_code()
        now_dt = utc_now()
        now_iso = now_dt.isoformat(timespec="seconds")
        exp_iso = (
            (now_dt + timedelta(days=max(1, ttl_days))).isoformat(timespec="seconds")
            if ttl_days > 0
            else None
        )
        clean_roots = [str(x).strip() for x in (default_roots or []) if str(x).strip()]

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO invite_codes (
                    code, note, default_roots_json, can_delete_disk,
                    max_uses, used_count, expires_at, created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    code,
                    (note or "").strip()[:120],
                    json.dumps(clean_roots, ensure_ascii=False),
                    int(bool(can_delete_disk)),
                    max(1, int(max_uses)),
                    exp_iso,
                    created_by,
                    now_iso,
                ),
            )
        return {
            "code": code,
            "note": (note or "").strip()[:120],
            "default_roots": clean_roots,
            "can_delete_disk": bool(can_delete_disk),
            "max_uses": max(1, int(max_uses)),
            "used_count": 0,
            "expires_at": exp_iso,
            "created_at": now_iso,
        }

    def list_invite_codes(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute("SELECT * FROM invite_codes ORDER BY created_at DESC").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                roots = json.loads(r["default_roots_json"] or "[]")
            except Exception:
                roots = []
            out.append(
                {
                    "code": r["code"],
                    "note": r["note"] or "",
                    "default_roots": roots,
                    "can_delete_disk": bool(r["can_delete_disk"]),
                    "max_uses": int(r["max_uses"]),
                    "used_count": int(r["used_count"]),
                    "expires_at": r["expires_at"],
                    "created_at": r["created_at"],
                }
            )
        return out

    def delete_invite_code(self, code: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM invite_codes WHERE code = ?", ((code or "").strip().upper(),))
            return cur.rowcount > 0
