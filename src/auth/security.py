"""Cryptographic password/recovery-key hashing (stdlib scrypt), token helpers, brute-force limiter, and optional SMTP sender."""

from __future__ import annotations

from email.message import EmailMessage
import hashlib
import hmac
import re
import secrets
import smtplib
import ssl
import threading
import time
from typing import Any

USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,30}[a-z0-9_]$")
RECOVERY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


def normalize_username(raw: str) -> str:
    clean = (raw or "").strip().lower()
    if len(clean) < 3 or len(clean) > 32:
        raise ValueError("用户名长度需在 3 到 32 个字符之间")
    if not USERNAME_RE.match(clean):
        raise ValueError("用户名仅支持小写字母、数字、下划线、点或短横线，且需以字母或数字开头")
    if clean in {"all", "system", "root_internal", "auth", "shared"}:
        raise ValueError("该用户名为系统保留字，请更换其他用户名")
    return clean


def validate_password(password: str) -> None:
    if not password or len(password) < 6:
        raise ValueError("密码长度不能少于 6 位字符")
    if len(password) > 128:
        raise ValueError("密码长度不能超过 128 位字符")


def hash_secret(plain: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        plain.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_secret(plain: str, encoded: str) -> bool:
    if not plain or not encoded:
        return False
    try:
        parts = encoded.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        dk = hashlib.scrypt(
            plain.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


def generate_session_token() -> tuple[str, str]:
    """Return (raw_cookie_or_bearer_token, sha256_hex_digest_for_db)."""
    raw = secrets.token_urlsafe(36)
    return raw, hash_token_sha256(raw)


def hash_token_sha256(raw_token: str) -> str:
    return hashlib.sha256((raw_token or "").encode("utf-8")).hexdigest()


def generate_recovery_key() -> str:
    """Generate an 80-bit unambiguous recovery key formatted as NASP-XXXX-XXXX-XXXX-XXXX."""
    groups = [
        "".join(secrets.choice(RECOVERY_ALPHABET) for _ in range(4))
        for _ in range(4)
    ]
    return "NASP-" + "-".join(groups)


def normalize_recovery_key(raw: str) -> str:
    clean = re.sub(r"[\s\-]+", "", (raw or "").strip().upper())
    if clean.startswith("NASP"):
        clean = clean[4:]
    return clean


def generate_admin_reset_code() -> str:
    """Generate an 8-digit one-time reset code formatted as XXXX-XXXX."""
    left = f"{secrets.randbelow(10000):04d}"
    right = f"{secrets.randbelow(10000):04d}"
    return f"{left}-{right}"


def generate_email_otp() -> str:
    return f"{secrets.randbelow(1000000):06d}"


def normalize_otp_code(raw: str) -> str:
    return re.sub(r"[\s\-]+", "", (raw or "").strip())


def generate_invite_code() -> str:
    part = "".join(secrets.choice(RECOVERY_ALPHABET) for _ in range(8))
    return f"INV-{part[:4]}-{part[4:]}"


class LoginRateLimiter:
    """In-memory sliding-window brute-force limiter keyed by IP or username."""

    def __init__(self, max_failures: int = 6, window_sec: float = 300.0, lock_sec: float = 300.0) -> None:
        self.max_failures = max_failures
        self.window_sec = window_sec
        self.lock_sec = lock_sec
        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = {}
        self._locked_until: dict[str, float] = {}

    def check_allowed(self, key: str) -> int:
        """Return 0 if allowed, or remaining cooldown seconds if temporarily locked."""
        now = time.monotonic()
        with self._lock:
            until = self._locked_until.get(key, 0.0)
            if until > now:
                return max(1, int(round(until - now)))
            if until > 0:
                self._locked_until.pop(key, None)
            return 0

    def record_failure(self, key: str) -> int:
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            arr = [t for t in self._failures.get(key, []) if t >= cutoff]
            arr.append(now)
            if len(arr) >= self.max_failures:
                self._failures.pop(key, None)
                self._locked_until[key] = now + self.lock_sec
                return int(self.lock_sec)
            self._failures[key] = arr
            return 0

    def record_success(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)


def send_smtp_otp_email(
    smtp_cfg: dict[str, Any],
    *,
    to_email: str,
    username: str,
    otp_code: str,
    ttl_minutes: int = 10,
) -> None:
    """Send 6-digit password reset verification email via stdlib smtplib."""
    host = str(smtp_cfg.get("host") or "").strip()
    port = int(smtp_cfg.get("port") or 465)
    smtp_user = str(smtp_cfg.get("username") or "").strip()
    smtp_pass = str(smtp_cfg.get("password") or "")
    from_email = str(smtp_cfg.get("from_email") or smtp_user).strip()
    use_ssl = bool(smtp_cfg.get("use_ssl", port == 465))

    if not host or not from_email:
        raise ValueError("系统尚未完成 SMTP 发件服务器配置")

    msg = EmailMessage()
    msg["Subject"] = f"【NAS Photo Studio】密码重置验证码：{otp_code}"
    msg["From"] = from_email
    msg["To"] = to_email
    msg.set_content(
        f"您好，{username}：\n\n"
        f"您正在重置 NAS Photo Studio 智能本地图库的登录密码。\n"
        f"本次 6 位验证码为：{otp_code}\n"
        f"该验证码将在 {ttl_minutes} 分钟后失效，请勿泄露给他人。\n\n"
        f"如非本人操作，请忽略此邮件。\n"
    )

    context = ssl.create_default_context()
    if use_ssl:
        with smtplib.SMTP_SSL(host, port, timeout=12.0, context=context) as server:
            if smtp_user:
                server.login(smtp_user, smtp_pass)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=12.0) as server:
            server.ehlo()
            server.starttls(context=context)
            if smtp_user:
                server.login(smtp_user, smtp_pass)
            server.send_message(msg)
