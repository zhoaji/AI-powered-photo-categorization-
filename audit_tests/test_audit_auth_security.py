"""Audit: authentication / authorization / sandbox edge cases that matter for a network-exposed NAS app.

Every test asserts the *correct* behaviour; failures document defects.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import create_app
from src.auth.security import LoginRateLimiter
from src.core.config import load_config
from audit_tests.helpers import build_multiuser_app, install_mocks, jpeg_bytes


def _user_client(app, **kw) -> TestClient:
    ra = TestClient(app).post("/api/v1/auth/setup", json={"username": "rootadmin", "password": "pw-audit-123"})
    assert ra.status_code == 200, ra.text
    c = TestClient(app, **kw)
    r = c.post("/api/v1/auth/register", json={"username": "alice", "password": "pw-audit-123"})
    assert r.status_code == 200, r.text
    return c


def _admin_client(app) -> TestClient:
    c = TestClient(app)
    assert c.post("/api/v1/auth/login", json={"username": "rootadmin", "password": "pw-audit-123"}).status_code == 200
    return c


# ---------------------------------------------------------------------------------------------- #
# 1. Moving the photo DB to another disk must not silently switch authentication off
# ---------------------------------------------------------------------------------------------- #
def test_auth_is_not_silently_disabled_by_custom_db_path(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "photos.db")  # e.g. relocated to an SSD
    cfg.models["auth"] = {"enabled": True}  # login explicitly switched ON, auth db left at its default location
    cfg.ensure_dirs()
    app = create_app(cfg)
    install_mocks(app)

    assert app.state.auth_enabled is True, (
        "auth.enabled=true was silently ignored because runtime.db_path is not the default string; "
        "every network client is now treated as wildcard admin"
    )
    c = TestClient(app)
    assert c.get("/api/v1/studio/folders").status_code == 401


# ---------------------------------------------------------------------------------------------- #
# 2. /admin/* routes must require the admin role
# ---------------------------------------------------------------------------------------------- #
def test_admin_refuse_requires_admin_role(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    alice = _user_client(app)
    r = alice.post("/api/v1/admin/refuse")
    assert r.status_code == 403, f"normal user triggered a global re-fusion / taxonomy reload: HTTP {r.status_code}"


# ---------------------------------------------------------------------------------------------- #
# 3. The 5-attempt limit on a password reset code must hold under concurrent requests
# ---------------------------------------------------------------------------------------------- #
def test_reset_code_attempt_limit_holds_under_concurrency(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    _user_client(app)
    anon = TestClient(app)
    admin = _admin_client(app)
    req_id = anon.post("/api/v1/auth/forgot/request-admin", json={"username": "alice"}).json()["request_id"]
    code = admin.post(f"/api/v1/admin/reset-requests/{req_id}/approve").json()["reset_code"]

    def wrong_guess(i: int) -> int:
        return TestClient(app).post(
            "/api/v1/auth/forgot/confirm-code",
            json={"username": "alice", "reset_code": f"{i:04d}-{i:04d}", "new_password": "Hijacked-Pass-1"},
        ).status_code

    with ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(wrong_guess, range(24)))  # 24 wrong guesses -> far more than the 5 allowed

    import sqlite3

    auth_db = next((tmp_path / "data" / "auth").glob("auth.db"))
    conn = sqlite3.connect(auth_db)
    try:
        rows = conn.execute("SELECT status, attempt_count FROM password_reset_requests ORDER BY id DESC LIMIT 1").fetchall()
    finally:
        conn.close()
    print(f"\n[reset-code] request state after 24 concurrent wrong guesses: {rows}")
    assert rows and rows[0][1] >= 5, (
        f"24 wrong guesses were recorded as only {rows[0][1] if rows else '?'} attempt(s); "
        "the 5-attempt lock-out is bypassable with concurrent requests"
    )


# ---------------------------------------------------------------------------------------------- #
# 4. CORS must not reflect arbitrary origins together with credentials
# ---------------------------------------------------------------------------------------------- #
def test_cors_does_not_reflect_arbitrary_origin_with_credentials(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    c = TestClient(app)
    r = c.options(
        "/api/v1/auth/me",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )
    acao = r.headers.get("access-control-allow-origin")
    acac = r.headers.get("access-control-allow-credentials")
    assert not (acao == "https://evil.example" and acac == "true"), (acao, acac)


# ---------------------------------------------------------------------------------------------- #
# 5. Directory existence must not be disclosed before the sandbox decision
# ---------------------------------------------------------------------------------------------- #
def test_scan_target_existence_not_disclosed_before_authorization(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    alice = _user_client(app)
    r_forbidden = alice.post("/api/v1/jobs/scan", json={"target_path": "/etc", "run_async": True})
    r_missing = alice.post("/api/v1/jobs/scan", json={"target_path": "/definitely_not_here_12345", "run_async": True})
    assert r_forbidden.status_code == r_missing.status_code, (
        f"exists -> {r_forbidden.status_code} '{r_forbidden.json().get('detail')}', "
        f"missing -> {r_missing.status_code} '{r_missing.json().get('detail')}'"
    )


# ---------------------------------------------------------------------------------------------- #
# 6. Login rate limiter memory must be bounded (keys contain attacker-chosen usernames)
# ---------------------------------------------------------------------------------------------- #
def test_login_rate_limiter_memory_is_bounded() -> None:
    rl = LoginRateLimiter(max_failures=6, window_sec=300.0, lock_sec=300.0)
    for i in range(50_000):
        rl.record_failure(f"login_u:attacker_{i}")
    size = len(getattr(rl, "_failures", {})) + len(getattr(rl, "_locked_until", {}))
    print(f"\n[rate-limiter] entries retained after 50k distinct failed usernames: {size}")
    assert size < 50_000, "every failed login for a new username leaves a permanent entry"


# ---------------------------------------------------------------------------------------------- #
# 8. A corrupted personal-probe file (crash during joblib.dump) must not break the studio
# ---------------------------------------------------------------------------------------------- #
def test_corrupt_probe_file_does_not_break_studio(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    alice = _user_client(app, raise_server_exceptions=False)
    for probe_dir in (tmp_path / "data" / "users").glob("*/probe"):
        (probe_dir / "linear_probe_mock_siglip_8d.joblib").write_bytes(b"\x80\x05prob")  # truncated pickle

    r = alice.get("/api/v1/studio/bootstrap")
    assert r.status_code == 200, f"bootstrap failed because of a corrupt probe file: HTTP {r.status_code}"


# ---------------------------------------------------------------------------------------------- #
# 9. 16-bit PNG/TIFF (scans, astrophotography) must not decode to a blank white image
# ---------------------------------------------------------------------------------------------- #
def test_16bit_png_is_not_decoded_as_blank(tmp_path: Path) -> None:
    from src.core.thumbnails import prepare_cached_images

    arr16 = np.zeros((300, 400), dtype=np.uint16)
    arr16[:] = np.linspace(2000, 8000, 300 * 400).reshape(300, 400).astype(np.uint16)
    src = tmp_path / "scan16.png"
    Image.fromarray(arr16, mode="I;16").save(src, format="PNG")
    ref = (arr16 / 257).astype(np.uint8)  # correct tone-mapped reference (16-bit -> 8-bit)

    prep = prepare_cached_images(
        photo_id="ab" * 32,
        file_path=src,
        work_cache_dir=tmp_path / "work",
        thumbs_dir=tmp_path / "thumbs",
        retain_work_rgb=True,
    )
    work = prep.work_rgb
    assert work is not None
    lo, hi = int(work.min()), int(work.max())
    print(f"\n[16bit-png] decoded work image range: min={lo} max={hi} (reference range {int(ref.min())}..{int(ref.max())})")
    assert hi - lo > 30, f"16-bit image lost all contrast (min={lo}, max={hi})"
