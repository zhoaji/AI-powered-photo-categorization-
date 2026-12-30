"""Audit: web upload endpoint (`POST /api/v1/studio/upload`) - the primary large-file import path.

Every test asserts the *correct* behaviour; failures document defects.
"""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from audit_tests.helpers import build_multiuser_app, jpeg_bytes


def _client(app, **kw) -> TestClient:
    """Create the first admin (required before anyone can register), then a normal user session."""
    if not getattr(app.state, "_audit_setup_done", False):
        ra = TestClient(app).post("/api/v1/auth/setup", json={"username": "rootadmin", "password": "pw-audit-123"})
        assert ra.status_code == 200, ra.text
        app.state._audit_setup_done = True
    c = TestClient(app, **kw)
    r = c.post("/api/v1/auth/register", json={"username": "uploader", "password": "pw-audit-123", "display_name": "U"})
    assert r.status_code == 200, r.text
    return c


def _library(tmp_path: Path) -> Path:
    libs = [p for p in (tmp_path / "data" / "users").glob("*/library") if p.parent.name != _admin_id(tmp_path)]
    assert len(libs) == 1, libs
    return libs[0]


def _admin_id(tmp_path: Path) -> str:
    import sqlite3

    dbs = list((tmp_path / "data" / "auth").glob("auth.db"))
    conn = sqlite3.connect(dbs[0])
    try:
        row = conn.execute("SELECT user_id FROM users WHERE username = 'rootadmin'").fetchone()
    finally:
        conn.close()
    return row[0]


def _files(client: TestClient, specs: list[tuple[str, bytes, str]], **form) -> object:
    files = [("files", (name, io.BytesIO(data), mime)) for name, data, mime in specs]
    return client.post("/api/v1/studio/upload", files=files, data=form)


# ---------------------------------------------------------------------------------------------- #
def test_upload_two_jpegs_with_auto_scan_indexes_them(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app)
    r = _files(
        client,
        [("IMG_0001.jpg", jpeg_bytes((16, 48, 80)), "image/jpeg"), ("IMG_0002.jpg", jpeg_bytes((80, 16, 48)), "image/jpeg")],
        album_name="holiday",
        auto_scan="true",
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["saved_files"] == 2 and body["skipped_files"] == 0, body
    assert Path(body["album_dir"]).is_dir()
    saved = sorted(p.name for p in Path(body["album_dir"]).iterdir())
    assert saved == ["IMG_0001.jpg", "IMG_0002.jpg"], saved

    lib = _library(tmp_path)
    r2 = client.get("/api/v1/studio/photos")
    assert r2.status_code == 200
    assert r2.json()["total"] == 2, r2.json()["total"]
    assert all(it["ai_status"] == "done" for it in r2.json()["items"]), r2.json()["items"]
    assert lib.is_relative_to(tmp_path)


# ---------------------------------------------------------------------------------------------- #
def test_upload_rejects_empty_and_unsupported_files_without_leftovers(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app)
    r = _files(
        client,
        [("empty.jpg", b"", "image/jpeg"), ("tool.exe", b"MZ" + b"\x00" * 100, "application/octet-stream"),
         ("notes.txt", b"hello", "text/plain"), (".hidden.jpg", b"x" * 10, "image/jpeg")],
        album_name="junk",
    )
    assert r.status_code == 400, (r.status_code, r.text)
    leftovers = [p for p in _library(tmp_path).rglob("*") if p.is_file()]
    assert leftovers == [], leftovers


# ---------------------------------------------------------------------------------------------- #
def test_upload_file_disguised_as_image_is_quarantined_after_scan(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app)
    payload = b"<html><script>alert(document.cookie)</script></html>"
    r = _files(client, [("evil.jpg", payload, "image/jpeg")], album_name="sneaky", auto_scan="true")
    assert r.status_code == 200, r.text  # server stores it (extension-only validation)
    items = client.get("/api/v1/studio/photos").json()["items"]
    assert len(items) == 1 and items[0]["ai_status"] != "done", items  # never surfaces as an analysed photo


# ---------------------------------------------------------------------------------------------- #
def test_upload_long_unicode_filename_is_accepted(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app, raise_server_exceptions=False)
    long_name = "周末和家人一起去郊外爬山野餐时拍摄的照片" * 5 + ".jpg"  # 100 CJK chars = 300 bytes in UTF-8 (>255)
    assert len(long_name.encode("utf-8")) > 255
    r = _files(client, [(long_name, jpeg_bytes((16, 48, 80)), "image/jpeg")], album_name="long")
    assert r.status_code == 200, f"valid photo rejected with HTTP {r.status_code}: {r.text[:200]}"
    assert r.json()["saved_files"] == 1
    assert any(p.suffix == ".jpg" for p in Path(r.json()["album_dir"]).iterdir())


# ---------------------------------------------------------------------------------------------- #
def test_upload_album_name_cannot_escape_private_library(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app, raise_server_exceptions=False)
    for album in ("../../escape", "..", "/tmp/absolute", "a/b/c", "con:trolled", "album."):
        r = _files(client, [("x.jpg", jpeg_bytes((16, 48, 80)), "image/jpeg")], album_name=album)
        assert r.status_code == 200, (album, r.status_code, r.text[:200])
        album_dir = Path(r.json()["album_dir"]).resolve()
        assert album_dir.is_relative_to(_library(tmp_path).resolve()), (album, album_dir)
    assert not (tmp_path / "escape").exists() and not Path("/tmp/absolute").exists()


# ---------------------------------------------------------------------------------------------- #
def test_upload_same_filename_twice_never_overwrites(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app)
    r1 = _files(client, [("dup.jpg", jpeg_bytes((16, 48, 80)), "image/jpeg")], album_name="dups")
    r2 = _files(client, [("dup.jpg", jpeg_bytes((200, 16, 48)), "image/jpeg")], album_name="dups")
    assert r1.status_code == 200 and r2.status_code == 200, (r1.text, r2.text)
    import hashlib

    digests = sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(r2.json()["album_dir"]).iterdir())
    assert len(digests) == 2 and len(set(digests)) == 2, "second upload overwrote or collided with the first"


# ---------------------------------------------------------------------------------------------- #
def test_upload_many_files_in_one_request(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app)
    specs = [(f"IMG_{i:04d}.jpg", jpeg_bytes((16 + 32 * (i % 7), 16, 48)), "image/jpeg") for i in range(150)]
    r = _files(client, specs, album_name="bulk")
    assert r.status_code == 200 and r.json()["saved_files"] == 150, r.text[:200]


# ---------------------------------------------------------------------------------------------- #
def test_upload_mid_batch_disk_full_yields_clean_error_and_consistent_state(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app, raise_server_exceptions=False)
    _files(client, [("warm.jpg", jpeg_bytes((16, 48, 80)), "image/jpeg")], album_name="warm")  # make dirs exist

    real_write = Path.write_bytes
    calls = {"n": 0}

    def failing_write(self: Path, data: bytes) -> int:
        if self.suffix.lower() in (".jpg", ".heic") and self.parent.name == "fill":
            calls["n"] += 1
            if calls["n"] >= 3:
                raise OSError(28, "No space left on device")
        return real_write(self, data)

    Path.write_bytes = failing_write  # type: ignore[assignment]
    try:
        specs = [(f"IMG_{i:02d}.jpg", jpeg_bytes((16, 48, 80)), "image/jpeg") for i in range(6)]
        r = _files(client, specs, album_name="fill")
    finally:
        Path.write_bytes = real_write  # type: ignore[assignment]

    print(f"\n[disk-full] HTTP {r.status_code}, files left on disk={saved_on_disk}, response body={body}")
    assert r.status_code < 500 or (r.headers.get("content-type", "").startswith("application/json")), \
        f"disk-full surfaced as an unhandled exception (HTTP {r.status_code}, body={r.text[:120]!r})"
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    saved_on_disk = len(list((_library(tmp_path) / "fill").iterdir()))
    assert body.get("saved_files", 0) == saved_on_disk, ("response does not reflect what was actually written", body, saved_on_disk)


# ---------------------------------------------------------------------------------------------- #
def test_upload_disabled_for_normal_user_but_allowed_for_admin(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path, allow_user_upload=False)
    client = _client(app)
    r = _files(client, [("a.jpg", jpeg_bytes((16, 48, 80)), "image/jpeg")], album_name="nope")
    assert r.status_code == 403, (r.status_code, r.text)

    admin = TestClient(app)
    ra = admin.post("/api/v1/auth/login", json={"username": "rootadmin", "password": "pw-audit-123"})
    assert ra.status_code == 200, ra.text
    r2 = _files(admin, [("a.jpg", jpeg_bytes((16, 48, 80)), "image/jpeg")], album_name="adminup")
    assert r2.status_code == 200, (r2.status_code, r2.text[:200])


# ---------------------------------------------------------------------------------------------- #
def test_upload_live_photo_companion_keeps_matching_stem(tmp_path: Path) -> None:
    app = build_multiuser_app(tmp_path)
    client = _client(app)
    r = _files(
        client,
        [("IMG_0001.HEIC", b"\x00\x00\x00\x18ftypheic" + b"\x00" * 512, "image/heic"),
         ("IMG_0001.MOV", b"\x00" * 4096, "video/quicktime"),
         ("standalone_clip.MOV", b"\x00" * 4096, "video/quicktime")],
        album_name="live",
    )
    assert r.status_code == 200, r.text
    names = sorted(p.name for p in Path(r.json()["album_dir"]).iterdir())
    assert [n.lower() for n in names] == ["img_0001.heic", "img_0001.mov", "standalone_clip.mov"], names
