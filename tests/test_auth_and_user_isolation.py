"""End-to-end tests for multi-user authentication, account application/approval, password change,
3-channel forgot-password recovery, filesystem path sandboxing, and strict cross-user data/media/vector isolation."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import create_app
from src.core.config import load_config
from src.core.db import PhotoDatabase
from src.core.thumbnails import prepare_cached_images
from src.core.vector_store import VectorStore
from tests.test_api_and_hotswap import (
    DummyFaceProvider,
    DummyTextProvider,
    ScriptedEmbeddingProvider,
)


def _make_jpeg_bytes(color: tuple[int, int, int] = (70, 140, 220), size: tuple[int, int] = (640, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _build_multiuser_app(tmp_path: Path) -> FastAPI:
    cfg = load_config()
    cfg.models["runtime"]["data_dir"] = str(tmp_path / "data")
    cfg.models["runtime"]["db_path"] = str(tmp_path / "data" / "db" / "photos.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "data" / "db" / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "data" / "cache_work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "data" / "thumbs")
    cfg.models["runtime"]["models_dir"] = str(tmp_path / "data" / "models")
    cfg.models["auth"] = {
        "enabled": True,
        "force_enabled": True,
        "auth_db_path": str(tmp_path / "data" / "auth" / "auth.db"),
        "users_dir": str(tmp_path / "data" / "users"),
        "cookie_name": "nps_session",
        "session_ttl_days": 14,
        "registration_mode": "approval",
        "allow_user_upload": True,
    }
    cfg.models["active_models"]["embedding"] = "mock_siglip_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_siglip_8d"] = {"type": "siglip2"}
    cfg.ensure_dirs()

    app = create_app(cfg)
    reg = app.state.registry
    reg._embedding_providers["mock_siglip_8d"] = ScriptedEmbeddingProvider(
        "mock_siglip_8d", 8, {"scenic landscape": 4.3, "delicious food": 4.2}
    )
    reg._face_providers["dummy_face"] = DummyFaceProvider("dummy_face")
    reg._text_providers["dummy_text"] = DummyTextProvider("dummy_text")
    return app


def test_first_run_setup_and_legacy_library_migration(tmp_path: Path) -> None:
    # 1. Seed a pre-existing single-user library before enabling multi-user setup
    legacy_album = tmp_path / "legacy_photos"
    legacy_album.mkdir(parents=True)
    img_path = legacy_album / "legacy_01.jpg"
    img_path.write_bytes(_make_jpeg_bytes((80, 170, 230)))

    legacy_db_path = tmp_path / "data" / "db" / "photos.db"
    legacy_lancedb = tmp_path / "data" / "db" / "lancedb"
    legacy_thumbs = tmp_path / "data" / "thumbs"
    legacy_work = tmp_path / "data" / "cache_work"

    prep = prepare_cached_images(
        photo_id="aa112233445566778899",
        file_path=img_path,
        work_cache_dir=legacy_work,
        thumbs_dir=legacy_thumbs,
    )
    ldb = PhotoDatabase(legacy_db_path)
    ldb.add_or_get_folder(str(legacy_album), "legacy_photos")
    ldb.upsert_photo_and_file(
        photo_id="aa112233445566778899",
        file_path=str(img_path),
        file_size=img_path.stat().st_size,
        mtime=img_path.stat().st_mtime,
        folder_hint="legacy_photos",
        filename="legacy_01.jpg",
        width=prep.orig_width,
        height=prep.orig_height,
        mime_type=prep.mime_type,
        work_img_path=prep.work_img_path,
        thumb_path=prep.thumb_path,
    )
    ldb.apply_fused_tags(
        "aa112233445566778899",
        [{"tag": "风景", "confidence": 0.96, "source": "fusion"}],
        schema_version="2.1.0",
    )
    ldb.mark_photo_status("aa112233445566778899", "indexed")
    VectorStore(legacy_lancedb)

    app = _build_multiuser_app(tmp_path)
    anon = TestClient(app)

    # Unauthenticated access to studio API & media must return 401
    assert anon.get("/api/v1/studio/bootstrap").status_code == 401
    assert anon.get("/api/v1/studio/photos").status_code == 401
    assert anon.get("/media/thumbs/aa/aa112233445566778899_thumb.webp").status_code == 401

    # Frontend HTML & auth_ui.js static assets serve cleanly for login portal
    r_idx = anon.get("/")
    assert r_idx.status_code == 200
    assert "auth-portal" in r_idx.text
    assert anon.get("/js/auth_ui.js").status_code == 200

    st = anon.get("/api/v1/auth/status").json()
    assert st["auth_enabled"] is True
    assert st["setup_required"] is True
    assert st["authenticated"] is False

    # 2. Initialize super-admin -> seamlessly adopts legacy library!
    admin_client = TestClient(app)
    r_setup = admin_client.post(
        "/api/v1/auth/setup",
        json={
            "username": "AdminUser",
            "password": "AdminSecret123",
            "display_name": "系统管理员",
            "email": "admin@local.nas",
        },
    )
    assert r_setup.status_code == 200
    setup_data = r_setup.json()
    assert setup_data["user"]["username"] == "adminuser"
    assert setup_data["user"]["role"] == "admin"
    assert setup_data["recovery_key"].startswith("NASP-")
    assert setup_data["migration"]["migrated"] is True

    # Duplicate setup attempt must be blocked with 409
    assert (
        anon.post("/api/v1/auth/setup", json={"username": "hacker", "password": "Password123"}).status_code
        == 409
    )

    # Verify migrated photo, tag, and protected /media/thumbs URL work immediately for Admin
    boot = admin_client.get("/api/v1/studio/bootstrap").json()
    assert boot["stats"]["total_photos"] == 1
    assert boot["stats"]["categories"].get("风景") == 1
    items = admin_client.get("/api/v1/studio/photos").json()["items"]
    assert len(items) == 1
    assert admin_client.get(items[0]["thumbnail_url"]).status_code == 200
    assert admin_client.get(items[0]["preview_url"]).status_code == 200


def test_account_application_approval_invite_change_pw_and_forgot_pw(tmp_path: Path) -> None:
    app = _build_multiuser_app(tmp_path)
    admin_c = TestClient(app)
    admin_c.post("/api/v1/auth/setup", json={"username": "admin", "password": "AdminPass123"})

    # 1. Default 'approval' mode: Alice applies for an account
    alice_c = TestClient(app)
    r_reg = alice_c.post(
        "/api/v1/auth/register",
        json={
            "username": "alice",
            "password": "AliceInit123",
            "display_name": "Alice",
            "apply_note": "家庭相册备份",
        },
    )
    assert r_reg.status_code == 200
    reg_body = r_reg.json()
    assert reg_body["active_immediately"] is False
    assert reg_body["user"]["status"] == "pending"
    alice_rk_1 = reg_body["recovery_key"]
    assert alice_rk_1.startswith("NASP-")

    # Login before approval must return 403
    r_pre_login = alice_c.post("/api/v1/auth/login", json={"username": "alice", "password": "AliceInit123"})
    assert r_pre_login.status_code == 403

    # Admin sees pending account badge & approves Alice
    adm_users = admin_c.get("/api/v1/admin/users").json()
    assert adm_users["pending_counts"]["pending_accounts"] == 1
    alice_uid = next(u["user_id"] for u in adm_users["users"] if u["username"] == "alice")

    r_approve = admin_c.patch(f"/api/v1/admin/users/{alice_uid}", json={"status": "active"})
    assert r_approve.status_code == 200

    # Alice now logs in on two devices (alice_c and alice_device2)
    assert alice_c.post("/api/v1/auth/login", json={"username": "alice", "password": "AliceInit123"}).status_code == 200
    alice_device2 = TestClient(app)
    assert (
        alice_device2.post("/api/v1/auth/login", json={"username": "alice", "password": "AliceInit123"}).status_code
        == 200
    )
    assert len(alice_c.get("/api/v1/auth/sessions").json()["sessions"]) == 2

    # 2. Change Password: wrong old password fails; valid change keeps current device & kicks out device 2!
    assert (
        alice_c.post(
            "/api/v1/auth/password/change",
            json={"old_password": "WrongOldPassword", "new_password": "AliceNew456"},
        ).status_code
        == 400
    )
    r_chg = alice_c.post(
        "/api/v1/auth/password/change",
        json={"old_password": "AliceInit123", "new_password": "AliceNew456"},
    )
    assert r_chg.status_code == 200
    assert r_chg.json()["revoked_other_sessions"] == 1
    assert alice_c.get("/api/v1/auth/me").status_code == 200
    assert alice_device2.get("/api/v1/auth/me").status_code == 401

    # 3. Forgot Password Channel 1: Reset via offline Recovery Key (and rotate old key!)
    anon = TestClient(app)
    r_rk_reset = anon.post(
        "/api/v1/auth/forgot/recovery-key",
        json={
            "username": "alice",
            "recovery_key": alice_rk_1,
            "new_password": "AliceResetByRK789",
        },
    )
    assert r_rk_reset.status_code == 200
    alice_rk_2 = r_rk_reset.json()["new_recovery_key"]
    assert alice_rk_2 != alice_rk_1

    # Old recovery key cannot be reused (anti-replay), and previous session was revoked
    assert (
        anon.post(
            "/api/v1/auth/forgot/recovery-key",
            json={"username": "alice", "recovery_key": alice_rk_1, "new_password": "AnotherPass111"},
        ).status_code
        == 401
    )
    assert alice_c.get("/api/v1/auth/me").status_code == 401
    assert (
        alice_c.post("/api/v1/auth/login", json={"username": "alice", "password": "AliceResetByRK789"}).status_code
        == 200
    )

    # 4. Forgot Password Channel 2: Request Admin Reset -> Admin issues 15-min one-time 8-digit code -> User sets new password
    r_req_adm = anon.post(
        "/api/v1/auth/forgot/request-admin",
        json={"username": "alice", "request_note": "恢复密钥找不到了，帮我重置一下"},
    )
    assert r_req_adm.status_code == 200
    req_id = r_req_adm.json()["request_id"]

    r_issue = admin_c.post(f"/api/v1/admin/reset-requests/{req_id}/approve")
    assert r_issue.status_code == 200
    one_time_code = r_issue.json()["reset_code"]
    assert len(one_time_code) == 9 and "-" in one_time_code

    r_confirm = anon.post(
        "/api/v1/auth/forgot/confirm-code",
        json={"username": "alice", "reset_code": one_time_code, "new_password": "AliceFinalPass999"},
    )
    assert r_confirm.status_code == 200
    # One-time code cannot be reused
    assert (
        anon.post(
            "/api/v1/auth/forgot/confirm-code",
            json={"username": "alice", "reset_code": one_time_code, "new_password": "ReplayAttack111"},
        ).status_code
        == 400
    )
    assert (
        alice_c.post("/api/v1/auth/login", json={"username": "alice", "password": "AliceFinalPass999"}).status_code
        == 200
    )

    # 5. Invite Code immediate activation test
    admin_c.put("/api/v1/admin/auth-settings", json={"registration_mode": "invite_code"})
    inv_code = admin_c.post("/api/v1/admin/invites", json={"max_uses": 1, "note": "family"}).json()["invite"]["code"]

    bob_c = TestClient(app)
    assert (
        bob_c.post("/api/v1/auth/register", json={"username": "bob", "password": "BobPass123"}).status_code == 403
    )
    r_bob = bob_c.post(
        "/api/v1/auth/register",
        json={"username": "bob", "password": "BobPass123", "invite_code": inv_code},
    )
    assert r_bob.status_code == 200
    assert r_bob.json()["active_immediately"] is True
    assert bob_c.get("/api/v1/studio/bootstrap").status_code == 200


def test_strict_cross_user_data_media_vector_probe_and_sandbox_isolation(tmp_path: Path) -> None:
    app = _build_multiuser_app(tmp_path)
    admin_c = TestClient(app)
    admin_c.post("/api/v1/auth/setup", json={"username": "admin", "password": "AdminPass123"})
    admin_c.put("/api/v1/admin/auth-settings", json={"registration_mode": "open"})

    alice_c = TestClient(app)
    alice_reg = alice_c.post(
        "/api/v1/auth/register",
        json={"username": "alice", "password": "AlicePass123", "display_name": "Alice"},
    ).json()
    alice_uid = alice_reg["user"]["user_id"]

    bob_c = TestClient(app)
    bob_reg = bob_c.post(
        "/api/v1/auth/register",
        json={"username": "bob", "password": "BobPass123", "display_name": "Bob"},
    ).json()
    bob_uid = bob_reg["user"]["user_id"]

    # 1. Alice uploads 2 photos into her isolated private space & runs full scan
    r_up_a = alice_c.post(
        "/api/v1/studio/upload",
        files=[
            ("files", ("alice_beach.jpg", _make_jpeg_bytes((30, 140, 240)), "image/jpeg")),
            ("files", ("alice_dinner.jpg", _make_jpeg_bytes((220, 110, 50)), "image/jpeg")),
        ],
        data={"album_name": "三亚度假", "auto_scan": "false"},
    )
    assert r_up_a.status_code == 200
    alice_fid = r_up_a.json()["folder"]["id"]
    assert alice_c.post(f"/api/v1/studio/folders/{alice_fid}/scan?run_async=false").status_code == 200

    alice_photos = alice_c.get("/api/v1/studio/photos").json()["items"]
    assert len(alice_photos) == 2
    alice_pid = alice_photos[0]["id"]
    alice_thumb_url = alice_photos[0]["thumbnail_url"]
    alice_preview_url = alice_photos[0]["preview_url"]

    # Alice customizes location & manual tag override (training Alice's personal probe)
    assert (
        alice_c.post(
            "/api/v1/studio/photos/location",
            json={"photo_ids": [alice_pid], "location_name": "三亚", "lat": 18.2528, "lon": 109.5119},
        ).status_code
        == 200
    )
    assert (
        alice_c.patch(
            f"/api/v1/photos/{alice_pid}/tags",
            json={"updates": [{"tag": "美食/饮品", "state": "active"}]},
        ).status_code
        == 200
    )

    # 2. Bob uploads 1 completely different photo
    r_up_b = bob_c.post(
        "/api/v1/studio/upload",
        files=[("files", ("bob_cat.jpg", _make_jpeg_bytes((120, 120, 120)), "image/jpeg"))],
        data={"album_name": "我的猫咪", "auto_scan": "false"},
    )
    assert r_up_b.status_code == 200
    bob_fid = r_up_b.json()["folder"]["id"]
    assert bob_c.post(f"/api/v1/studio/folders/{bob_fid}/scan?run_async=false").status_code == 200

    # 3. Verify 100% Data, Metadata, Location, Personal Probe, and Semantic Vector Isolation
    bob_boot = bob_c.get("/api/v1/studio/bootstrap").json()
    assert bob_boot["stats"]["total_photos"] == 1
    assert bob_boot["locations"] == []
    assert bob_boot["personal_probe"]["total_overrides"] == 0

    bob_photos = bob_c.get("/api/v1/studio/photos").json()["items"]
    assert len(bob_photos) == 1
    assert bob_photos[0]["file_name"] == "bob_cat.jpg"
    bob_pid = bob_photos[0]["id"]
    assert bob_pid != alice_pid

    # Semantic search on Bob's account MUST NEVER return Alice's photo_ids
    bob_sem = bob_c.get("/api/v1/search?q=sanya+beach").json()
    assert all(r["photo_id"] != alice_pid for r in bob_sem["results"])
    bob_studio_sem = bob_c.get("/api/v1/studio/photos?q=beach&search_mode=semantic").json()
    assert all(it["id"] != alice_pid for it in bob_studio_sem["items"])

    # 4. Cross-User Media & Detail Access MUST return 404 (Zero leakage)
    assert alice_c.get(alice_thumb_url).status_code == 200
    assert alice_c.get(alice_preview_url).status_code == 200

    assert bob_c.get(f"/api/v1/photos/{alice_pid}").status_code == 404
    assert bob_c.get(f"/api/v1/photos/{alice_pid}/thumbnail").status_code == 404
    assert bob_c.get(f"/api/v1/photos/{alice_pid}/preview").status_code == 404
    assert bob_c.get(f"/api/v1/photos/{alice_pid}/original").status_code == 404
    assert bob_c.get(alice_thumb_url).status_code == 404
    assert bob_c.get(alice_preview_url).status_code == 404

    # 5. Filesystem Path Sandbox & Disk-Deletion Protection
    alice_lib_path = alice_c.get("/api/v1/auth/me").json()["private_library_path"]
    outside_dir = tmp_path / "secret_host_folder"
    outside_dir.mkdir()
    (outside_dir / "secret.jpg").write_bytes(_make_jpeg_bytes((10, 20, 30)))

    # Bob cannot browse or mount Alice's private folder or host secret folder
    assert bob_c.get(f"/api/v1/studio/fs/browse?path={alice_lib_path}").status_code == 403
    assert bob_c.get(f"/api/v1/studio/fs/browse?path={outside_dir}").status_code == 403
    assert bob_c.post("/api/v1/studio/folders", json={"path": alice_lib_path}).status_code == 403
    assert bob_c.post("/api/v1/studio/folders", json={"path": str(outside_dir)}).status_code == 403

    # Bob cannot call Admin RBAC routes
    assert bob_c.get("/api/v1/admin/users").status_code == 403
    assert (
        bob_c.post("/api/v1/admin/reindex", json={"target_embedding_model_id": "mock_siglip_8d"}).status_code
        == 403
    )
    assert bob_c.post("/api/v1/studio/vlm/toggle", json={"enabled": False}).status_code == 403

    # Admin explicitly grants Bob read-only access (can_delete_disk=False) to a shared NAS folder
    shared_nas = tmp_path / "shared_family_nas"
    shared_nas.mkdir()
    shared_file = shared_nas / "shared_01.jpg"
    shared_file.write_bytes(_make_jpeg_bytes((90, 190, 110)))

    assert (
        admin_c.patch(
            f"/api/v1/admin/users/{bob_uid}",
            json={"allowed_roots": [str(shared_nas)], "can_delete_disk": False},
        ).status_code
        == 200
    )
    assert bob_c.get(f"/api/v1/studio/fs/browse?path={shared_nas}").status_code == 200
    r_mount_shared = bob_c.post("/api/v1/studio/folders", json={"path": str(shared_nas)})
    assert r_mount_shared.status_code == 200

    all_bob_items = bob_c.get("/api/v1/studio/photos").json()["items"]
    shared_item = next(it for it in all_bob_items if it["file_name"] == "shared_01.jpg")

    # Move both shared NAS photo and Bob's own uploaded photo to Bob's Recycle Bin first
    assert (
        bob_c.post("/api/v1/studio/photos/trash", json={"photo_ids": [shared_item["id"], bob_pid]}).status_code
        == 200
    )

    # Bob attempting physical disk deletion on read-only shared NAS folder MUST be blocked (403) & preserve file!
    r_del_shared = bob_c.post(
        "/api/v1/studio/photos/remove",
        json={"photo_ids": [shared_item["id"]], "delete_disk": True},
    )
    assert r_del_shared.status_code == 403
    assert shared_file.is_file()

    # Meanwhile Bob CAN physically delete his own uploaded photo inside his private library/!
    r_del_own = bob_c.post(
        "/api/v1/studio/photos/remove",
        json={"photo_ids": [bob_pid], "delete_disk": True},
    )
    assert r_del_own.status_code == 200
    assert r_del_own.json()["deleted_disk_files"] == 1

    # Admin deletes Alice's user account -> Alice's session immediately invalidated & workspace cleaned
    assert (
        admin_c.delete(f"/api/v1/admin/users/{alice_uid}?delete_private_library=true").status_code == 200
    )
    assert alice_c.get("/api/v1/studio/bootstrap").status_code == 401
