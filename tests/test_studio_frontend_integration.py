"""End-to-end tests for merged LFM3 Photo Studio frontend & Studio API integration."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import create_app
from src.core.config import load_config
from tests.test_api_and_hotswap import (
    DummyFaceProvider,
    DummyTextProvider,
    ScriptedEmbeddingProvider,
)


def test_merged_studio_ui_and_full_workflow(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "studio.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "thumbs")
    cfg.models["runtime"]["models_dir"] = str(tmp_path / "models")
    cfg.models["active_models"]["embedding"] = "mock_siglip_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_siglip_8d"] = {"type": "siglip2"}
    cfg.ensure_dirs()

    app = create_app(cfg)
    reg = app.state.registry
    reg._embedding_providers["mock_siglip_8d"] = ScriptedEmbeddingProvider(
        "mock_siglip_8d", 8, {"scenic landscape": 4.4, "blue sky": 4.1}
    )
    reg._face_providers["dummy_face"] = DummyFaceProvider("dummy_face")
    reg._text_providers["dummy_text"] = DummyTextProvider("dummy_text")

    client = TestClient(app)

    # 1. Verify merged frontend static assets serve cleanly from FastAPI
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "NAS Photo Studio" in r_index.text
    assert "glass-panel-3d" in r_index.text
    assert "brand-logo-img" in r_index.text
    assert "/assets/app-icon-192.png" in r_index.text
    assert client.get("/css/style.css").status_code == 200
    assert client.get("/js/icons.js").status_code == 200
    assert client.get("/js/app.js").status_code == 200
    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/assets/app-icon.png").status_code == 200
    assert client.get("/assets/app-icon-192.png").status_code == 200
    assert client.get("/assets/favicon-32x32.png").status_code == 200
    assert client.get("/assets/apple-touch-icon.png").status_code == 200
    assert client.get("/assets/site.webmanifest").status_code == 200

    # 2. Verify filesystem browser endpoint
    album_dir = tmp_path / "my_album"
    album_dir.mkdir()
    Image.new("RGB", (1280, 960), (70, 150, 230)).save(album_dir / "IMG_1001.JPG")
    # Companion Apple Live Photo .MOV clip (>= 1024 bytes)
    (album_dir / "IMG_1001.MOV").write_bytes(b"\x00" * 2048)
    Image.new("RGB", (900, 1200), (90, 180, 100)).save(album_dir / "IMG_1002.JPG")

    r_fs = client.get(f"/api/v1/studio/fs/browse?path={tmp_path}")
    assert r_fs.status_code == 200
    assert any(d["name"] == "my_album" for d in r_fs.json()["dirs"])

    # 3. Mount folder WITHOUT auto-scanning (default auto_scan=False):
    #    All photos must immediately appear and be viewable (thumbnail, 1280px preview, Live video) BEFORE any AI scan!
    r_add = client.post(
        "/api/v1/studio/folders",
        json={"path": str(album_dir)},
    )
    assert r_add.status_code == 200
    add_payload = r_add.json()
    assert add_payload["ok"] is True
    assert add_payload["auto_scan"] is False
    assert add_payload["status"] == "mounted"
    fid = add_payload["folder"]["id"]

    boot_pre = client.get("/api/v1/studio/bootstrap").json()
    assert boot_pre["stats"]["total_photos"] == 2
    assert boot_pre["stats"]["unscanned_count"] == 2
    assert boot_pre["folders"][0]["analyzed_count"] == 0
    assert boot_pre["folders"][0]["unscanned_count"] == 2

    unscanned_items = client.get("/api/v1/studio/photos").json()["items"]
    assert len(unscanned_items) == 2
    unscanned_live = next(it for it in unscanned_items if it["is_live"])
    # On-demand lazy thumbnail, 1280px preview, and Live video MUST serve 200 OK even before scanning!
    assert client.get(f"/api/v1/photos/{unscanned_live['id']}/thumbnail").status_code == 200
    assert client.get(f"/api/v1/photos/{unscanned_live['id']}/preview").status_code == 200
    assert client.get(f"/api/v1/photos/{unscanned_live['id']}/live").status_code == 200

    # Now user explicitly triggers AI scan & classification on the folder
    r_scan = client.post(f"/api/v1/studio/folders/{fid}/scan?run_async=false")
    assert r_scan.status_code == 200
    assert r_scan.json()["status"] == "completed"

    # 4. Bootstrap returns dynamic categories (including 美食/饮品), folder counts, and Live Photo count
    r_boot = client.get("/api/v1/studio/bootstrap")
    assert r_boot.status_code == 200
    boot = r_boot.json()
    assert len(boot["categories"]) == len(cfg.taxonomy["categories"])
    assert "美食/饮品" in boot["categories"]
    assert boot["stats"]["total_photos"] == 2
    assert boot["stats"]["live_count"] == 1
    assert len(boot["folders"]) == 1
    assert boot["folders"][0]["photo_count"] == 2

    # 5. Query Studio photos (multi-tag intersection, Live Photo filter, and Semantic Search)
    r_live = client.get("/api/v1/studio/photos?format_group=live")
    assert r_live.status_code == 200
    assert r_live.json()["total"] == 1
    live_item = r_live.json()["items"][0]
    live_pid = live_item["id"]
    assert live_item["is_live"] is True

    # Media endpoints: thumbnail, 1280px preview, and Live Photo video stream
    assert client.get(f"/api/v1/photos/{live_pid}/thumbnail").status_code == 200
    assert client.get(f"/api/v1/photos/{live_pid}/preview").status_code == 200
    assert client.get(f"/api/v1/photos/{live_pid}/live").status_code == 200

    r_multi = client.get("/api/v1/studio/photos?tags=风景,天空&match=all")
    assert r_multi.status_code == 200
    assert r_multi.json()["total"] == 2

    r_sem = client.get("/api/v1/studio/photos?q=blue+sky+lake&search_mode=semantic")
    assert r_sem.status_code == 200
    assert r_sem.json()["total"] == 2
    assert r_sem.json()["items"][0]["similarity"] is not None

    # 6. Batch positive/negative tag lock & single unlock
    r_batch = client.post(
        "/api/v1/studio/photos/tags/batch",
        json={"photo_ids": [live_pid], "tag": "旅游照片", "state": "active"},
    )
    assert r_batch.status_code == 200
    r_rej = client.post(
        "/api/v1/studio/photos/tags/batch",
        json={"photo_ids": [live_pid], "tag": "天空", "state": "rejected"},
    )
    assert r_rej.status_code == 200

    detail = client.get(f"/api/v1/photos/{live_pid}").json()
    active_names = {t["tag"] for t in detail["tags"]}
    rejected_names = {t["tag"] for t in detail["rejected_overrides"]}
    assert "旅游照片" in active_names
    assert "天空" not in active_names
    assert "天空" in rejected_names

    # Unlock '天空' back to auto
    r_unlock = client.patch(
        f"/api/v1/photos/{live_pid}/tags",
        json={"updates": [{"tag": "天空", "state": "auto"}]},
    )
    assert r_unlock.status_code == 200
    assert "天空" in {t["tag"] for t in r_unlock.json()["active_tags"]}

    # 7. Person clustering CRUD (assign, rename, merge, co-appearance filter)
    av_file = tmp_path / "thumbs" / "av1.webp"
    Image.new("RGB", (160, 160), (200, 160, 140)).save(av_file, format="WEBP")
    emb_a = [1.0] + [0.0] * 127
    emb_b = [0.0, 1.0] + [0.0] * 126
    app.state.db.assign_photo_faces_and_cluster(
        live_pid,
        [
            {"norm_bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.92, "avatar_path": str(av_file), "embedding": emb_a},
            {"norm_bbox": [0.5, 0.1, 0.2, 0.2], "score": 0.89, "avatar_path": str(av_file), "embedding": emb_b},
        ],
    )
    persons = client.get("/api/v1/studio/persons").json()["persons"]
    assert len(persons) == 2
    p1_id, p2_id = persons[0]["id"], persons[1]["id"]

    # Co-appearance filter (both person 1 and person 2 in the same photo)
    r_co = client.get(f"/api/v1/studio/photos?person_ids={p1_id},{p2_id}")
    assert r_co.json()["total"] == 1

    assert client.post(f"/api/v1/studio/persons/{p1_id}/rename", json={"name": "小明"}).status_code == 200
    assert (
        client.post("/api/v1/studio/persons/merge", json={"target_id": p1_id, "source_ids": [p2_id]}).status_code
        == 200
    )
    persons_after = client.get("/api/v1/studio/persons").json()["persons"]
    assert len(persons_after) == 1
    assert persons_after[0]["name"] == "小明"

    # 8. Non-destructive safe Trash & Restore (NAS files untouched on disk!)
    assert client.post("/api/v1/studio/photos/trash", json={"photo_ids": [live_pid]}).status_code == 200
    assert (album_dir / "IMG_1001.JPG").is_file()  # Original file 100% untouched!
    assert client.get("/api/v1/studio/photos?trashed=false").json()["total"] == 1
    assert client.get("/api/v1/studio/photos?trashed=true").json()["total"] == 1

    assert client.post("/api/v1/studio/photos/restore", json={"photo_ids": [live_pid]}).status_code == 200
    assert client.get("/api/v1/studio/photos?trashed=false").json()["total"] == 2

    # 9. Strict Two-Stage Recycle Bin Disk Deletion:
    #    - Non-trashed photos MUST NOT be deleted from disk even if delete_disk=True is called
    #    - Photos sitting in Recycle Bin without manual secondary deletion stay 100% untouched on disk
    #    - Only photos ALREADY in Recycle Bin and manually deleted a second time are deleted from disk
    all_now = {it["file_name"]: it["id"] for it in client.get("/api/v1/studio/photos?trashed=false").json()["items"]}
    other_pid = all_now["IMG_1002.JPG"]

    r_guard = client.post("/api/v1/studio/photos/remove", json={"photo_ids": [other_pid], "delete_disk": True}).json()
    assert r_guard["skipped_not_in_trash"] == 1
    assert r_guard["deleted_disk_files"] == 0
    assert (album_dir / "IMG_1002.JPG").is_file()

    # Move both IMG_1001 (Live Photo) and IMG_1002 into Recycle Bin -> neither is deleted on disk yet
    assert client.post("/api/v1/studio/photos/trash", json={"photo_ids": [live_pid, other_pid]}).status_code == 200
    assert (album_dir / "IMG_1001.JPG").is_file() and (album_dir / "IMG_1001.MOV").is_file()
    assert (album_dir / "IMG_1002.JPG").is_file()

    # User manually deletes ONLY IMG_1001 inside Recycle Bin -> IMG_1001 & .MOV deleted on disk; IMG_1002 stays untouched!
    r_purge_one = client.post(
        "/api/v1/studio/photos/remove",
        json={"photo_ids": [live_pid], "delete_disk": True},
    ).json()
    assert r_purge_one["deleted_disk_files"] == 2  # JPG + companion Live MOV
    assert r_purge_one["freed_bytes"] > 2048
    assert not (album_dir / "IMG_1001.JPG").exists()
    assert not (album_dir / "IMG_1001.MOV").exists()
    assert (album_dir / "IMG_1002.JPG").is_file()
    assert client.get("/api/v1/studio/photos?trashed=true").json()["total"] == 1


def test_location_clustering_and_studio_location_albums(tmp_path: Path) -> None:
    from src.core.location_cluster import resolve_gps_to_place
    from src.core.trip_cluster import compute_homes_and_trips

    # 1. Verify offline reverse geocoder directly (100% offline Chinese & global gazetteer)
    sh = resolve_gps_to_place(31.2304, 121.4737)
    sy = resolve_gps_to_place(18.2528, 109.5119)
    tk = resolve_gps_to_place(35.6762, 139.6503)
    assert sh["name"] == "上海" and sh["region"] == "上海"
    assert sy["name"] == "三亚" and sy["region"] == "海南"
    assert tk["name"] == "东京" and tk["region"] == "日本"

    # 2. Spin up Studio app and scan 3 folders:
    #    - daily_album: 4 resident Shanghai GPS photos across 16 days + 1 unlocated screenshot
    #    - sanya_trip: 2 Sanya GPS photos + 1 non-GPS DSLR photo in the same trip + 1 mobile screenshot during trip
    #    - 2026_杭州旅行: 1 non-GPS scenic photo matched via folder place hint
    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "loc_studio.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "thumbs")
    cfg.models["runtime"]["models_dir"] = str(tmp_path / "models")
    cfg.models["active_models"]["embedding"] = "mock_siglip_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_siglip_8d"] = {"type": "siglip2"}
    cfg.ensure_dirs()

    app = create_app(cfg)
    reg = app.state.registry
    reg._embedding_providers["mock_siglip_8d"] = ScriptedEmbeddingProvider(
        "mock_siglip_8d", 8, {"scenic landscape": 4.3}
    )
    reg._face_providers["dummy_face"] = DummyFaceProvider("dummy_face")
    reg._text_providers["dummy_text"] = DummyTextProvider("dummy_text")
    client = TestClient(app)
    db = app.state.db

    daily_dir = tmp_path / "daily_album"
    sanya_dir = tmp_path / "trip_raw"
    hangzhou_dir = tmp_path / "2026_杭州旅行"
    for d in (daily_dir, sanya_dir, hangzhou_dir):
        d.mkdir()

    # Create distinct images (unique RGB so blake3 hashes differ)
    for idx in range(4):
        Image.new("RGB", (1000, 800), (30 + idx * 15, 110, 200)).save(daily_dir / f"sh_{idx}.jpg")

    Image.new("RGB", (1200, 900), (20, 180, 220)).save(sanya_dir / "sy_gps_1.jpg")
    Image.new("RGB", (1200, 900), (25, 185, 225)).save(sanya_dir / "sy_gps_2.jpg")
    Image.new("RGB", (1200, 900), (40, 160, 210)).save(sanya_dir / "sy_dslr_nogps.jpg")
    Image.new("RGB", (1170, 2532), (245, 245, 245)).save(sanya_dir / "sy_phone_screen.png")
    Image.new("RGB", (1200, 800), (60, 170, 120)).save(hangzhou_dir / "westlake.jpg")

    for d in (daily_dir, sanya_dir, hangzhou_dir):
        assert client.post("/api/v1/studio/folders", json={"path": str(d), "auto_scan": True, "run_async": False}).status_code == 200

    # Map filename -> photo_id
    all_items = client.get("/api/v1/studio/photos").json()["items"]
    by_name = {it["file_name"]: it["id"] for it in all_items}
    assert len(by_name) == 9

    # Inject realistic EXIF timestamps & GPS coordinates for home + Sanya trip session
    sh_dates = [
        "2026-05-01T10:00:00",
        "2026-05-05T12:00:00",
        "2026-05-11T15:00:00",
        "2026-05-18T18:00:00",
    ]
    with db.transaction() as conn:
        for idx, dt_str in enumerate(sh_dates):
            conn.execute(
                "UPDATE photos SET taken_at = ?, gps_lat = ?, gps_lon = ?, has_camera_exif = 1, "
                "exif_json = '{\"time_source\": \"exif\"}' WHERE photo_id = ?",
                (dt_str, 31.2304, 121.4737, by_name[f"sh_{idx}.jpg"]),
            )
        conn.execute(
            "UPDATE photos SET taken_at = '2026-06-10T10:00:00', gps_lat = 18.2528, gps_lon = 109.5119, "
            "has_camera_exif = 1, exif_json = '{\"time_source\": \"exif\"}' WHERE photo_id = ?",
            (by_name["sy_gps_1.jpg"],),
        )
        conn.execute(
            "UPDATE photos SET taken_at = '2026-06-10T15:00:00', gps_lat = 18.2550, gps_lon = 109.5150, "
            "has_camera_exif = 1, exif_json = '{\"time_source\": \"exif\"}' WHERE photo_id = ?",
            (by_name["sy_gps_2.jpg"],),
        )
        # Non-GPS DSLR photo taken right in the middle of the Sanya trip
        conn.execute(
            "UPDATE photos SET taken_at = '2026-06-10T12:15:00', gps_lat = NULL, gps_lon = NULL, "
            "has_camera_exif = 1, exif_json = '{\"time_source\": \"exif\"}' WHERE photo_id = ?",
            (by_name["sy_dslr_nogps.jpg"],),
        )
        # Mobile screenshot taken during the Sanya trip (must NOT pollute Sanya location album!)
        conn.execute(
            "UPDATE photos SET taken_at = '2026-06-10T12:30:00', gps_lat = NULL, gps_lon = NULL, has_camera_exif = 0 WHERE photo_id = ?",
            (by_name["sy_phone_screen.png"],),
        )
        conn.execute(
            "UPDATE photos SET taken_at = '2026-07-02T16:00:00', gps_lat = NULL, gps_lon = NULL, "
            "has_camera_exif = 1, exif_json = '{\"time_source\": \"exif\"}' WHERE photo_id = ?",
            (by_name["westlake.jpg"],),
        )

    # Mark sy_phone_screen.png as '是否手机截图'
    assert (
        client.post(
            "/api/v1/studio/photos/tags/batch",
            json={"photo_ids": [by_name["sy_phone_screen.png"]], "tag": "是否手机截图", "state": "active"},
        ).status_code
        == 200
    )

    # Recompute trips + re-fuse tags & locations via 0-GPU admin/refuse endpoint
    r_refuse = client.post("/api/v1/admin/refuse")
    assert r_refuse.status_code == 200

    # 3. Verify Bootstrap & Locations summary
    boot = client.get("/api/v1/studio/bootstrap").json()
    locs = {loc["name"]: loc for loc in boot["locations"]}
    assert set(locs.keys()) == {"上海", "三亚", "杭州"}

    # Shanghai: 4 photos, automatically detected as resident home
    assert locs["上海"]["photo_count"] == 4
    assert locs["上海"]["is_home"] is True

    # Sanya: 3 photos (2 GPS + 1 trip-inherited DSLR; mobile screenshot excluded!)
    assert locs["三亚"]["photo_count"] == 3
    assert locs["三亚"]["is_home"] is False
    assert locs["三亚"]["region"] == "海南"

    # Hangzhou: 1 photo resolved from folder name '2026_杭州旅行'
    assert locs["杭州"]["photo_count"] == 1
    assert boot["stats"]["located_count"] == 8
    assert boot["stats"]["unlocated_count"] == 1

    # 4. Verify filtering by location_id, unlocated=true, and keyword search by place name
    sanya_photos = client.get(f"/api/v1/studio/photos?location_id={locs['三亚']['id']}").json()
    assert sanya_photos["total"] == 3
    sanya_ids = {it["id"] for it in sanya_photos["items"]}
    assert by_name["sy_dslr_nogps.jpg"] in sanya_ids
    assert by_name["sy_phone_screen.png"] not in sanya_ids

    dslr_detail = client.get(f"/api/v1/photos/{by_name['sy_dslr_nogps.jpg']}").json()
    assert dslr_detail["location"]["name"] == "三亚"
    assert dslr_detail["location"]["source"] == "trip_inherit"

    unlocated_photos = client.get("/api/v1/studio/photos?unlocated=true").json()
    assert unlocated_photos["total"] == 1
    assert unlocated_photos["items"][0]["id"] == by_name["sy_phone_screen.png"]

    kw_sanya = client.get("/api/v1/studio/photos?q=三亚&search_mode=keyword").json()
    assert kw_sanya["total"] == 3

    # 5. Verify location rename, manual photo location override (survives refuse!), unlock, and merge
    sanya_id = locs["三亚"]["id"]
    hangzhou_id = locs["杭州"]["id"]
    assert (
        client.post(f"/api/v1/studio/locations/{sanya_id}/rename", json={"name": "三亚·亚龙湾"}).status_code == 200
    )

    # Manually assign westlake.jpg to '杭州·西湖' and verify it survives admin/refuse
    assert (
        client.post(
            "/api/v1/studio/photos/location",
            json={"photo_ids": [by_name["westlake.jpg"]], "location_name": "杭州·西湖"},
        ).status_code
        == 200
    )
    assert client.post("/api/v1/admin/refuse").status_code == 200
    wl_detail = client.get(f"/api/v1/photos/{by_name['westlake.jpg']}").json()
    assert wl_detail["location"]["name"] == "杭州·西湖"
    assert wl_detail["location"]["is_user_override"] is True

    # Merge '杭州·西湖' into '上海' just to test merge endpoint, then unlock westlake.jpg back to auto ('杭州')
    locs_now = {loc["name"]: loc for loc in client.get("/api/v1/studio/locations").json()["locations"]}
    assert "三亚·亚龙湾" in locs_now
    assert (
        client.post(
            "/api/v1/studio/locations/merge",
            json={"target_id": locs_now["上海"]["id"], "source_ids": [locs_now["杭州·西湖"]["id"]]},
        ).status_code
        == 200
    )
    assert client.get(f"/api/v1/photos/{by_name['westlake.jpg']}").json()["location"]["name"] == "上海"

    # Unlock manual location override -> automatically restores back to '杭州' via folder hint!
    assert (
        client.post(
            "/api/v1/studio/photos/location",
            json={"photo_ids": [by_name["westlake.jpg"]], "location_name": ""},
        ).status_code
        == 200
    )
    wl_restored = client.get(f"/api/v1/photos/{by_name['westlake.jpg']}").json()
    assert wl_restored["location"]["name"] == "杭州"
    assert wl_restored["location"]["is_user_override"] is False


def test_immich_map_pinning_personal_probe_and_vlm_dual_system(tmp_path: Path) -> None:
    """Verify Immich map coordinate points & map-click pinning, Tier 2 online personal probe, and Tier 3 VLM dual-system toggle/selective rescue."""
    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "dual_studio.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "thumbs")
    cfg.models["runtime"]["models_dir"] = str(tmp_path / "models")
    cfg.models["active_models"]["embedding"] = "mock_siglip_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_siglip_8d"] = {"type": "siglip2"}
    cfg.ensure_dirs()
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)

    app = create_app(cfg)
    reg = app.state.registry
    # Return zero scores so photos start untagged (simulating hard edge-case photos for Tier 2 & Tier 3)
    reg._embedding_providers["mock_siglip_8d"] = ScriptedEmbeddingProvider("mock_siglip_8d", 8, {})
    reg._face_providers["dummy_face"] = DummyFaceProvider("dummy_face")
    reg._text_providers["dummy_text"] = DummyTextProvider("dummy_text")
    client = TestClient(app)

    assert client.get("/js/photo_map.js").status_code == 200

    # Verify local NVMe map tile cache endpoint serves cached PNG tiles instantaneously
    tile_cache_file = tmp_path / "map_tiles" / "gaode" / "4" / "13" / "6.img"
    tile_cache_file.parent.mkdir(parents=True, exist_ok=True)
    buf_tile = tmp_path / "sample_tile.png"
    Image.new("RGB", (256, 256), (180, 220, 245)).save(buf_tile, format="PNG")
    tile_cache_file.write_bytes(buf_tile.read_bytes())
    r_tile = client.get("/api/v1/studio/map/tiles/gaode/4/13/6")
    assert r_tile.status_code == 200
    assert r_tile.headers["content-type"] == "image/png"

    album_dir = tmp_path / "untagged_batch"
    album_dir.mkdir()
    Image.new("RGB", (800, 800), (210, 140, 80)).save(album_dir / "cocktail_1.jpg")
    Image.new("RGB", (800, 800), (215, 145, 85)).save(album_dir / "cocktail_2.jpg")
    Image.new("RGB", (800, 800), (60, 120, 190)).save(album_dir / "mystery_art.jpg")

    assert client.post("/api/v1/studio/folders", json={"path": str(album_dir), "auto_scan": True, "run_async": False}).status_code == 200
    items = client.get("/api/v1/studio/photos").json()["items"]
    by_name = {it["file_name"]: it["id"] for it in items}
    assert len(by_name) == 3

    # 1. Immich Map Points: initially 0 located points, 3 unlocated
    m0 = client.get("/api/v1/studio/map/points").json()
    assert m0["located_on_map"] == 0
    assert m0["unlocated_count"] == 3

    # Pin cocktail_1.jpg by city name "三亚" -> automatically resolves gazetteer center_lat/lon!
    r_pin_city = client.post(
        "/api/v1/studio/photos/location",
        json={"photo_ids": [by_name["cocktail_1.jpg"]], "location_name": "三亚"},
    )
    assert r_pin_city.status_code == 200
    assert r_pin_city.json()["center_lat"] is not None

    # Pin cocktail_2.jpg by direct map click coordinate (Tokyo 35.6762, 139.6503) -> offline reverse geocodes to "东京"!
    r_pin_click = client.post(
        "/api/v1/studio/photos/location",
        json={"photo_ids": [by_name["cocktail_2.jpg"]], "location_name": "", "lat": 35.6762, "lon": 139.6503},
    )
    assert r_pin_click.status_code == 200
    assert r_pin_click.json()["location_name"] == "东京"

    m1 = client.get("/api/v1/studio/map/points").json()
    assert m1["located_on_map"] == 2
    assert m1["unlocated_count"] == 1
    assert {pt["location_name"] for pt in m1["points"]} == {"三亚", "东京"}

    # 2. Tier 2 Online Personal Self-Learning Probe: locking a tag trains prototype & logistic head automatically
    r_lock = client.post(
        "/api/v1/studio/photos/tags/batch",
        json={"photo_ids": [by_name["cocktail_1.jpg"]], "tag": "美食/饮品", "state": "active"},
    )
    assert r_lock.status_code == 200
    probe_info = r_lock.json()["personal_probe"]
    assert probe_info["available"] is True
    assert "美食/饮品" in probe_info["trained_categories"]

    # 3. Tier 3 Fast/Slow Dual-System VLM: off by default, blocks unprompted analyze, supports selective untagged/selected rescue & memory release
    verifier = reg.get_verifier_provider()
    verifier.set_dual_system_mode(enabled=False, auto_fallback_untagged=False)
    st0 = client.get("/api/v1/studio/vlm/status").json()
    assert st0["vlm"]["enabled"] is False

    # When disabled, calling /api/v1/studio/vlm/analyze must return 400
    assert client.post("/api/v1/studio/vlm/analyze", json={"scope": "untagged", "run_async": False}).status_code == 400

    # Mock ensure_loaded, release_memory, and classify_photo_9cat to avoid spawning 2B LLM during unit test
    released_calls = []
    analyzed_pids = []

    def fake_ensure_loaded(wait_ready_sec: float = 5.0) -> dict:
        return {"state": "ready", "enabled": True}

    def fake_release_memory() -> dict:
        released_calls.append(True)
        return {"enabled": False, "state": "stopped", "released_processes": 1}

    def fake_classify_9cat(image, context_hints=None, force_on_demand: bool = False) -> dict:
        analyzed_pids.append(True)
        return {"tags": ["旅游照片"], "reason": "mock_vlm_landmark", "confidence": 0.91}

    verifier.ensure_loaded = fake_ensure_loaded  # type: ignore[method-assign]
    verifier.release_memory = fake_release_memory  # type: ignore[method-assign]
    verifier.classify_photo_9cat = fake_classify_9cat  # type: ignore[method-assign]

    # Enable VLM Dual-System from Web API
    r_on = client.post("/api/v1/studio/vlm/toggle", json={"enabled": True, "auto_fallback_untagged": False})
    assert r_on.status_code == 200
    assert r_on.json()["vlm"]["enabled"] is True

    # Run selective VLM ONLY on untagged photos (cocktail_1.jpg is already tagged '美食/饮品', so only 2 untagged photos should enter VLM!)
    r_vlm_untagged = client.post(
        "/api/v1/studio/vlm/analyze",
        json={"scope": "untagged", "run_async": False},
    )
    assert r_vlm_untagged.status_code == 200
    summary = r_vlm_untagged.json()["summary"]
    assert summary["processed"] == 2
    assert summary["rescued"] == 2

    mystery_detail = client.get(f"/api/v1/photos/{by_name['mystery_art.jpg']}").json()
    assert "旅游照片" in {t["tag"] for t in mystery_detail["tags"]}

    # Disable VLM Dual-System from Web API -> must invoke release_memory()!
    r_off = client.post("/api/v1/studio/vlm/toggle", json={"enabled": False})
    assert r_off.status_code == 200
    assert r_off.json()["vlm"]["enabled"] is False
    assert len(released_calls) >= 1


def test_person_named_priority_and_duplicate_photo_three_strategies(tmp_path: Path) -> None:
    """Verify user-named persons sort ahead of unnamed high-count persons, and test all 3 duplicate resolution strategies."""
    import shutil

    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "dup_studio.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "thumbs")
    cfg.models["runtime"]["models_dir"] = str(tmp_path / "models")
    cfg.models["active_models"]["embedding"] = "mock_siglip_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_siglip_8d"] = {"type": "siglip2"}
    cfg.ensure_dirs()
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)

    app = create_app(cfg)
    reg = app.state.registry
    reg._embedding_providers["mock_siglip_8d"] = ScriptedEmbeddingProvider(
        "mock_siglip_8d", 8, {"scenic landscape": 4.2}
    )
    reg._face_providers["dummy_face"] = DummyFaceProvider("dummy_face")
    reg._text_providers["dummy_text"] = DummyTextProvider("dummy_text")
    client = TestClient(app)
    db = app.state.db

    album = tmp_path / "album_dups"
    backup = tmp_path / "album_backup"
    album.mkdir()
    backup.mkdir()

    # 1. Exact byte-for-byte duplicate file across two directories
    orig_exact = album / "IMG_EXACT.JPG"
    copy_exact = backup / "IMG_EXACT_COPY.JPG"
    Image.new("RGB", (1000, 800), (45, 130, 210)).save(orig_exact, quality=92)
    shutil.copy2(orig_exact, copy_exact)

    # 2. Visual near-identical duplicate pair (high-res 1600x1200 original vs compressed 800x600 copy)
    hi_vis = album / "LAKE_HIRES.JPG"
    lo_vis = album / "LAKE_WECHAT_SMALL.JPG"
    Image.new("RGB", (1600, 1200), (180, 95, 60)).save(hi_vis, quality=95)
    Image.new("RGB", (800, 600), (180, 95, 60)).save(lo_vis, quality=70)

    # 3. Distinct unrelated photo (different color & aspect ratio so not grouped with LAKE)
    other_p = album / "PORTRAIT_OTHER.JPG"
    Image.new("RGB", (600, 1200), (20, 220, 90)).save(other_p, quality=90)

    for d in (album, backup):
        assert client.post("/api/v1/studio/folders", json={"path": str(d), "auto_scan": True, "run_async": False}).status_code == 200

    photos = client.get("/api/v1/studio/photos").json()["items"]
    by_name = {p["file_name"]: p["id"] for p in photos}

    # --- Part A: Verify Person Ordering (Edited names FIRST, then unnamed sorted by photo_count DESC) ---
    av_file = tmp_path / "thumbs" / "av_test.webp"
    Image.new("RGB", (120, 120), (180, 150, 130)).save(av_file, format="WEBP")
    e_frequent_unnamed = [1.0] + [0.0] * 127
    e_single_named = [0.0, 1.0] + [0.0] * 126
    e_single_unnamed = [0.0, 0.0, 1.0] + [0.0] * 125

    # Assign e_frequent_unnamed to 3 photos, e_single_unnamed to 2 photos, e_single_named to only 1 photo
    all_pids = list(by_name.values())
    for pid in all_pids[:3]:
        db.assign_photo_faces_and_cluster(
            pid, [{"norm_bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.92, "avatar_path": str(av_file), "embedding": e_frequent_unnamed}]
        )
    db.assign_photo_faces_and_cluster(
        all_pids[0],
        [
            {"norm_bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.92, "avatar_path": str(av_file), "embedding": e_frequent_unnamed},
            {"norm_bbox": [0.4, 0.1, 0.2, 0.2], "score": 0.90, "avatar_path": str(av_file), "embedding": e_single_unnamed},
            {"norm_bbox": [0.7, 0.1, 0.2, 0.2], "score": 0.91, "avatar_path": str(av_file), "embedding": e_single_named},
        ],
    )
    db.assign_photo_faces_and_cluster(
        all_pids[1],
        [
            {"norm_bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.92, "avatar_path": str(av_file), "embedding": e_frequent_unnamed},
            {"norm_bbox": [0.4, 0.1, 0.2, 0.2], "score": 0.90, "avatar_path": str(av_file), "embedding": e_single_unnamed},
        ],
    )

    p_before = client.get("/api/v1/studio/persons").json()["persons"]
    assert [p["photo_count"] for p in p_before] == [3, 2, 1]
    rare_person_id = p_before[2]["id"]  # Only 1 photo!

    # User renames the 1-photo person to "妈妈" -> MUST jump to index 0 ahead of the 3-photo & 2-photo unnamed persons!
    assert client.post(f"/api/v1/studio/persons/{rare_person_id}/rename", json={"name": "妈妈"}).status_code == 200
    p_after = client.get("/api/v1/studio/persons").json()["persons"]
    assert p_after[0]["name"] == "妈妈" and p_after[0]["is_user_named"] is True and p_after[0]["photo_count"] == 1
    assert [p["photo_count"] for p in p_after[1:]] == [3, 2]
    assert all(p["is_user_named"] is False for p in p_after[1:])

    # --- Part B: Verify Duplicate Detection & 3 Merge/Delete Strategies ---
    # Give lo_vis a unique user tag ('美食/饮品') & location ('杭州') to prove metadata merges onto hi_vis!
    hi_pid = by_name["LAKE_HIRES.JPG"]
    lo_pid = by_name["LAKE_WECHAT_SMALL.JPG"]
    client.post("/api/v1/studio/photos/tags/batch", json={"photo_ids": [lo_pid], "tag": "美食/饮品", "state": "active"})
    client.post("/api/v1/studio/photos/location", json={"photo_ids": [lo_pid], "location_name": "杭州"})

    dup_rep = client.get("/api/v1/studio/duplicates?mode=strict").json()
    assert dup_rep["exact_groups"] == 1
    assert dup_rep["similar_groups"] == 1
    assert dup_rep["total_groups"] == 2

    exact_grp = next(g for g in dup_rep["groups"] if g["group_kind"] == "exact_files")
    sim_grp = next(g for g in dup_rep["groups"] if g["group_kind"] == "visual_similar")
    # Higher-resolution 1600x1200 image must be automatically recommended as primary keeper
    assert sim_grp["recommended_keep_key"] == f"photo:{hi_pid}"

    # Strategy 1: smart_merge_trash on visual_similar group -> merges tag & location onto hi_pid, moves lo_pid to trash, keeps file on disk
    r_s1 = client.post(
        "/api/v1/studio/duplicates/resolve",
        json={
            "strategy": "smart_merge_trash",
            "groups": [{"keep_key": f"photo:{hi_pid}", "drop_keys": [f"photo:{lo_pid}"]}],
        },
    )
    assert r_s1.status_code == 200
    assert r_s1.json()["trashed_photos"] == 1
    assert lo_vis.is_file()  # Disk file untouched!
    hi_detail = client.get(f"/api/v1/photos/{hi_pid}").json()
    assert "美食/饮品" in {t["tag"] for t in hi_detail["tags"]}
    assert hi_detail["location"]["name"] == "杭州"

    # Strategy 1A (Exact byte-identical group): smart_merge_trash MUST move the redundant exact copy INTO Recycle Bin!
    keep_ekey = exact_grp["items"][0]["item_key"]
    drop_ekey = exact_grp["items"][1]["item_key"]
    drop_ename = exact_grp["items"][1]["file_name"]
    keep_epid = exact_grp["items"][0]["photo_id"]
    r_s1_exact = client.post(
        "/api/v1/studio/duplicates/resolve",
        json={
            "strategy": "smart_merge_trash",
            "groups": [{"keep_key": keep_ekey, "drop_keys": [drop_ekey]}],
        },
    )
    assert r_s1_exact.status_code == 200
    assert r_s1_exact.json()["trashed_photos"] == 1
    assert orig_exact.is_file() and copy_exact.is_file()

    # The dropped exact file MUST be visible in Recycle Bin (`trashed=true`) with working thumbnail & preview!
    trash_after_exact = client.get("/api/v1/studio/photos?trashed=true").json()
    assert trash_after_exact["total"] == 2  # lo_vis + copy_exact!
    trashed_exact_item = next(it for it in trash_after_exact["items"] if it["file_name"] == drop_ename)
    assert client.get(f"/api/v1/photos/{trashed_exact_item['id']}/thumbnail").status_code == 200
    assert client.get(f"/api/v1/photos/{trashed_exact_item['id']}/preview").status_code == 200

    # Restoring the trashed exact duplicate from Recycle Bin MUST reunite it back into Duplicate Detection!
    assert client.post("/api/v1/studio/photos/restore", json={"photo_ids": [trashed_exact_item["id"]]}).status_code == 200
    dup_after_restore = client.get("/api/v1/studio/duplicates?mode=strict").json()
    assert dup_after_restore["exact_groups"] == 1

    # Strategy 2: unlink_library_only on exact_files group -> unlinks copy_exact persistently across rescan, AND supports restore-ignored!
    exact_grp2 = next(g for g in dup_after_restore["groups"] if g["group_kind"] == "exact_files")
    r_s2 = client.post(
        "/api/v1/studio/duplicates/resolve",
        json={
            "strategy": "unlink_library_only",
            "groups": [{"keep_key": exact_grp2["items"][0]["item_key"], "drop_keys": [exact_grp2["items"][1]["item_key"]]}],
        },
    )
    assert r_s2.status_code == 200
    assert orig_exact.is_file() and copy_exact.is_file()
    # Rescanning backup folder must NOT re-add the ignored duplicate file
    assert client.post("/api/v1/studio/folders", json={"path": str(backup), "auto_scan": True, "run_async": False}).status_code == 200
    rep_ignored = client.get("/api/v1/studio/duplicates?mode=strict").json()
    assert rep_ignored["total_groups"] == 0
    assert rep_ignored["ignored_files_count"] == 1

    # Closed-loop recovery for Mode 2 (`restore-ignored`) brings the hidden duplicate file right back!
    r_unignore = client.post("/api/v1/studio/duplicates/restore-ignored")
    assert r_unignore.status_code == 200
    assert r_unignore.json()["restored_files"] == 1
    rep_restored = client.get("/api/v1/studio/duplicates?mode=strict").json()
    assert rep_restored["exact_groups"] == 1
    assert rep_restored["ignored_files_count"] == 0

    # Move copy_exact to Recycle Bin via Mode 1, then permanently delete it from Recycle Bin:
    # MUST delete copy_exact from disk while preserving orig_exact AND orig_exact's shared NVMe thumbnail/preview cache!
    exact_grp3 = next(g for g in rep_restored["groups"] if g["group_kind"] == "exact_files")
    keep_item3 = next(it for it in exact_grp3["items"] if it["file_path"] == str(orig_exact))
    drop_item3 = next(it for it in exact_grp3["items"] if it["file_path"] == str(copy_exact))
    client.post(
        "/api/v1/studio/duplicates/resolve",
        json={"strategy": "smart_merge_trash", "groups": [{"keep_key": keep_item3["item_key"], "drop_keys": [drop_item3["item_key"]]}]},
    )
    trash_items3 = client.get("/api/v1/studio/photos?trashed=true").json()["items"]
    trashed_copy3 = next(it for it in trash_items3 if it["file_path"] == str(copy_exact))
    r_purge_copy = client.post("/api/v1/studio/photos/remove", json={"photo_ids": [trashed_copy3["id"]], "delete_disk": True})
    assert r_purge_copy.status_code == 200
    assert r_purge_copy.json()["deleted_disk_files"] == 1
    assert orig_exact.is_file() and not copy_exact.is_file()
    # Kept primary photo's shared NVMe cache MUST still serve 200 OK!
    assert client.get(f"/api/v1/photos/{keep_epid}/thumbnail").status_code == 200
    assert client.get(f"/api/v1/photos/{keep_epid}/preview").status_code == 200

    # Zero-scan exact duplicate detection: mounting an unscanned directory (`auto_scan=False`) with an exact copy catches it immediately!
    unscanned_dup_dir = tmp_path / "unscanned_dup_folder"
    unscanned_dup_dir.mkdir()
    shutil.copy2(orig_exact, unscanned_dup_dir / "UNSCANNED_COPY.JPG")
    assert client.post("/api/v1/studio/folders", json={"path": str(unscanned_dup_dir), "auto_scan": False}).status_code == 200
    rep_unscanned_dup = client.get("/api/v1/studio/duplicates?mode=exact").json()
    assert rep_unscanned_dup["exact_groups"] == 1

    # Strategy 3: Restore lo_pid from trash, then execute delete_disk_duplicates -> physically deletes lo_vis from disk while keeping hi_vis!
    client.post("/api/v1/studio/photos/restore", json={"photo_ids": [lo_pid]})
    assert client.get("/api/v1/studio/duplicates?mode=strict").json()["similar_groups"] == 1
    r_s3 = client.post(
        "/api/v1/studio/duplicates/resolve",
        json={
            "strategy": "delete_disk_duplicates",
            "groups": [{"keep_key": f"photo:{hi_pid}", "drop_keys": [f"photo:{lo_pid}"]}],
        },
    )
    assert r_s3.status_code == 200
    assert r_s3.json()["deleted_disk_files"] == 1
    assert r_s3.json()["freed_bytes"] > 0
    assert hi_vis.is_file() and not lo_vis.is_file()


def test_folder_scoped_manual_scan_cancel_and_remove_folder_cleanup(tmp_path: Path) -> None:
    """
    Verify:
    1. Adding multiple folders does NOT auto-scan, yet all photos are immediately viewable.
    2. Manually scanning Folder A ONLY scans Folder A (Folder B stays unscanned until user triggers it).
    3. Deleting a mounted folder cancels active jobs on that path and completely hides/purges its photos
       from all library views while preserving disk files untouched.
    """
    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "folder_lifecycle.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "thumbs")
    cfg.models["runtime"]["models_dir"] = str(tmp_path / "models")
    cfg.models["active_models"]["embedding"] = "mock_siglip_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_siglip_8d"] = {"type": "siglip2"}
    cfg.ensure_dirs()

    app = create_app(cfg)
    reg = app.state.registry
    reg._embedding_providers["mock_siglip_8d"] = ScriptedEmbeddingProvider(
        "mock_siglip_8d", 8, {"scenic landscape": 4.4}
    )
    reg._face_providers["dummy_face"] = DummyFaceProvider("dummy_face")
    reg._text_providers["dummy_text"] = DummyTextProvider("dummy_text")
    client = TestClient(app)
    db = app.state.db

    folder_a = tmp_path / "local_keep"
    folder_b = tmp_path / "nas_remove_me"
    folder_a.mkdir()
    folder_b.mkdir()

    for i in range(3):
        Image.new("RGB", (900, 700), (40 + i * 10, 140, 220)).save(folder_a / f"keep_{i}.jpg")
    for i in range(4):
        Image.new("RGB", (900, 700), (200, 80 + i * 10, 90)).save(folder_b / f"nas_{i}.jpg")

    ra = client.post("/api/v1/studio/folders", json={"path": str(folder_a)}).json()
    rb = client.post("/api/v1/studio/folders", json={"path": str(folder_b)}).json()
    fid_a, fid_b = ra["folder"]["id"], rb["folder"]["id"]

    # Both folders are immediately viewable (7 photos total, 0 scanned)
    boot0 = client.get("/api/v1/studio/bootstrap").json()
    assert boot0["stats"]["total_photos"] == 7
    assert boot0["stats"]["indexed_count"] == 0
    assert boot0["stats"]["unscanned_count"] == 7
    # Untagged tab only counts scanned-but-unclassified photos, not unscanned imports
    assert boot0["stats"]["untagged_count"] == 0

    # User manually triggers scan ONLY on folder_a -> folder_b must remain unscanned!
    assert client.post(f"/api/v1/studio/folders/{fid_a}/scan?run_async=false").status_code == 200
    boot1 = client.get("/api/v1/studio/bootstrap").json()
    f_map = {f["id"]: f for f in boot1["folders"]}
    assert f_map[fid_a]["analyzed_count"] == 3 and f_map[fid_a]["unscanned_count"] == 0
    assert f_map[fid_b]["analyzed_count"] == 0 and f_map[fid_b]["unscanned_count"] == 4

    # Simulate a running scan job on folder_b, then remove folder_b -> must cancel job AND purge folder_b's 4 photos from DB!
    db.create_job("scan_fake_running", "scan", target_path=str(folder_b.resolve()))
    r_del_b = client.delete(f"/api/v1/studio/folders/{fid_b}")
    assert r_del_b.status_code == 200
    del_data = r_del_b.json()
    assert "scan_fake_running" in del_data["cancelled_jobs"]
    assert db.get_job("scan_fake_running")["status"] == "cancelled"

    # Attempt to run scan_pass1 with require_mounted_folder=True on deleted folder_b -> must refuse/cancel immediately!
    res_cancelled = app.state.pipeline.run_scan_and_classify(
        str(folder_b), job_id="scan_after_rm", require_mounted_folder=True
    )
    assert res_cancelled["status"] == "cancelled"

    # Folder B's disk files remain 100% intact, while 0 photos from Folder B remain in any gallery view!
    assert all((folder_b / f"nas_{i}.jpg").is_file() for i in range(4))
    photos_after = client.get("/api/v1/studio/photos").json()
    assert photos_after["total"] == 3
    assert all(it["file_name"].startswith("keep_") for it in photos_after["items"])

    # Verify explicit /api/v1/studio/jobs/cancel endpoint as well
    db.create_job("scan_manual_stop", "scan", target_path=str(folder_a.resolve()))
    r_stop = client.post("/api/v1/studio/jobs/cancel", json={"job_id": "scan_manual_stop"})
    assert r_stop.status_code == 200
    assert "scan_manual_stop" in r_stop.json()["cancelled_jobs"]
    assert db.get_job("scan_manual_stop")["status"] == "cancelled"


def test_large_mixed_directory_progressive_mount_and_manual_cancel(tmp_path: Path) -> None:
    """
    Verify:
    1. Mixed directories containing videos, sidecars (.AAE/.XMP), archives (.ZIP), code/node_modules,
       and images skip non-image files & ignored directories cleanly while pairing Live Photo .MOV clips.
    2. Slow/huge directory loading returns non-blockingly (`status='discovering'`, `background=True`)
       within the sync time budget so the UI never hangs at '载入中…', and responds immediately to manual stop!
    """
    import time

    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "prog_mount.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "thumbs")
    cfg.models["runtime"]["models_dir"] = str(tmp_path / "models")
    cfg.models["active_models"]["embedding"] = "mock_siglip_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_siglip_8d"] = {"type": "siglip2"}
    cfg.ensure_dirs()

    app = create_app(cfg)
    client = TestClient(app)
    pipeline = app.state.pipeline
    db = app.state.db

    mixed_dir = tmp_path / "autoshow_mixed"
    mixed_dir.mkdir()
    (mixed_dir / "node_modules" / "pkg").mkdir(parents=True)
    Image.new("RGB", (200, 200), (255, 0, 0)).save(mixed_dir / "node_modules" / "pkg" / "ignored_icon.png")

    # 3 real photos (1 with companion Live .MOV) + dozens of non-image mixed files
    for i in range(3):
        Image.new("RGB", (800, 600), (50, 120 + i * 20, 200)).save(mixed_dir / f"IMG_{i:04d}.JPG")
    (mixed_dir / "IMG_0000.MOV").write_bytes(b"\x00" * 2048)  # Companion Live clip
    for ext in (".mp4", ".aae", ".xmp", ".json", ".zip", ".pdf", ".txt", ".py", ".onnx"):
        for k in range(5):
            (mixed_dir / f"extra_{k}{ext}").write_bytes(b"non-image-payload")

    r_browse = client.get(f"/api/v1/studio/fs/browse?path={mixed_dir}")
    assert r_browse.status_code == 200
    assert r_browse.json()["direct_images"] == 3
    assert all(d["name"] != "node_modules" for d in r_browse.json()["dirs"])

    r_mount = client.post("/api/v1/studio/folders", json={"path": str(mixed_dir), "auto_scan": False, "run_async": True})
    assert r_mount.status_code == 200
    assert r_mount.json()["discovery"]["discovered_files"] == 3
    assert r_mount.json()["discovery"]["live_paired"] == 1

    # Simulate a slow massive SMB share taking >1.5s to walk: mount_folder_progressive must return in ~0.06s
    # with background=True, and manual cancel must terminate the background worker immediately!
    slow_dir = tmp_path / "huge_slow_smb"
    slow_dir.mkdir()
    orig_discover = pipeline.scanner.fast_discover_folder

    def slow_simulated_discover(root_dir, should_cancel=None, on_batch=None, batch_size=250):
        for step in range(40):
            if should_cancel and should_cancel():
                from src.core.scanner import ScanCancelledError
                raise ScanCancelledError("User stopped slow directory load")
            time.sleep(0.05)
        return orig_discover(root_dir, should_cancel=should_cancel, on_batch=on_batch, batch_size=batch_size)

    pipeline.scanner.fast_discover_folder = slow_simulated_discover  # type: ignore[method-assign]
    t0 = time.monotonic()
    prog = pipeline.mount_folder_progressive(str(slow_dir), sync_budget_sec=0.08)
    elapsed = time.monotonic() - t0

    assert elapsed < 0.45
    assert prog["background"] is True
    assert prog["status"] == "discovering"
    jid = prog["job_id"]

    r_cancel = client.post("/api/v1/studio/jobs/cancel", json={"job_id": jid})
    assert r_cancel.status_code == 200
    assert jid in r_cancel.json()["cancelled_jobs"]

    # Wait briefly for daemon thread to observe cancellation and exit cleanly
    for _ in range(20):
        if db.get_job(jid)["status"] == "cancelled":
            break
        time.sleep(0.03)
    assert db.get_job(jid)["status"] == "cancelled"





