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
    assert client.get("/css/style.css").status_code == 200
    assert client.get("/js/icons.js").status_code == 200
    assert client.get("/js/app.js").status_code == 200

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

    # 3. Mount & scan folder via Studio API
    r_add = client.post(
        "/api/v1/studio/folders",
        json={"path": str(album_dir), "run_async": False},
    )
    assert r_add.status_code == 200
    assert r_add.json()["ok"] is True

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
        assert client.post("/api/v1/studio/folders", json={"path": str(d), "run_async": False}).status_code == 200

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

