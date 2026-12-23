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
    assert client.get("/css/style.css").status_code == 200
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
