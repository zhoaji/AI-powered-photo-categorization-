"""Unit tests for Phase 1 & Phase 2 foundation: DB dedup, user negative lock, LanceDB isolation,
aspect-safe 1280px/long-screenshot preprocessing, @eaDir scanner, and multi-home trip clustering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.core.config import load_config
from src.core.db import PhotoDatabase
from src.core.exif_rules import evaluate_screenshot_metadata_prior
from src.core.scanner import NASScanner
from src.core.thumbnails import prepare_cached_images
from src.core.trip_cluster import compute_homes_and_trips
from src.core.vector_store import VectorStore


def test_db_dedup_and_user_negative_lock(tmp_path: Path) -> None:
    db = PhotoDatabase(tmp_path / "test.db")

    # 1. Insert same content hash under two NAS backup folders -> 1 photo record, 2 file records
    db.upsert_photo_and_file(
        photo_id="hash_flower_001",
        file_path="/nas/2025_raw/IMG_01.jpg",
        file_size=12345,
        mtime=1000.0,
        folder_hint="2025_raw",
        filename="IMG_01.jpg",
        width=4000,
        height=3000,
        mime_type="image/jpeg",
    )
    db.mark_photo_status("hash_flower_001", "indexed")

    already_indexed = db.upsert_photo_and_file(
        photo_id="hash_flower_001",
        file_path="/nas/2025_renamed/IMG_01.jpg",
        file_size=12345,
        mtime=1000.0,
        folder_hint="2025_renamed",
        filename="IMG_01.jpg",
    )
    assert already_indexed is True
    photo = db.get_photo("hash_flower_001")
    assert photo is not None
    assert len(photo["files"]) == 2

    # 2. Model signal isolation by model_id
    db.save_signal("hash_flower_001", "siglip_global", "siglip2_base_fp16", {"plant": 0.91})
    db.save_signal("hash_flower_001", "siglip_global", "siglip2_so400m_fp16", {"plant": 0.96})
    s_base = db.get_signals_for_photo("hash_flower_001", {"siglip_global": "siglip2_base_fp16"})
    s_so = db.get_signals_for_photo("hash_flower_001", {"siglip_global": "siglip2_so400m_fp16"})
    assert s_base["siglip_global"]["payload"]["plant"] == 0.91
    assert s_so["siglip_global"]["payload"]["plant"] == 0.96

    # 3. User negative lock (state='rejected', is_user_override=1) prevents false positive resurrection
    db.apply_fused_tags(
        "hash_flower_001",
        [
            {"tag": "植物", "confidence": 0.95, "evidence": {"reason": "flower"}},
            {"tag": "人物", "confidence": 0.61, "evidence": {"reason": "false_face"}},
        ],
        schema_version="1.0",
    )
    # User explicitly removes/rejects '人物' on this flower photo
    db.set_user_tag_override("hash_flower_001", "人物", state="rejected", note="It is a sunflower")
    # Re-run automated fusion that still tries to predict '人物'
    final_tags = db.apply_fused_tags(
        "hash_flower_001",
        [
            {"tag": "植物", "confidence": 0.96, "evidence": {"reason": "flower"}},
            {"tag": "人物", "confidence": 0.75, "evidence": {"reason": "false_face_again"}},
        ],
        schema_version="1.1",
    )
    active_names = [t["tag"] for t in final_tags]
    assert "植物" in active_names
    assert "人物" not in active_names


def test_nas_drop_fuse_protection(tmp_path: Path) -> None:
    db = PhotoDatabase(tmp_path / "fuse.db")
    for i in range(15):
        pid = f"hash_{i:03d}"
        db.upsert_photo_and_file(
            photo_id=pid,
            file_path=f"/mnt/nas/photos/img_{i:03d}.jpg",
            file_size=100,
            mtime=1.0,
            folder_hint="photos",
            filename=f"img_{i:03d}.jpg",
        )
    # Simulate SMB mount dropping out (0 files seen)
    res = db.reconcile_missing_files("/mnt/nas/photos", seen_paths=set(), abort_drop_ratio=0.50)
    assert res["status"] == "aborted_nas_drop_fuse"
    assert res["marked_missing"] == 0


def test_vector_store_model_isolation(tmp_path: Path) -> None:
    vs = VectorStore(tmp_path / "lancedb")
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    vs.upsert_embeddings("model_a_4d", [("p1", v1), ("p2", v2)])
    vs.upsert_embeddings("model_b_8d", [("p1", np.ones(8, dtype=np.float32) / np.sqrt(8))])

    assert vs.count("model_a_4d") == 2
    assert vs.count("model_b_8d") == 1
    hits = vs.search("model_a_4d", np.array([0.95, 0.05, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert hits[0]["photo_id"] == "p1"
    assert hits[0]["similarity"] > 0.95


def test_long_screenshot_and_scanner_eadir_filter(tmp_path: Path) -> None:
    cfg = load_config()
    nas_dir = tmp_path / "nas_root"
    (nas_dir / "@eaDir").mkdir(parents=True)
    (nas_dir / "album").mkdir(parents=True)

    # Synology hidden thumbnail inside @eaDir -> MUST be ignored!
    Image.new("RGB", (200, 200), (255, 0, 0)).save(nas_dir / "@eaDir" / "SYNOPHOTO_THUMB.jpg")

    # 1080x5400 extreme vertical long mobile screenshot
    long_img = Image.new("RGB", (1080, 5400), (245, 245, 250))
    draw = ImageDraw.Draw(long_img)
    draw.rectangle([0, 0, 1080, 90], fill=(30, 30, 30))
    long_path = nas_dir / "album" / "Screenshot_20261001.png"
    long_img.save(long_path)

    prep = prepare_cached_images(
        photo_id="long_shot_hash",
        file_path=long_path,
        work_cache_dir=tmp_path / "work",
        thumbs_dir=tmp_path / "thumbs",
    )
    assert prep.is_long_image is True
    assert prep.upper_img_path is not None and Path(prep.upper_img_path).exists()
    assert prep.mid_img_path is not None and Path(prep.mid_img_path).exists()
    with Image.open(prep.work_img_path) as w_img:
        # Short edge protected (>= 720 or bounded by 4096 max edge -> 4096/5 = 819px!)
        assert w_img.size[0] >= 720

    db = PhotoDatabase(tmp_path / "scan.db")
    scanner = NASScanner(cfg, db)
    summary = scanner.scan_pass1(nas_dir)
    assert summary.discovered_files == 1  # @eaDir was filtered out!


def test_multi_home_and_trip_session_no_screenshot_leakage() -> None:
    cfg = load_config()
    travel_cfg = cfg.taxonomy["travel_rules"]

    # User lives in Shanghai (31.23, 121.47) across Jan & Feb, visits parents in Nanjing (32.06, 118.79) in Jan & Mar,
    # and takes a vacation to Sanya (18.25, 109.51) on May 1-3.
    photos = []
    # Home 1: Shanghai across 2 months
    for m, d in [(1, 5), (1, 12), (2, 3), (2, 18)]:
        photos.append({
            "photo_id": f"sh_{m}_{d}",
            "taken_at": f"2026-{m:02d}-{d:02d}T10:00:00",
            "gps_lat": 31.2304,
            "gps_lon": 121.4737,
            "has_camera_exif": 1,
            "exif_json": '{"time_source": "exif"}',
        })
    # Home 2: Parents' house in Nanjing across 2 months (should ALSO be recognized as Resident Location, NOT travel!)
    for m, d in [(1, 20), (3, 8), (3, 9)]:
        photos.append({
            "photo_id": f"nj_{m}_{d}",
            "taken_at": f"2026-{m:02d}-{d:02d}T12:00:00",
            "gps_lat": 32.0603,
            "gps_lon": 118.7969,
            "has_camera_exif": 1,
            "exif_json": '{"time_source": "exif"}',
        })
    # Departure morning screenshot at home (no GPS, no camera EXIF) at 08:00 on May 1 -> MUST NOT become travel!
    photos.append({
        "photo_id": "may1_morning_home_screenshot",
        "taken_at": "2026-05-01T08:00:00",
        "gps_lat": None,
        "gps_lon": None,
        "has_camera_exif": 0,
        "exif_json": '{"time_source": "file_mtime"}',
    })
    # Sanya vacation May 1 14:00 -> May 3 18:00
    photos.append({
        "photo_id": "sanya_gps_1",
        "taken_at": "2026-05-01T14:00:00",
        "gps_lat": 18.2528,
        "gps_lon": 109.5119,
        "has_camera_exif": 1,
        "exif_json": '{"time_source": "exif"}',
    })
    # Camera DSLR photo in Sanya on May 2 without GPS -> SHOULD inherit Sanya trip_id!
    photos.append({
        "photo_id": "sanya_dslr_no_gps",
        "taken_at": "2026-05-02T11:30:00",
        "gps_lat": None,
        "gps_lon": None,
        "has_camera_exif": 1,
        "exif_json": '{"time_source": "exif"}',
    })
    # Mobile screenshot taken DURING Sanya trip (has_camera_exif=0) -> MUST NOT inherit travel!
    photos.append({
        "photo_id": "sanya_hotel_app_screenshot",
        "taken_at": "2026-05-02T15:00:00",
        "gps_lat": None,
        "gps_lon": None,
        "has_camera_exif": 0,
        "exif_json": '{"time_source": "exif"}',
    })
    photos.append({
        "photo_id": "sanya_gps_2",
        "taken_at": "2026-05-03T18:00:00",
        "gps_lat": 18.2600,
        "gps_lon": 109.5200,
        "has_camera_exif": 1,
        "exif_json": '{"time_source": "exif"}',
    })

    res = compute_homes_and_trips(photos, travel_cfg)
    assert len(res["homes"]) == 2  # Both Shanghai and Nanjing identified as homes!
    assert len(res["trips"]) == 1  # Only Sanya is a trip!
    p2t = res["photo_to_trip"]
    assert "nj_1_20" not in p2t
    assert "sanya_gps_1" in p2t
    assert "sanya_dslr_no_gps" in p2t
    assert "may1_morning_home_screenshot" not in p2t
    assert "sanya_hotel_app_screenshot" not in p2t


def test_wechat_saved_jpg_not_blindly_marked_screenshot() -> None:
    # WeChat saved photo: 1080x1440 (4:3), JPG, no EXIF -> metadata prior must stay 0.0!
    prior = evaluate_screenshot_metadata_prior(
        filename="mmexport1710000123.jpg",
        folder_hint="WeiXin",
        mime_type="image/jpeg",
        width=1080,
        height=1440,
        has_camera_exif=False,
        exif_dict={},
        common_widths=[1080, 1179, 1290],
    )
    assert prior["prior_score"] < 0.1
    assert prior["hard_match"] is False
