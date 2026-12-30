"""Tests for Jetson Orin NVJPG + VIC + CUDA hardware acceleration, CPU fallback, core reservation, and streaming pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps

from src.core.config import load_config
from src.core.db import PhotoDatabase
from src.core.hw_accel import (
    SystemThreadGovernor,
    compute_thread_budget,
    get_hw_accel_status,
    get_native_accel,
    get_shared_governor_and_writer,
)
from src.core.thumbnails import ensure_quick_preview, ensure_quick_thumbnail, prepare_cached_images
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry
from src.worker.pipeline import PhotoPipeline


def _make_quadrant_rgb(w: int = 800, h: int = 600) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[: h // 2, : w // 2] = [220, 45, 35]
    arr[: h // 2, w // 2 :] = [35, 195, 65]
    arr[h // 2 :, : w // 2] = [45, 75, 225]
    arr[h // 2 :, w // 2 :] = [240, 210, 45]
    return arr


def test_thread_budget_reserves_system_cores() -> None:
    plan = compute_thread_budget(
        {
            "hardware_accel": {
                "enabled": True,
                "reserved_system_cores": 3,
                "max_decode_workers": 4,
                "cache_write_workers": 2,
                "inflight_queue_size": 10,
            }
        }
    )
    if plan.total_cores >= 6:
        assert plan.reserved_system_cores == 3
        assert plan.worker_core_budget == plan.total_cores - 3
        assert set(plan.reserved_core_ids).isdisjoint(set(plan.worker_core_ids))
    assert 1 <= plan.decode_workers <= plan.worker_core_budget

    # Verify worker initializer pins ONLY the worker thread while leaving main thread unpinned
    main_before = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set()
    gov = SystemThreadGovernor(
        {"hardware_accel": {"enabled": True, "reserved_system_cores": 3, "max_decode_workers": 2}}
    )
    with ThreadPoolExecutor(max_workers=2, initializer=gov.init_worker_thread) as ex:
        worker_affinities = list(
            ex.map(lambda _: os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(), range(2))
        )
    main_after = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set()
    assert main_before == main_after
    if plan.total_cores >= 4 and worker_affinities[0]:
        assert worker_affinities[0] == set(gov.plan.worker_core_ids)
        assert set(gov.plan.reserved_core_ids).isdisjoint(worker_affinities[0])


def test_nvjpg_vic_orientations_and_progressive_fallback(tmp_path: Path) -> None:
    native = get_native_accel()
    base = _make_quadrant_rgb(640, 480)

    # 1. Baseline JPEG across EXIF orientations 1..8 (including odd scaled output sizes)
    buf = io.BytesIO()
    Image.fromarray(base).save(buf, format="JPEG", quality=94)
    baseline_bytes = buf.getvalue()
    rc, rw, rh = native.parse_jpeg_header(baseline_bytes)
    assert rc == 0 and (rw, rh) == (640, 480)

    if native.nvjpg_vic_available():
        for ori in (1, 2, 3, 4, 5, 6, 7, 8):
            im = Image.open(io.BytesIO(baseline_bytes))
            exif = im.getexif()
            exif[0x0112] = ori
            obuf = io.BytesIO()
            im.save(obuf, format="JPEG", quality=94, exif=exif.tobytes())
            ref = ImageOps.exif_transpose(Image.open(io.BytesIO(obuf.getvalue()))).convert("RGB")
            tw, th = (321, 241) if ref.size[0] > ref.size[1] else (241, 321)
            ref_np = np.asarray(ref.resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32)
            hw_res = native.decode_and_scale_jpeg(
                obuf.getvalue(), exif_orientation=ori, work_wh=(tw, th), thumb_wh=(160, 120)
            )
            assert hw_res is not None
            work_rgb, thumb_rgb = hw_res
            assert work_rgb is not None and work_rgb.shape == (th, tw, 3)
            assert thumb_rgb is not None and thumb_rgb.shape == (120, 160, 3)
            mae = float(np.mean(np.abs(ref_np - work_rgb.astype(np.float32))))
            assert mae < 3.0, f"EXIF orientation {ori} MAE too high: {mae}"

    # 2. Progressive JPEG (SOF2) must cleanly return rc == -2 and fall back seamlessly to CPU SIMD path
    prog_path = tmp_path / "progressive_24mp.jpg"
    Image.fromarray(_make_quadrant_rgb(2400, 1600)).save(
        prog_path, format="JPEG", quality=88, progressive=True
    )
    prog_rc, pw, ph = native.parse_jpeg_header(prog_path.read_bytes())
    assert prog_rc == -2 and (pw, ph) == (2400, 1600)

    work_dir = tmp_path / "work"
    thumb_dir = tmp_path / "thumbs"
    prep = prepare_cached_images(
        photo_id="aa112233445566778899",
        file_path=prog_path,
        work_cache_dir=work_dir,
        thumbs_dir=thumb_dir,
        async_cache_write=True,
        retain_work_rgb=True,
    )
    _, writer = get_shared_governor_and_writer()
    writer.flush()
    assert prep.hw_accelerated is False
    assert prep.work_rgb is not None and prep.work_rgb.shape == (853, 1280, 3)
    assert Path(prep.work_img_path).is_file()
    assert Path(prep.thumb_path).is_file()

    # 3. Quick thumbnail & preview on baseline JPEG
    base_jpg = tmp_path / "baseline.jpg"
    base_jpg.write_bytes(baseline_bytes)
    qt = tmp_path / "q_thumb.webp"
    qp = tmp_path / "q_prev.webp"
    w1, h1, m1 = ensure_quick_thumbnail(base_jpg, qt, thumb_max_edge=384)
    w2, h2, m2 = ensure_quick_preview(base_jpg, qp, work_max_edge=512)
    assert (w1, h1, m1) == (640, 480, "image/jpeg") and qt.is_file()
    assert (w2, h2, m2) == (640, 480, "image/jpeg") and qp.is_file()


def test_multithreaded_streaming_scan_and_dedup(tmp_path: Path) -> None:
    cfg = load_config()
    src_dir = tmp_path / "photos_in"
    src_dir.mkdir(parents=True, exist_ok=True)

    # Create 6 distinct JPEGs + 2 exact duplicates + 1 transparent PNG screenshot
    for i in range(6):
        im_arr = _make_quadrant_rgb(1600, 1200).copy()
        im_arr[10 : 80, 10 : 80] = [(i * 37) % 255, (i * 71) % 255, (i * 113) % 255]
        fp = src_dir / f"IMG_{i:03d}.jpg"
        Image.fromarray(im_arr).save(fp, format="JPEG", quality=90)
        if i < 2:
            shutil.copy2(fp, src_dir / f"IMG_{i:03d}_dup.jpg")

    rgba = np.zeros((1600, 740, 4), dtype=np.uint8)
    rgba[:, :, :3] = 245
    rgba[:, :, 3] = 200
    Image.fromarray(rgba, mode="RGBA").save(src_dir / "Screenshot_2026-12-29.png", format="PNG")

    db = PhotoDatabase(tmp_path / "db" / "photos.db")
    vectors = VectorStore(tmp_path / "db" / "lancedb")
    registry = ModelRegistry(cfg)
    pipeline = PhotoPipeline(
        cfg,
        db,
        vectors,
        registry,
        work_cache_dir=tmp_path / "work",
        thumbs_dir=tmp_path / "thumbs",
        probe_dir=tmp_path / "probe",
    )

    captured_progress: list[dict] = []
    orig_pub = pipeline.events.publish

    def _spy_publish(ev: dict) -> None:
        if ev.get("type") == "job_progress":
            captured_progress.append(dict(ev))
        orig_pub(ev)

    pipeline.events.publish = _spy_publish  # type: ignore[method-assign]

    summary = pipeline.run_scan_and_classify(src_dir)
    assert summary["pass1_scan"]["discovered"] == 9
    assert summary["pass1_scan"]["decode_errors"] == 0
    # 7 unique content hashes out of 9 files!
    assert summary["pass2_gpu_processed"] == 7
    assert summary["pass2_errors"] == 0
    assert summary["hardware_accel"]["enabled"] is True

    # Verify unified monotonic overall progress (no oscillating stages, no model names!)
    assert len(captured_progress) >= 2
    prev_done = 0
    prev_tot = 0
    for pev in captured_progress:
        assert pev["stage"] == "overall"
        assert pev["processed"] >= prev_done
        assert pev["total"] >= prev_tot
        prev_done = pev["processed"]
        prev_tot = pev["total"]
    assert prev_done == 9 and prev_tot == 9

    status = get_hw_accel_status(cfg.runtime)
    assert status["cpu_threads"]["reserved_system_cores"] >= 1
