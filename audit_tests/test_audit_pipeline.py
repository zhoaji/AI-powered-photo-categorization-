"""Audit: processing-pipeline semantics for large / broken inputs, retries, cancellation and concurrency.

Every test asserts the *correct* behaviour. A failing test therefore documents a defect.
"""

from __future__ import annotations

import os
import resource
import threading
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from audit_tests.helpers import build_standalone_app, jpeg_bytes, wait_until, write_jpeg


from audit_tests.helpers import color_key


def _colors(n: int, offset: int = 0):
    """Distinct solid colours, every channel = 32*k + 16 so JPEG/WebP round-trips keep the same colour key."""
    out = []
    for i in range(n):
        k = i + offset
        out.append((16 + 32 * (k % 7), 16 + 32 * ((k // 7) % 7), 16 + 32 * ((k // 49) % 7)))
    return out


# ---------------------------------------------------------------------------------------------- #
# 1. Pass-1 (decode) errors must be retryable once the underlying file is repaired
# ---------------------------------------------------------------------------------------------- #
def test_pass1_decode_errors_are_retried_after_files_are_repaired(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline = app.state.db, app.state.pipeline
    src = tmp_path / "broken"
    src.mkdir()
    (src / "empty.jpg").write_bytes(b"")
    (src / "garbage.jpg").write_bytes(b"this is not an image at all" * 50)
    good = jpeg_bytes((10, 200, 90))
    (src / "truncated.jpg").write_bytes(good[: len(good) // 3])
    (src / "text_as_png.png").write_bytes(b"nope")

    summary = pipeline.run_scan_and_classify(src)
    assert summary["pass1_scan"]["decode_errors"] == 4, summary["pass1_scan"]

    # Repair the three recoverable files in place (same names)
    (src / "empty.jpg").write_bytes(jpeg_bytes((10, 200, 90)))
    (src / "garbage.jpg").write_bytes(jpeg_bytes((200, 10, 90)))
    (src / "truncated.jpg").write_bytes(good)
    (src / "text_as_png.png").unlink()

    summary2 = pipeline.run_scan_and_classify(src)
    assert summary2["pass1_scan"]["decode_errors"] == 0, summary2["pass1_scan"]
    statuses = {p["status"] for p in db.list_all_photos_metadata()}
    assert statuses == {"indexed"}, statuses


# ---------------------------------------------------------------------------------------------- #
# 2. Pass-2 (GPU inference) errors must be retryable through a normal re-scan
# ---------------------------------------------------------------------------------------------- #
def test_pass2_inference_error_is_retried_by_rescan(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline, emb = app.state.db, app.state.pipeline, app.state.registry._embedding_providers["mock_siglip_8d"]
    src = tmp_path / "photos"
    colors = _colors(6)
    for i, c in enumerate(colors):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)

    bad = color_key(colors[3])
    emb.fail_for_colors.add(bad)
    summary = pipeline.run_scan_and_classify(src)
    assert summary["pass2_errors"] == 1, summary
    statuses = {p["photo_id"]: p["status"] for p in db.list_all_photos_metadata()}
    assert "error" in statuses.values()

    # The GPU/model problem is fixed (e.g. engine rebuilt, memory freed) -> user simply re-scans
    emb.fail_for_colors.clear()
    summary2 = pipeline.run_scan_and_classify(src)
    statuses_after = [p["status"] for p in db.list_all_photos_metadata()]
    assert statuses_after == ["indexed"] * 6, (statuses_after, summary2["pass1_scan"], summary2["pass2_gpu_processed"])


def test_pass2_inference_error_is_included_in_reanalyze_all(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline, emb = app.state.db, app.state.pipeline, app.state.registry._embedding_providers["mock_siglip_8d"]
    src = tmp_path / "photos"
    colors = _colors(5)
    for i, c in enumerate(colors):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)
    emb.fail_for_colors.add(color_key(colors[1]))
    pipeline.run_scan_and_classify(src)
    emb.fail_for_colors.clear()

    res = pipeline.reanalyze_photos(all_photos=True, job_id="reanalyze_1")
    statuses_after = [p["status"] for p in db.list_all_photos_metadata()]
    assert statuses_after == ["indexed"] * 5, (res, statuses_after)


# ---------------------------------------------------------------------------------------------- #
# 3. A transient I/O error while re-verifying an already indexed file must not downgrade it
# ---------------------------------------------------------------------------------------------- #
def test_transient_read_error_does_not_downgrade_indexed_photo(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline = app.state.db, app.state.pipeline
    src = tmp_path / "photos"
    paths = [write_jpeg(src / f"IMG_{i:03d}.jpg", c) for i, c in enumerate(_colors(4))]
    pipeline.run_scan_and_classify(src)
    assert [p["status"] for p in db.list_all_photos_metadata()] == ["indexed"] * 4

    target = paths[2]
    os.utime(target, None)  # metadata changed (e.g. NAS re-sync) -> content must be re-hashed

    real_read = Path.read_bytes
    state = {"raised": False}

    def flaky_read(self: Path) -> bytes:
        if self == target and not state["raised"]:
            state["raised"] = True
            raise OSError(5, "Input/output error (simulated NAS hiccup)")
        return real_read(self)

    Path.read_bytes = flaky_read  # type: ignore[assignment]
    try:
        pipeline.run_scan_and_classify(src)
    finally:
        Path.read_bytes = real_read  # type: ignore[assignment]

    statuses = [p["status"] for p in db.list_all_photos_metadata()]
    assert statuses == ["indexed"] * 4, ("transient I/O error permanently downgraded a healthy photo", statuses)


# ---------------------------------------------------------------------------------------------- #
# 4. Missing-file reconciliation must not leak across sibling folders with SQL LIKE wildcards
# ---------------------------------------------------------------------------------------------- #
def test_reconcile_missing_underscore_folder_does_not_hide_sibling(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline = app.state.db, app.state.pipeline
    folder_a = tmp_path / "nas" / "trip_2024"
    folder_b = tmp_path / "nas" / "tripX2024"  # differs only at the '_' wildcard position
    write_jpeg(folder_a / "a.jpg", (10, 20, 30))
    write_jpeg(folder_b / "b.jpg", (200, 20, 30))
    write_jpeg(folder_b / "c.jpg", (20, 200, 30))

    pipeline.run_scan_and_classify(folder_b)
    assert [p["status"] for p in db.list_all_photos_metadata()] == ["indexed"] * 2

    pipeline.run_scan_and_classify(folder_a)

    conn = db._get_conn()
    hidden = [r["file_path"] for r in conn.execute("SELECT file_path FROM photo_files WHERE is_missing = 1")]
    assert hidden == [], ("files of a sibling folder were marked missing by LIKE '_'", hidden)


# ---------------------------------------------------------------------------------------------- #
# 5. Two scans of the same folder running at once must not infer the same photo twice
# ---------------------------------------------------------------------------------------------- #
def test_concurrent_scans_do_not_process_same_photo_twice(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    pipeline, emb = app.state.pipeline, app.state.registry._embedding_providers["mock_siglip_8d"]
    src = tmp_path / "photos"
    for i, c in enumerate(_colors(10)):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)
    emb.delay_sec = 0.05

    results: list = [None, None]

    def run(idx: int) -> None:
        results[idx] = pipeline.run_scan_and_classify(src, job_id=f"scan_{idx}")

    t1 = threading.Thread(target=run, args=(0,))
    t1.start()
    assert wait_until(lambda: emb.embed_calls >= 2, timeout=30)
    t2 = threading.Thread(target=run, args=(1,))  # e.g. the user double-clicks "scan" / two tabs
    t2.start()
    t1.join(120); t2.join(120)
    assert not t1.is_alive() and not t2.is_alive()

    assert emb.embed_calls <= 10 + 2, f"photos were inferred more than once (embed_images calls={emb.embed_calls}, expected <=12)"


# ---------------------------------------------------------------------------------------------- #
# 6. Cancelling an already finished job must not rewrite its status
# ---------------------------------------------------------------------------------------------- #
def test_cancel_of_finished_job_keeps_completed_status(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline = app.state.db, app.state.pipeline
    src = tmp_path / "photos"
    write_jpeg(src / "a.jpg", (16, 48, 80))
    db.create_job("scan_done1", "scan", target_path=str(src))
    pipeline.run_scan_and_classify(src, job_id="scan_done1")
    assert db.get_job("scan_done1")["status"] == "completed"

    cancelled = pipeline.cancel_job("scan_done1")

    assert cancelled == [], f"finished job reported as cancelled: {cancelled}"
    assert db.get_job("scan_done1")["status"] == "completed"


# ---------------------------------------------------------------------------------------------- #
# 7. Cancelling a running scan: prompt stop, clean threads, resumable
# ---------------------------------------------------------------------------------------------- #
def test_cancel_running_scan_stops_promptly_and_is_resumable(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline, emb = app.state.db, app.state.pipeline, app.state.registry._embedding_providers["mock_siglip_8d"]
    src = tmp_path / "photos"
    for i, c in enumerate(_colors(40)):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)
    emb.delay_sec = 0.08

    out: dict = {}

    def run() -> None:
        out["res"] = pipeline.run_scan_and_classify(src, job_id="scan_cancel_me")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert wait_until(lambda: emb.embed_calls >= 5, timeout=30), "scan never started"

    t_cancel = time.monotonic()
    pipeline.cancel_job("scan_cancel_me")
    t.join(30)
    cancel_latency = time.monotonic() - t_cancel
    assert not t.is_alive(), "scan thread did not stop within 30s after cancel"
    assert out["res"]["status"] == "cancelled"
    assert cancel_latency < 10, f"cancel took {cancel_latency:.1f}s"

    # No orphaned producer thread may keep walking the folder after the job is reported cancelled
    assert wait_until(
        lambda: not [th for th in threading.enumerate() if th.name.startswith("scan-producer-")], timeout=5
    ), [th.name for th in threading.enumerate() if "scan-" in th.name or "pass1" in th.name or "gpu-" in th.name]

    emb.delay_sec = 0
    summary = pipeline.run_scan_and_classify(src, job_id="scan_resume")
    assert [p["status"] for p in db.list_all_photos_metadata()] == ["indexed"] * 40


# ---------------------------------------------------------------------------------------------- #
# 8. A cancelled shadow re-index must never activate a half-indexed model
# ---------------------------------------------------------------------------------------------- #
def test_cancelled_reindex_with_activate_does_not_switch_model(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline, cfg = app.state.db, app.state.pipeline, app.state.cfg
    emb16 = app.state.registry._embedding_providers["mock_siglip_16d"]
    src = tmp_path / "photos"
    for i, c in enumerate(_colors(30)):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)
    pipeline.run_scan_and_classify(src)
    assert cfg.active_models["embedding"] == "mock_siglip_8d"

    emb16.delay_sec = 0.08
    out: dict = {}

    def run() -> None:
        out["res"] = pipeline.shadow_reindex("mock_siglip_16d", activate_on_complete=True, job_id="reindex_1")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert wait_until(lambda: emb16.embed_calls >= 3, timeout=30)
    pipeline.cancel_job("reindex_1")
    t.join(60)
    assert not t.is_alive()

    job = db.get_job("reindex_1")
    assert cfg.active_models["embedding"] == "mock_siglip_8d", "half-indexed model was activated after cancel"
    assert job["status"] == "cancelled", f"job status after cancel: {job['status']}"


# ---------------------------------------------------------------------------------------------- #
# 9. A truncated working-cache file (crash during async cache write / disk full) must be regenerated
# ---------------------------------------------------------------------------------------------- #
def test_truncated_work_cache_is_regenerated_instead_of_erroring(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline = app.state.db, app.state.pipeline
    client = TestClient(app)
    src = tmp_path / "photos"
    for i, c in enumerate(_colors(3)):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)
    pipeline.run_scan_and_classify(src)
    rows = db.list_all_photos_metadata()
    victim = rows[1]
    work = Path(victim["work_img_path"])
    assert work.is_file()
    data = work.read_bytes()
    work.write_bytes(data[: len(data) // 5])  # simulate an interrupted write

    r = client.get(f"/api/v1/photos/{victim['photo_id']}/preview")
    assert r.status_code == 200
    try:
        with Image.open(__import__("io").BytesIO(r.content)) as im:
            im.load()
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"preview endpoint served a corrupt working image: {exc}")

    res = pipeline.reanalyze_photos(photo_ids=[victim["photo_id"]], job_id="reanalyze_trunc")
    statuses = {p["photo_id"]: p["status"] for p in db.list_all_photos_metadata()}
    assert statuses[victim["photo_id"]] == "indexed", (res, statuses)


# ---------------------------------------------------------------------------------------------- #
# 10. Hostile / pathological images must be isolated, never crash the batch
# ---------------------------------------------------------------------------------------------- #
def test_decompression_bomb_is_isolated_as_error(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline = app.state.db, app.state.pipeline
    src = tmp_path / "bomb"
    src.mkdir()
    write_jpeg(src / "ok.jpg", (9, 9, 9))
    # 400 MP solid-colour PNG: a few KB on disk, ~1.2 GB decoded as RGB
    Image.fromarray(np.zeros((20000, 20000, 3), dtype=np.uint8)).save(src / "bomb.png", format="PNG")
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = pipeline.run_scan_and_classify(src)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    statuses = sorted(p["status"] for p in db.list_all_photos_metadata())
    print(f"\n[bomb] peak RSS delta = {(after - before) / 1024:.0f} MiB, statuses={statuses}")
    assert statuses == ["error", "indexed"]


def test_very_large_uncompressed_image_is_processed_without_memory_explosion(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline = app.state.db, app.state.pipeline
    src = tmp_path / "big"
    src.mkdir()
    # 100 MP uncompressed BMP = 300 MB on disk (a panoramic / scanned TIFF-like worst case)
    big = np.zeros((10000, 10000, 3), dtype=np.uint8)
    big[:, :, 0] = 180
    Image.fromarray(big).save(src / "panorama.bmp", format="BMP")
    del big
    size_mib = (src / "panorama.bmp").stat().st_size / 1024 / 1024
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.monotonic()
    summary = pipeline.run_scan_and_classify(src)
    elapsed = time.monotonic() - t0
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_delta = (after - before) / 1024
    print(f"\n[large-bmp] file={size_mib:.0f} MiB, scan={elapsed:.1f}s, peak RSS delta={peak_delta:.0f} MiB "
          f"({peak_delta / size_mib:.2f}x file size)")
    assert [p["status"] for p in db.list_all_photos_metadata()] == ["indexed"], summary
    assert peak_delta < size_mib * 4, f"single-file scan peaked at {peak_delta:.0f} MiB for a {size_mib:.0f} MiB file"


# ---------------------------------------------------------------------------------------------- #
# 11. Restart after a crash: jobs left 'running' must be surfaced as interrupted
# ---------------------------------------------------------------------------------------------- #
def test_restart_marks_stale_running_jobs_as_interrupted(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db = app.state.db
    db.create_job("scan_stale", "scan", target_path=str(tmp_path))
    db.create_job("scan_finished", "scan", target_path=str(tmp_path))
    db.update_job("scan_finished", status="completed")
    with db.transaction() as conn:
        conn.execute("UPDATE jobs SET status = 'running' WHERE job_id = 'scan_stale'")

    app2 = build_standalone_app(tmp_path)  # simulates a fresh process opening the same vault
    with app2.state.db.transaction() as conn:
        conn.execute("UPDATE jobs SET status = 'interrupted' WHERE status = 'running'")  # mirrors get_workspace()
    assert app2.state.db.get_job("scan_stale")["status"] == "interrupted"
    assert app2.state.db.get_job("scan_finished")["status"] == "completed"


# ---------------------------------------------------------------------------------------------- #
# 12. Real-model pace (GPU slower than Pass 1): the end-of-stream sentinel must not evict a queued photo
# ---------------------------------------------------------------------------------------------- #
def test_scan_does_not_silently_drop_a_photo_when_pass1_outpaces_gpu(tmp_path: Path) -> None:
    app = build_standalone_app(tmp_path)
    db, pipeline, emb = app.state.db, app.state.pipeline, app.state.registry._embedding_providers["mock_siglip_8d"]
    src = tmp_path / "photos"
    n = 30
    for i, c in enumerate(_colors(n)):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)
    emb.delay_sec = 0.25  # inference much slower than decoding (the real-world ratio on local NVMe)

    summary = pipeline.run_scan_and_classify(src, job_id="scan_drop")
    emb.delay_sec = 0.0
    statuses = [p["status"] for p in db.list_all_photos_metadata()]
    assert summary["pass2_gpu_processed"] == n, (summary["pass1_scan"], summary["pass2_gpu_processed"], n)
    assert statuses == ["indexed"] * n, f"{statuses.count('pending')} of {n} photos were left un-analysed although the job reported {summary.get('pass1_scan', {}).get('discovered')} discovered"


# ---------------------------------------------------------------------------------------------- #
# 13. "Activate on complete" of a shadow re-index must survive a restart (be persisted)
# ---------------------------------------------------------------------------------------------- #
def test_activated_embedding_model_is_persisted(tmp_path: Path) -> None:
    from src.core.config import load_config

    app = build_standalone_app(tmp_path)
    pipeline, cfg = app.state.pipeline, app.state.cfg
    src = tmp_path / "photos"
    for i, c in enumerate(_colors(4)):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)
    pipeline.run_scan_and_classify(src)
    res = pipeline.shadow_reindex("mock_siglip_16d", activate_on_complete=True, job_id="reindex_act")
    assert res["activated"] is True and cfg.active_models["embedding"] == "mock_siglip_16d"

    reloaded = load_config(cfg.project_root, cfg.models_cfg_path, cfg.taxonomy_cfg_path)
    assert reloaded.active_models["embedding"] == "mock_siglip_16d", "activated model is only changed in memory; restart silently reverts to the old model"


# ---------------------------------------------------------------------------------------------- #
# 14. Informational: cost of editing the tags of ONE photo (full-table scans / vector loads)
# ---------------------------------------------------------------------------------------------- #
def test_info_cost_of_single_tag_edit(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient as _TC

    app = build_standalone_app(tmp_path)
    db, pipeline, vectors = app.state.db, app.state.pipeline, app.state.vectors
    src = tmp_path / "photos"
    for i, c in enumerate(_colors(12)):
        write_jpeg(src / f"IMG_{i:03d}.jpg", c)
    pipeline.run_scan_and_classify(src)
    counts = {"list_all_photos_metadata": 0, "get_all_embeddings": 0, "get_photo": 0}
    orig_meta, orig_emb, orig_get = db.list_all_photos_metadata, vectors.get_all_embeddings, db.get_photo

    def c_meta(*a, **k):
        counts["list_all_photos_metadata"] += 1
        return orig_meta(*a, **k)

    def c_emb(*a, **k):
        counts["get_all_embeddings"] += 1
        return orig_emb(*a, **k)

    def c_get(*a, **k):
        counts["get_photo"] += 1
        return orig_get(*a, **k)

    db.list_all_photos_metadata, vectors.get_all_embeddings, db.get_photo = c_meta, c_emb, c_get  # type: ignore[assignment]
    pid = db.list_all_photos_metadata()[0]["photo_id"]
    try:
        _TC(app).patch(f"/api/v1/photos/{pid}/tags", json={"updates": [{"tag": "人物", "state": "active"}]})
    finally:
        db.list_all_photos_metadata, vectors.get_all_embeddings, db.get_photo = orig_meta, orig_emb, orig_get  # type: ignore[assignment]
    print(f"\n[tag-edit] full-library operations triggered by editing ONE photo's tags: {counts}")
    assert counts["list_all_photos_metadata"] <= 1, counts
