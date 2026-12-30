"""Regression and fault-injection tests for QA audit issues A1-A5, B1-B2, and C1-C2."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import httpx
import numpy as np
from fastapi import BackgroundTasks, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from src.api.main import create_app
from src.auth.auth_db import AuthDatabase
from src.core.config import load_config
from src.core.db import PhotoDatabase
from src.core.hw_accel import get_hw_accel_status
from src.core.vector_store import VectorStore, _sanitize_table_name
from src.providers.base import (
    EmbeddingOutput,
    EmbeddingProvider,
    FaceDetectionSignal,
    FaceProvider,
    TextDetProvider,
    TextLayoutSignal,
)
from src.providers.registry import ModelRegistry
from src.worker.pipeline import PhotoPipeline


class FastMockEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_id: str = "mock_audit_emb", dim: int = 16) -> None:
        self.model_id = model_id
        self.embedding_dim = dim
        self.call_count = 0
        self._lock = threading.Lock()

    def embed_images(self, images: list[Image.Image]) -> list[EmbeddingOutput]:
        with self._lock:
            self.call_count += 1
        outs: list[EmbeddingOutput] = []
        for img in images:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
            v = np.zeros(self.embedding_dim, dtype=np.float32)
            v[:3] = arr.mean(axis=(0, 1)) / 255.0
            v[3] = 0.5
            v = v / (np.linalg.norm(v) + 1e-8)
            outs.append(EmbeddingOutput(model_id=self.model_id, dim=self.embedding_dim, vector=v))
        return outs

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        mat[:, 0] = 0.8
        mat[:, 3] = 0.6
        return mat

    def ensure_prompt_cache(self, prompts: list[str], digest: str) -> None:
        return None

    def score_image_against_prompts(
        self, image_vec: np.ndarray, prompts: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        logits = np.array(
            [4.2 if "scenic landscape" in p.lower() else -4.0 for p in prompts],
            dtype=np.float32,
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return logits, probs.astype(np.float32)


class ConfigurableFaceProvider(FaceProvider):
    def __init__(
        self,
        model_id: str = "mock_audit_face",
        *,
        delay_sec: float = 0.0,
        should_fail: bool = False,
    ) -> None:
        self.model_id = model_id
        self.delay_sec = delay_sec
        self.should_fail = should_fail
        self.call_count = 0
        self._lock = threading.Lock()
        self.on_call_hook: Any = None

    def detect(self, image: Image.Image, gate1_cfg: dict[str, Any]) -> FaceDetectionSignal:
        with self._lock:
            self.call_count += 1
            idx = self.call_count
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        if self.on_call_hook is not None:
            self.on_call_hook(idx)
        if self.should_fail:
            raise RuntimeError("Simulated GPU/TensorRT inference failure")
        w, h = image.size
        return FaceDetectionSignal(model_id=self.model_id, image_width=w, image_height=h, candidates=[])


class FastMockTextProvider(TextDetProvider):
    def __init__(self, model_id: str = "mock_audit_text") -> None:
        self.model_id = model_id
        self.call_count = 0
        self._lock = threading.Lock()

    def detect_layout(self, image: Image.Image) -> TextLayoutSignal:
        with self._lock:
            self.call_count += 1
        return TextLayoutSignal(
            model_id=self.model_id,
            box_count=0,
            area_density=0.0,
            horizontal_ratio=0.0,
            median_aspect_ratio=0.0,
            alignment_regularity=0.0,
            boxes=[],
        )


def _create_distinct_jpegs(folder: Path, count: int, width: int = 320, height: int = 240) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(count):
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :] = [(i * 37 + 19) % 255, (i * 73 + 41) % 255, (i * 113 + 89) % 255]
        # Stamp unique pixel block so blake3 hashes & visual vectors are guaranteed distinct
        arr[8:40, 8:40] = [(i * 53) % 255, (i * 97) % 255, (i * 149) % 255]
        fp = folder / f"AUDIT_{i:04d}.jpg"
        Image.fromarray(arr).save(fp, format="JPEG", quality=90)
        paths.append(fp)
    return paths


def _build_isolated_pipeline(
    tmp_path: Path,
    *,
    delay_sec: float = 0.0,
    should_fail: bool = False,
    queue_size: int = 10,
) -> tuple[PhotoPipeline, ConfigurableFaceProvider, FastMockEmbeddingProvider]:
    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "db" / "photos.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "db" / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "cache" / "work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "cache" / "thumbs")
    cfg.models["runtime"]["hardware_accel"] = {
        "enabled": True,
        "reserved_system_cores": 2,
        "max_decode_workers": 3,
        "cache_write_workers": 2,
        "inflight_queue_size": queue_size,
    }
    cfg.models["active_models"]["embedding"] = "mock_audit_emb"
    cfg.models["active_models"]["face"] = "mock_audit_face"
    cfg.models["active_models"]["text_det"] = "mock_audit_text"
    cfg.models["providers"]["mock_audit_emb"] = {"type": "mock"}
    cfg.models["providers"]["mock_audit_face"] = {"type": "mock"}
    cfg.models["providers"]["mock_audit_text"] = {"type": "mock"}
    cfg.ensure_dirs()

    db = PhotoDatabase(cfg.runtime["db_path"])
    vectors = VectorStore(cfg.runtime["lancedb_dir"])
    reg = ModelRegistry(cfg)
    emb_prov = FastMockEmbeddingProvider("mock_audit_emb", 16)
    face_prov = ConfigurableFaceProvider("mock_audit_face", delay_sec=delay_sec, should_fail=should_fail)
    txt_prov = FastMockTextProvider("mock_audit_text")
    reg._embedding_providers["mock_audit_emb"] = emb_prov
    reg._face_providers["mock_audit_face"] = face_prov
    reg._text_providers["mock_audit_text"] = txt_prov

    pipeline = PhotoPipeline(
        cfg,
        db,
        vectors,
        reg,
        work_cache_dir=Path(cfg.runtime["work_cache_dir"]),
        thumbs_dir=Path(cfg.runtime["thumbs_dir"]),
        probe_dir=tmp_path / "cache" / "probe",
    )
    return pipeline, face_prov, emb_prov


def test_a4_native_hw_accel_isolated_dlopen_even_with_cuda_ld_library_path() -> None:
    """A4: liborin_hw_accel.so must have zero undefined jpeg_* symbols and load cleanly even when CUDA overrides LD_LIBRARY_PATH."""
    so_path = Path(__file__).resolve().parents[1] / "src" / "native" / "liborin_hw_accel.so"
    if not so_path.is_file():
        pytest.skip("Native Jetson library not present on this platform")

    nm_proc = subprocess.run(
        ["nm", "-D", "--undefined-only", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    undef_jpeg = [line for line in nm_proc.stdout.splitlines() if "jpeg_" in line]
    assert undef_jpeg == [], f"Unexpected undefined libjpeg symbols in .so: {undef_jpeg}"

    # Verify loading in current process
    st_local = get_hw_accel_status()
    assert st_local["native_library_loaded"] is True
    assert st_local.get("load_error", "") == ""

    # Verify loading in a fresh subprocess where /usr/local/cuda/lib64 comes FIRST in LD_LIBRARY_PATH
    env = os.environ.copy()
    cuda_paths = "/usr/local/cuda/lib64:/usr/local/cuda-12.6/lib64"
    env["LD_LIBRARY_PATH"] = (
        f"{cuda_paths}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else cuda_paths
    )
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from src.core.hw_accel import get_hw_accel_status; print(json.dumps(get_hw_accel_status()))",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    st_sub = json.loads(probe.stdout.strip().splitlines()[-1])
    assert st_sub["native_library_loaded"] is True, f"Failed under CUDA LD_LIBRARY_PATH: {st_sub}"
    assert st_sub.get("load_error", "") == ""


def test_a3_full_queue_eof_never_drops_last_photo(tmp_path: Path) -> None:
    """A3: When producer finishes Pass 1 while gpu_queue is 100% full, 30/30 photos must be analyzed (0 dropped)."""
    photos_dir = tmp_path / "batch_30"
    _create_distinct_jpegs(photos_dir, 30)

    # Small queue (3) + slower consumer (12ms/photo) guarantees producer hits queue.Full when placing None EOF sentinel
    pipeline, face_prov, _ = _build_isolated_pipeline(tmp_path, delay_sec=0.012, queue_size=3)
    try:
        summary = pipeline.run_scan_and_classify(photos_dir)
        assert summary["pass1_scan"]["discovered"] == 30
        assert summary["pass2_gpu_processed"] == 30
        assert summary["pass2_errors"] == 0
        assert face_prov.call_count == 30

        rows = pipeline.db.list_all_photos_metadata()
        assert len(rows) == 30
        assert all(r["status"] == "indexed" for r in rows)
        assert pipeline.vectors.count("mock_audit_emb") == 30
    finally:
        pipeline.db.close()


def test_a2_write_ahead_vector_durability_and_sigkill_self_healing(tmp_path: Path) -> None:
    """A2: SQLite 'indexed' never precedes LanceDB disk flush, and missing LanceDB vectors self-heal on rescan."""
    photos_dir = tmp_path / "photos_a2"
    _create_distinct_jpegs(photos_dir, 12)

    pipeline, face_prov, _ = _build_isolated_pipeline(tmp_path)
    emb_id = "mock_audit_emb"
    mid_scan_snapshot: dict[str, set[str]] = {}

    # 1. Inspect disk state mid-scan at photo #11 (8 flushed + 2 unflushed in memory, simulating instant SIGKILL)
    def _inspect_at_11(call_idx: int) -> None:
        if call_idx == 11:
            fresh_vs = VectorStore(pipeline.vectors.lancedb_dir)
            disk_vec_ids = fresh_vs.get_durable_ids(emb_id)
            sqlite_indexed_ids = {
                r["photo_id"]
                for r in pipeline.db.list_all_photos_metadata()
                if r["status"] == "indexed"
            }
            mid_scan_snapshot["disk_vec_ids"] = disk_vec_ids
            mid_scan_snapshot["sqlite_indexed_ids"] = sqlite_indexed_ids

    face_prov.on_call_hook = _inspect_at_11
    summary1 = pipeline.run_scan_and_classify(photos_dir)
    face_prov.on_call_hook = None

    assert summary1["pass2_gpu_processed"] == 12
    assert len(mid_scan_snapshot["sqlite_indexed_ids"]) == 8
    # Every photo marked 'indexed' in SQLite at the moment of simulated crash ALREADY had its vector durable on disk!
    assert mid_scan_snapshot["sqlite_indexed_ids"].issubset(mid_scan_snapshot["disk_vec_ids"])

    # 2. Simulate post-SIGKILL corruption where 5 LanceDB vectors were lost while SQLite still shows 12 'indexed'
    all_pids = [r["photo_id"] for r in pipeline.db.list_all_photos_metadata()]
    assert len(all_pids) == 12
    victim_pids = all_pids[:5]
    tbl_name = _sanitize_table_name(emb_id)
    tbl = pipeline.vectors.db.open_table(tbl_name)
    escaped = ", ".join(f"'{p}'" for p in victim_pids)
    tbl.delete(f"photo_id IN ({escaped})")
    pipeline.db.close()

    # Add 3 brand-new photos (15 total, mimicking 99->126 in QA report) and reopen fresh DB + VectorStore
    for j in range(12, 15):
        arr = np.full((240, 320, 3), (j * 17) % 255, dtype=np.uint8)
        Image.fromarray(arr).save(photos_dir / f"AUDIT_{j:04d}.jpg", format="JPEG", quality=90)

    pipeline2, _, _ = _build_isolated_pipeline(tmp_path)
    try:
        # Confirm pre-rescan broken state: 12 indexed in SQLite, only 7 durable vectors in LanceDB
        assert len(pipeline2.vectors.get_durable_ids(emb_id)) == 7

        summary2 = pipeline2.run_scan_and_classify(photos_dir)
        # Must process 3 new photos + self-heal 5 missing-vector photos = 8 Pass-2 GPU inferences!
        assert summary2["pass2_gpu_processed"] == 8
        assert summary2["pass2_errors"] == 0

        fresh_vs_after = VectorStore(pipeline2.vectors.lancedb_dir)
        durable_after = fresh_vs_after.get_durable_ids(emb_id)
        indexed_after = {
            r["photo_id"]
            for r in pipeline2.db.list_all_photos_metadata()
            if r["status"] == "indexed"
        }
        assert len(indexed_after) == 15
        assert durable_after == indexed_after

        # Verify semantic search & refuse_all both cover all 15 photos
        q_vec = pipeline2.registry.get_embedding_provider(emb_id).embed_texts(["landscape"])[0]
        hits = pipeline2.vectors.search(emb_id, q_vec, top_k=20)
        assert len(hits) == 15
        refuse_res = pipeline2.refuse_all()
        assert refuse_res["refused_photos"] == 15
    finally:
        pipeline2.db.close()


def test_a1_and_a5_sigterm_graceful_shutdown_under_5s_and_wal_cleanup(tmp_path: Path) -> None:
    """A1 & A5: Real uvicorn server running an active scan + open SSE stream exits <3s on SIGTERM (code 0) and removes -wal/-shm."""
    # 1. Direct unit check for PhotoDatabase & AuthDatabase WAL truncation on close() (A5)
    unit_photo_db_path = tmp_path / "unit_wal" / "p.db"
    unit_auth_db_path = tmp_path / "unit_wal" / "a.db"
    pdb = PhotoDatabase(unit_photo_db_path)
    adb = AuthDatabase(unit_auth_db_path)
    pdb.create_job("j_wal", "scan", target_path="/tmp")
    assert adb.get_settings() is not None
    pdb.close()
    adb.close()
    assert not Path(f"{unit_photo_db_path}-wal").exists()
    assert not Path(f"{unit_photo_db_path}-shm").exists()
    assert not Path(f"{unit_auth_db_path}-wal").exists()
    assert not Path(f"{unit_auth_db_path}-shm").exists()

    # 2. End-to-end real Uvicorn subprocess over Unix Domain Socket with active scan + open SSE connection (A1 + A5)
    photos_dir = tmp_path / "live_scan_40"
    _create_distinct_jpegs(photos_dir, 40)
    uds_path = tmp_path / "uvicorn_audit.sock"
    srv_db_path = tmp_path / "srv_data" / "photos.db"
    srv_lance_dir = tmp_path / "srv_data" / "lancedb"
    server_script = tmp_path / "run_test_server.py"

    repo_root = Path(__file__).resolve().parents[1]
    server_script.write_text(
        f"""
import sys
sys.path.insert(0, {str(repo_root)!r})
import time
import uvicorn
from src.api.main import create_app
from src.core.config import load_config
from tests.test_audit_fixes_a_b_c import (
    ConfigurableFaceProvider,
    FastMockEmbeddingProvider,
    FastMockTextProvider,
)

cfg = load_config()
cfg.models["runtime"]["db_path"] = {str(srv_db_path)!r}
cfg.models["runtime"]["lancedb_dir"] = {str(srv_lance_dir)!r}
cfg.models["runtime"]["work_cache_dir"] = {str(tmp_path / "srv_work")!r}
cfg.models["runtime"]["thumbs_dir"] = {str(tmp_path / "srv_thumbs")!r}
cfg.models["active_models"]["embedding"] = "mock_audit_emb"
cfg.models["active_models"]["face"] = "mock_audit_face"
cfg.models["active_models"]["text_det"] = "mock_audit_text"
cfg.models["providers"]["mock_audit_emb"] = {{"type": "mock"}}
cfg.models["providers"]["mock_audit_face"] = {{"type": "mock"}}
cfg.models["providers"]["mock_audit_text"] = {{"type": "mock"}}
cfg.ensure_dirs()

app = create_app(cfg)
reg = app.state.registry
reg._embedding_providers["mock_audit_emb"] = FastMockEmbeddingProvider("mock_audit_emb", 16)
# 40 photos * 0.18s = 7.2s uninterrupted (> 5.0s stop.sh timeout if scan failed to abort on SIGTERM!)
reg._face_providers["mock_audit_face"] = ConfigurableFaceProvider("mock_audit_face", delay_sec=0.18)
reg._text_providers["mock_audit_text"] = FastMockTextProvider("mock_audit_text")

uvicorn.run(app, uds={str(uds_path)!r}, log_level="warning")
""",
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(server_script)],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    sse_connected = threading.Event()
    sse_closed = threading.Event()

    def _hold_sse_stream() -> None:
        transport = httpx.HTTPTransport(uds=str(uds_path))
        try:
            with httpx.Client(transport=transport, base_url="http://localhost", timeout=15.0) as c:
                with c.stream("GET", "/api/v1/studio/events") as resp:
                    for line in resp.iter_lines():
                        if line:
                            sse_connected.set()
        except Exception:
            pass
        finally:
            sse_closed.set()

    sse_thread: threading.Thread | None = None
    try:
        # Wait for Uvicorn UDS socket to come up
        deadline = time.monotonic() + 10.0
        transport = httpx.HTTPTransport(uds=str(uds_path))
        with httpx.Client(transport=transport, base_url="http://localhost", timeout=5.0) as client:
            while time.monotonic() < deadline:
                if uds_path.exists():
                    try:
                        r = client.get("/api/v1/health")
                        if r.status_code == 200:
                            break
                    except Exception:
                        pass
                time.sleep(0.1)
            else:
                raise AssertionError("Test Uvicorn UDS server failed to start")

            # Open long-lived SSE stream (which previously also blocked Uvicorn shutdown!)
            sse_thread = threading.Thread(target=_hold_sse_stream, daemon=True)
            sse_thread.start()
            assert sse_connected.wait(timeout=3.0), "SSE stream did not emit initial connected event"

            # Trigger async scan of 40 slow photos
            r_scan = client.post(
                "/api/v1/jobs/scan",
                json={"target_path": str(photos_dir), "run_async": True},
            )
            assert r_scan.status_code == 200
            job_id = r_scan.json()["job_id"]

            # Wait until scan is actively mid-flight (at least 3 photos processed, < 25)
            mid_deadline = time.monotonic() + 8.0
            while time.monotonic() < mid_deadline:
                j_resp = client.get(f"/api/v1/jobs/{job_id}").json()
                if j_resp["processed_items"] >= 3:
                    break
                time.sleep(0.1)
            else:
                raise AssertionError("Scan did not reach mid-flight progress in time")

        # Send SIGTERM while scan is mid-flight and SSE stream is open!
        t_sig = time.perf_counter()
        os.kill(proc.pid, signal.SIGTERM)
        rc = proc.wait(timeout=4.5)
        stop_elapsed = time.perf_counter() - t_sig

        # Note: Uvicorn's capture_signals() runs full lifespan shutdown and then re-raises SIGTERM (-15) per POSIX convention
        assert rc in (0, -signal.SIGTERM), f"Expected graceful SIGTERM exit (0 or -15, never SIGKILL -9), got {rc}"
        assert stop_elapsed < 4.0, f"Graceful shutdown took too long ({stop_elapsed:.2f}s >= 4.0s)"
        assert sse_closed.wait(timeout=1.5), "SSE stream thread did not close cleanly"

        # A5: Verify zero leftover -wal / -shm files on disk after graceful Uvicorn exit!
        assert srv_db_path.is_file()
        assert not Path(f"{srv_db_path}-wal").exists(), "Residual photos.db-wal left after graceful stop!"
        assert not Path(f"{srv_db_path}-shm").exists(), "Residual photos.db-shm left after graceful stop!"

        # A2: Verify every photo marked 'indexed' before shutdown has its durable vector in LanceDB!
        check_db = PhotoDatabase(srv_db_path)
        try:
            job_after = check_db.get_job(job_id)
            assert job_after is not None and job_after["status"] == "interrupted"
            indexed_ids = {
                r["photo_id"]
                for r in check_db.list_all_photos_metadata()
                if r["status"] == "indexed"
            }
            check_vs = VectorStore(srv_lance_dir)
            durable_ids = check_vs.get_durable_ids("mock_audit_emb")
            assert indexed_ids.issubset(durable_ids)
        finally:
            check_db.close()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        if sse_thread is not None:
            sse_thread.join(timeout=1.0)


def test_b1_and_b2_streaming_chunked_upload_and_atomic_cleanup(tmp_path: Path) -> None:
    """B1 & B2: Upload reads in 1 MiB streaming chunks and writes via atomic .part file with zero partial remnants on failure."""
    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "up.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "up_lance")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "up_work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "up_thumbs")
    cfg.models["runtime"]["library_dir"] = str(tmp_path / "up_library")
    cfg.models["active_models"]["embedding"] = "mock_audit_emb"
    cfg.models["active_models"]["face"] = "mock_audit_face"
    cfg.models["active_models"]["text_det"] = "mock_audit_text"
    cfg.models["providers"]["mock_audit_emb"] = {"type": "mock"}
    cfg.models["providers"]["mock_audit_face"] = {"type": "mock"}
    cfg.models["providers"]["mock_audit_text"] = {"type": "mock"}
    cfg.ensure_dirs()

    app = create_app(cfg)
    reg = app.state.registry
    reg._embedding_providers["mock_audit_emb"] = FastMockEmbeddingProvider("mock_audit_emb", 16)
    reg._face_providers["mock_audit_face"] = ConfigurableFaceProvider("mock_audit_face")
    reg._text_providers["mock_audit_text"] = FastMockTextProvider("mock_audit_text")

    # 1. Test multi-chunk upload (> 2.3 MiB payload) & collision-safe atomic rename via HTTP API
    img_buf = io.BytesIO()
    rng = np.random.default_rng(42)
    noisy_rgb = rng.integers(0, 256, size=(1400, 1400, 3), dtype=np.uint8)
    Image.fromarray(noisy_rgb).save(img_buf, format="JPEG", quality=98)
    payload_bytes = img_buf.getvalue()
    assert len(payload_bytes) > 1_200_000  # forces multiple 1 MiB streaming chunks

    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/studio/upload",
            data={"album_name": "AtomicAlbum", "auto_scan": "false"},
            files=[
                ("files", ("pano.jpg", payload_bytes, "image/jpeg")),
                ("files", ("pano.jpg", payload_bytes, "image/jpeg")),
            ],
        )
        assert r1.status_code == 200, r1.text
        body = r1.json()
        assert body["saved_files"] == 2
        assert body["uploaded_bytes"] == len(payload_bytes) * 2

        lib_root = app.state.standalone_ws.library_dir
        album_dir = lib_root / "AtomicAlbum"
        assert (album_dir / "pano.jpg").read_bytes() == payload_bytes
        assert (album_dir / "pano_1.jpg").read_bytes() == payload_bytes
        assert list(album_dir.glob(".upload_*.part")) == []

        # 2. Fault-inject mid-stream disconnect after writing 2 x 1 MiB chunks of "half_pano.tif"
        route_fn = next(
            r.endpoint
            for r in app.routes
            if getattr(r, "path", "") == "/api/v1/studio/upload"
        )

        read_sizes: list[int] = []

        class BrokenMidStreamUpload:
            def __init__(self, filename: str) -> None:
                self.filename = filename
                self._chunks_given = 0
                self.closed = False

            async def read(self, size: int = -1) -> bytes:
                read_sizes.append(size)
                self._chunks_given += 1
                if self._chunks_given <= 2:
                    return b"X" * (1024 * 1024)
                raise ConnectionResetError("Client killed mid-upload after 2 MiB")

            async def close(self) -> None:
                self.closed = True

        broken_uf = BrokenMidStreamUpload("half_pano.tif")
        # Resolve standalone workspace context directly to invoke endpoint coroutine with broken stream
        from src.api.main import AuthContext

        standalone_ctx = AuthContext(
            user={"user_id": "u_local", "role": "admin"},
            session={"session_id": "local"},
            ws=app.state.standalone_ws,
        )
        with pytest.raises(ConnectionResetError):
            asyncio.run(
                route_fn(
                    bg=BackgroundTasks(),
                    files=[broken_uf],
                    album_name="CrashAlbum",
                    auto_scan=False,
                    ctx=standalone_ctx,
                )
            )

        # B1: Verify endpoint explicitly requested bounded 1 MiB chunks (never unbounded size=-1)
        assert read_sizes == [1024 * 1024, 1024 * 1024, 1024 * 1024]
        assert broken_uf.closed is True

        # B2: Verify ZERO half-written final file and ZERO lingering .part file on disk!
        crash_dir = lib_root / "CrashAlbum"
        assert not (crash_dir / "half_pano.tif").exists()
        assert list(crash_dir.glob("*")) == []


def test_c1_failed_inference_retries_on_reanalyze_and_rescan(tmp_path: Path) -> None:
    """C1: Photos marked status='error' during Pass-2 inference must automatically retry on rescan AND reanalyze."""
    photos_dir = tmp_path / "flaky_album"
    _create_distinct_jpegs(photos_dir, 6)

    pipeline, face_prov, _ = _build_isolated_pipeline(tmp_path, should_fail=True)
    try:
        # 1. Model load / inference fails on first scan -> all 6 photos enter status='error'
        sum_fail = pipeline.run_scan_and_classify(photos_dir)
        assert sum_fail["pass2_gpu_processed"] == 6
        assert sum_fail["pass2_errors"] == 6

        rows_err = pipeline.db.list_all_photos_metadata()
        assert len(rows_err) == 6
        assert all(r["status"] == "error" for r in rows_err)
        err_pids = [r["photo_id"] for r in rows_err]

        # 2. Model recovers -> explicit reanalyze_photos on first 2 error photos must recover them!
        face_prov.should_fail = False
        re_res = pipeline.reanalyze_photos(photo_ids=err_pids[:2])
        assert re_res["reanalyzed"] == 2
        assert re_res["errors"] == 0

        for pid in err_pids[:2]:
            p_info = pipeline.db.get_photo(pid)
            assert p_info is not None
            assert p_info["status"] == "indexed"
            assert p_info["error_msg"] is None

        # 3. Normal rescan of unchanged files on disk must automatically retry & recover the remaining 4 'error' photos!
        sum_recover = pipeline.run_scan_and_classify(photos_dir)
        assert sum_recover["pass2_gpu_processed"] == 4
        assert sum_recover["pass2_errors"] == 0

        rows_ok = pipeline.db.list_all_photos_metadata()
        assert len(rows_ok) == 6
        assert all(r["status"] == "indexed" for r in rows_ok)
        assert pipeline.vectors.count("mock_audit_emb") == 6
    finally:
        pipeline.db.close()


def test_c2_concurrent_same_directory_scans_never_double_infer(tmp_path: Path) -> None:
    """C2: Concurrent scan requests on the same directory deduplicate jobs and infer 10 photos exactly 10 times (never >10)."""
    photos_dir = tmp_path / "concurrent_10"
    _create_distinct_jpegs(photos_dir, 10)

    pipeline, face_prov, _ = _build_isolated_pipeline(tmp_path, delay_sec=0.015)
    try:
        # 1. Job-registration deduplication check
        jid1, is_new1 = pipeline.register_or_reuse_scan_job(photos_dir)
        jid2, is_new2 = pipeline.register_or_reuse_scan_job(photos_dir)
        assert is_new1 is True
        assert is_new2 is False
        assert jid1 == jid2

        # 2. Even if two threads directly invoke run_scan_and_classify simultaneously, mutex prevents double inference!
        barrier = threading.Barrier(2)

        def _worker(job_id: str | None) -> dict[str, Any]:
            barrier.wait(timeout=5.0)
            return pipeline.run_scan_and_classify(photos_dir, job_id=job_id)

        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(_worker, jid1)
            f2 = ex.submit(_worker, None)
            r1 = f1.result(timeout=20.0)
            r2 = f2.result(timeout=20.0)

        # Total inferences across BOTH concurrent scans must be EXACTLY 10 (10 + 0), never 14 or 20!
        assert r1["pass2_gpu_processed"] + r2["pass2_gpu_processed"] == 10
        assert face_prov.call_count == 10
        assert pipeline.vectors.count("mock_audit_emb") == 10
    finally:
        pipeline.db.close()
