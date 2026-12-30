"""Audit: abnormal termination (SIGKILL / SIGTERM) and large uploads against a REAL server process.

Each test starts the genuine uvicorn server (real pipeline, SQLite WAL + LanceDB, CPU-only scripted models),
interrupts it, then verifies on-disk consistency and restart recovery.
"""

from __future__ import annotations

import io
import os
import signal
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from audit_tests.helpers import jpeg_bytes, wait_until

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY = str(PROJECT_ROOT / ".venv" / "bin" / "python")
PORT_SEQ = iter(range(18210, 18300))


class Server:
    def __init__(self, root: Path, delay: float = 0.0) -> None:
        self.root = root
        self.port = next(PORT_SEQ)
        self.proc = subprocess.Popen(
            [PY, "-m", "audit_tests.audit_server_runner"],
            cwd=str(PROJECT_ROOT),
            env={**os.environ, "AUDIT_ROOT": str(root), "AUDIT_PORT": str(self.port), "AUDIT_DELAY": str(delay)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self.base = f"http://127.0.0.1:{self.port}"
        self._log: list[str] = []
        self._pump = threading.Thread(target=self._pump_logs, daemon=True)
        self._pump.start()
        if not wait_until(self.is_up, timeout=60):
            raise RuntimeError(f"server did not start: {''.join(self._log)[-2000:]}")

    def _pump_logs(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._log.append(line.decode("utf-8", "replace"))

    @property
    def logs(self) -> str:
        return "".join(self._log)

    def is_up(self) -> bool:
        try:
            return httpx.get(f"{self.base}/api/v1/health", timeout=2.0).status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def rss_mib(self) -> float:
        try:
            with open(f"/proc/{self.proc.pid}/statm") as fh:
                return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 / 1024
        except OSError:
            return -1.0

    def signal(self, sig: int) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(sig)

    def wait_exit(self, timeout: float) -> float | None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                return time.monotonic() - t0
            time.sleep(0.05)
        return None

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(10)


def _make_photos(folder: Path, n: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        colour = (16 + 32 * (i % 7), 16 + 32 * ((i // 7) % 7), 16 + 32 * ((i // 49) % 7))  # unique per file
        Image.new("RGB", (640, 480), colour).save(folder / f"IMG_{i:03d}.jpg", "JPEG", quality=88)


def _sqlite_report(root: Path) -> dict:
    db_path = next(root.glob("data/db/photos.db"))
    conn = sqlite3.connect(str(db_path))
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        statuses = dict(conn.execute("SELECT status, COUNT(*) FROM photos GROUP BY status").fetchall())
        jobs = conn.execute("SELECT job_id, job_type, status, processed_items, total_items FROM jobs").fetchall()
        missing_vec_cand = conn.execute(
            "SELECT COUNT(*) FROM photos WHERE status = 'indexed' AND photo_id NOT IN (SELECT photo_id FROM photo_signals WHERE signal_type = 'face_crop_embeddings')"
        ).fetchone()[0]
    finally:
        conn.close()
    return {"integrity": integrity, "photo_statuses": statuses, "jobs": [tuple(j) for j in jobs], "indexed_without_signal": missing_vec_cand}


def _vector_count(root: Path) -> dict[str, int]:
    import lancedb

    ldb_dir = next(root.glob("data/db/lancedb"))
    db = lancedb.connect(str(ldb_dir))
    out: dict[str, int] = {}
    for t in db.table_names():
        out[t] = db.open_table(t).count_rows()
    return out


def _cache_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for sub in ("data/cache_work", "data/thumbs"):
        d = root / sub
        if d.exists():
            out.extend(p for p in d.rglob("*.webp"))
    return out


def _corrupt_cache_files(root: Path) -> list[str]:
    bad: list[str] = []
    for p in _cache_files(root):
        try:
            with Image.open(p) as im:
                im.load()
        except Exception:  # noqa: BLE001
            bad.append(f"{p.name}:{p.stat().st_size}B")
    return bad


def _start_scan(srv: Server, folder: Path) -> str:
    r = httpx.post(f"{srv.base}/api/v1/studio/folders", json={"path": str(folder), "auto_scan": True, "run_async": True}, timeout=30)
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


def _wait_photos_done(srv: Server, expected: int, timeout: float = 120) -> dict:
    assert wait_until(
        lambda: (lambda j: j["total"] == expected and all(it["ai_status"] == "done" for it in j["items"]))(
            httpx.get(f"{srv.base}/api/v1/studio/photos", timeout=10).json()
        ),
        timeout=timeout,
    ), httpx.get(f"{srv.base}/api/v1/studio/photos", timeout=10).json()["total"]
    return httpx.get(f"{srv.base}/api/v1/studio/photos", timeout=10).json()


# ---------------------------------------------------------------------------------------------- #
# 1. SIGKILL in the middle of GPU classification, then restart
# ---------------------------------------------------------------------------------------------- #
def test_sigkill_during_scan_then_restart_recovers_consistently(tmp_path: Path) -> None:
    photos = tmp_path / "nas" / "album"
    _make_photos(photos, 60)
    srv = Server(tmp_path, delay=0.15)
    try:
        _start_scan(srv, photos)
        time.sleep(4.0)  # roughly 20 photos in
        done_before = httpx.get(f"{srv.base}/api/v1/studio/photos", timeout=10).json()
        done_before_n = sum(1 for it in done_before["items"] if it["ai_status"] == "done")
        srv.signal(signal.SIGKILL)
        assert srv.wait_exit(10) is not None
    finally:
        srv.stop()

    rep = _sqlite_report(tmp_path)
    corrupt = _corrupt_cache_files(tmp_path)
    vectors = _vector_count(tmp_path)
    print(f"\n[sigkill] indexed before kill={done_before_n}; after kill: {rep}; vectors={vectors}; corrupt cache files={corrupt}")
    assert rep["integrity"] == "ok", rep
    assert corrupt == [], f"truncated cache images left behind: {corrupt}"

    srv2 = Server(tmp_path)
    try:
        boot = httpx.get(f"{srv2.base}/api/v1/studio/bootstrap", timeout=30).json()
        print(f"[sigkill] latest_job after restart: {boot['latest_job']['status'] if boot.get('latest_job') else None}")
        _start_scan(srv2, photos)
        final = _wait_photos_done(srv2, 60)
        assert final["total"] == 60
        rep2 = _sqlite_report(tmp_path)
        vectors2 = _vector_count(tmp_path)
        print(f"[sigkill] after rescan: {rep2}; vectors={vectors2}")
        assert rep2["photo_statuses"] == {"indexed": 60}, rep2
        n_vec = sum(vectors2.values())
        assert n_vec == 60, f"indexed photos without embeddings after crash+rescan (vectors={n_vec}, indexed=60)"
    finally:
        srv2.stop()


# ---------------------------------------------------------------------------------------------- #
# 2. SIGTERM (what `./stop.sh` sends) in the middle of a scan must lead to a prompt, clean exit
# ---------------------------------------------------------------------------------------------- #
def test_sigterm_during_scan_exits_promptly(tmp_path: Path) -> None:
    photos = tmp_path / "nas" / "album"
    _make_photos(photos, 80)
    srv = Server(tmp_path, delay=0.15)
    try:
        _start_scan(srv, photos)
        time.sleep(3.0)
        t0 = time.monotonic()
        srv.signal(signal.SIGTERM)
        exited = srv.wait_exit(12.0)
        elapsed = time.monotonic() - t0
        print(f"\n[sigterm] scan running; exit after SIGTERM: {'%.1fs' % exited if exited is not None else 'NOT within 12s'}")
        assert exited is not None, "server ignored SIGTERM for >12s while a scan was running"
        rep = _sqlite_report(tmp_path)
        vectors = _vector_count(tmp_path)
        indexed = rep["photo_statuses"].get("indexed", 0)
        print(f"[sigterm] exit code={srv.proc.returncode}; state: {rep}; vectors={vectors}")
        assert rep["integrity"] == "ok" and _corrupt_cache_files(tmp_path) == []
        assert sum(vectors.values()) == indexed, "vectors lost despite a graceful SIGTERM shutdown"
        # uvicorn waits for the in-flight scan instead of cancelling it; stop.sh only grants 5 s before SIGKILL.
        assert exited <= 5.0, (
            f"shutdown waited {exited:.1f}s for the running job to finish; stop.sh sends SIGKILL after 5 s, "
            "so any real-world scan is hard-killed (vectors lost, job left 'running')"
        )
    finally:
        srv.stop()


# ---------------------------------------------------------------------------------------------- #
# 3. SIGKILL while a large upload is being written -> partial file must not survive as a "photo"
# ---------------------------------------------------------------------------------------------- #
def test_sigkill_during_large_upload_write_leaves_no_partial_file(tmp_path: Path) -> None:
    srv = Server(tmp_path)
    payload_size = 300 * 1024 * 1024
    try:
        baseline = srv.rss_mib()
        result: dict = {}

        def upload() -> None:
            def body():
                chunk = b"\x49\x49\x2a\x00" + os.urandom(64)  # TIFF-like header + noise
                chunk = (chunk * 4096)[: 1024 * 1024]
                sent = 0
                yield b"--audit\r\nContent-Disposition: form-data; name=\"files\"; filename=\"pano.tif\"\r\nContent-Type: image/tiff\r\n\r\n"
                while sent < payload_size:
                    yield chunk
                    sent += len(chunk)
                yield b"\r\n--audit--\r\n"

            try:
                r = httpx.post(
                    f"{srv.base}/api/v1/studio/upload",
                    content=body(),
                    headers={"Content-Type": "multipart/form-data; boundary=audit"},
                    timeout=120,
                )
                result["status"] = r.status_code
            except Exception as exc:  # noqa: BLE001
                result["error"] = type(exc).__name__

        th = threading.Thread(target=upload, daemon=True)
        th.start()
        # The server first buffers the whole body in RAM (RSS +file size), then writes it to disk.
        # Kill shortly after buffering completes, i.e. while `write_bytes` is in progress.
        assert wait_until(lambda: srv.rss_mib() - baseline > payload_size / 1024 / 1024 * 0.95, timeout=60), (
            f"RSS never rose (baseline={baseline:.0f}MiB, now={srv.rss_mib():.0f}MiB)"
        )
        peak = srv.rss_mib()
        time.sleep(0.12)
        srv.signal(signal.SIGKILL)
        srv.wait_exit(10)
        th.join(30)
    finally:
        srv.stop()

    lib_files = [p for p in tmp_path.glob("data/db/library/**/*") if p.is_file()]
    sizes = [p.stat().st_size for p in lib_files]
    print(f"\n[upload-kill] peak RSS during upload={peak:.0f} MiB for a 300 MiB file; files left in library: {[(p.name, p.stat().st_size) for p in lib_files]}")
    assert all(s == payload_size or s == 0 for s in sizes), "a truncated upload was left on disk under its final name"

    srv2 = Server(tmp_path)
    try:
        _start_scan(srv2, tmp_path / "data" / "db" / "library")
        time.sleep(3)
        items = httpx.get(f"{srv2.base}/api/v1/studio/photos", timeout=10).json()["items"]
        print(f"[upload-kill] after restart+scan: {[(it['file_name'], it['ai_status']) for it in items]}")
    finally:
        srv2.stop()


# ---------------------------------------------------------------------------------------------- #
# 4. Large upload: server memory and responsiveness of other requests while the write happens
# ---------------------------------------------------------------------------------------------- #
def test_large_upload_memory_and_event_loop_responsiveness(tmp_path: Path) -> None:
    srv = Server(tmp_path)
    payload_size = 250 * 1024 * 1024
    try:
        baseline = srv.rss_mib()
        peak = {"v": baseline}
        stop = threading.Event()

        def sampler() -> None:
            while not stop.is_set():
                peak["v"] = max(peak["v"], srv.rss_mib())
                time.sleep(0.02)

        latencies: list[float] = []

        def prober() -> None:
            while not stop.is_set():
                t0 = time.monotonic()
                try:
                    httpx.get(f"{srv.base}/api/v1/health", timeout=30)
                    latencies.append(time.monotonic() - t0)
                except Exception:  # noqa: BLE001
                    latencies.append(30.0)
                time.sleep(0.1)

        ts = threading.Thread(target=sampler, daemon=True); ts.start()
        tp = threading.Thread(target=prober, daemon=True); tp.start()

        def body():
            chunk = (b"\x49\x49\x2a\x00" + os.urandom(64)) * 16384  # 1 MiB
            yield b"--audit\r\nContent-Disposition: form-data; name=\"files\"; filename=\"big.tif\"\r\nContent-Type: image/tiff\r\n\r\n"
            for _ in range(payload_size // len(chunk)):
                yield chunk
            yield b"\r\n--audit--\r\n"

        t0 = time.monotonic()
        r = httpx.post(f"{srv.base}/api/v1/studio/upload", content=body(), headers={"Content-Type": "multipart/form-data; boundary=audit"}, timeout=180)
        elapsed = time.monotonic() - t0
        stop.set(); ts.join(2); tp.join(2)
        print(
            f"\n[upload-mem] 250 MiB upload: HTTP {r.status_code} in {elapsed:.1f}s; server RSS baseline={baseline:.0f} MiB, "
            f"peak={peak['v']:.0f} MiB (+{peak['v'] - baseline:.0f} MiB); concurrent /health latency p50={np.percentile(latencies, 50) * 1000:.0f} ms, "
            f"max={max(latencies) * 1000:.0f} ms"
        )
        assert r.status_code == 200, r.text[:200]
        assert peak["v"] - baseline < payload_size / 1024 / 1024, "server buffers the whole upload in RAM instead of streaming it to disk"
        assert max(latencies) < 1.0, "event loop stalled while the upload was written to disk"
    finally:
        srv.stop()
