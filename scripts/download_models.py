#!/usr/bin/env python3
"""Download ONNX weights and tokenizers/configs for active models (with HF mirror fallback)."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config


def _probe_remote_size(client: httpx.Client, url: str) -> tuple[int, bool, int]:
    """Probe total file size and Range support using a 1-byte Range GET."""
    with client.stream("GET", url, headers={"Range": "bytes=0-0"}) as resp:
        status = resp.status_code
        if status == 404:
            return 0, False, 404
        resp.raise_for_status()
        cr = resp.headers.get("Content-Range", "")
        if status == 206 and "/" in cr:
            total = int(cr.split("/")[-1])
            return total, True, 206
        total = int(resp.headers.get("Content-Length") or 0)
        return total, False, status


def _parallel_range_download(url: str, dest: Path, total_size: int, workers: int = 12) -> None:
    """High-speed multi-connection HTTP Range downloader using os.pwrite."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    meta = dest.with_suffix(dest.suffix + ".part.json")

    chunk_size = 4 * 1024 * 1024  # 4 MiB chunks
    num_chunks = math.ceil(total_size / chunk_size)
    done_chunks: set[int] = set()

    # Reuse any contiguous prefix already downloaded by a prior single-stream run!
    if tmp.exists() and not meta.exists():
        contiguous = tmp.stat().st_size
        full_prefix_chunks = contiguous // chunk_size
        done_chunks = set(range(full_prefix_chunks))
    elif tmp.exists() and meta.exists():
        try:
            saved = json.loads(meta.read_text(encoding="utf-8"))
            if saved.get("total_size") == total_size and saved.get("chunk_size") == chunk_size:
                done_chunks = set(saved.get("done", []))
        except Exception:
            done_chunks = set()

    fd = os.open(str(tmp), os.O_CREAT | os.O_RDWR, 0o664)
    os.ftruncate(fd, total_size)

    lock = threading.Lock()
    bytes_done = sum(
        min(chunk_size, total_size - idx * chunk_size) for idx in done_chunks
    )
    t_start = time.monotonic()
    last_log = [t_start]

    def _save_progress() -> None:
        meta.write_text(
            json.dumps(
                {"total_size": total_size, "chunk_size": chunk_size, "done": sorted(done_chunks)}
            ),
            encoding="utf-8",
        )

    def _fetch_chunk(c_idx: int) -> int:
        nonlocal bytes_done
        start = c_idx * chunk_size
        end = min(total_size - 1, start + chunk_size - 1)
        expected = end - start + 1
        timeout = httpx.Timeout(connect=20.0, read=45.0, write=20.0, pool=20.0)

        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                with httpx.Client(follow_redirects=True, timeout=timeout) as c:
                    with c.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as r:
                        r.raise_for_status()
                        if r.status_code != 206:
                            raise RuntimeError(f"Expected 206 Partial Content, got {r.status_code}")
                        offset = start
                        got = 0
                        for piece in r.iter_bytes(chunk_size=262144):
                            os.pwrite(fd, piece, offset)
                            offset += len(piece)
                            got += len(piece)
                            with lock:
                                bytes_done += len(piece)
                                now = time.monotonic()
                                if now - last_log[0] >= 4.0:
                                    elapsed = max(0.1, now - t_start)
                                    pct = bytes_done * 100.0 / total_size
                                    mbps = (bytes_done / 1024 / 1024) / elapsed
                                    print(
                                        f"    ... {dest.name}: {bytes_done / 1024 / 1024:.1f} / "
                                        f"{total_size / 1024 / 1024:.1f} MiB ({pct:.1f}%, avg {mbps:.2f} MiB/s)",
                                        flush=True,
                                    )
                                    last_log[0] = now
                        if got != expected:
                            raise RuntimeError(f"Short chunk {c_idx}: got {got}/{expected}")
                        with lock:
                            done_chunks.add(c_idx)
                            _save_progress()
                        return got
            except Exception as exc:
                last_exc = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"Chunk {c_idx} ({start}-{end}) failed after retries: {last_exc}")

    try:
        pending = [i for i in range(num_chunks) if i not in done_chunks]
        if pending:
            with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                futs = [pool.submit(_fetch_chunk, i) for i in pending]
                for fut in as_completed(futs):
                    fut.result()
    finally:
        os.close(fd)

    tmp.rename(dest)
    if meta.exists():
        meta.unlink(missing_ok=True)


def _download_url_with_mirror(url: str, dest: Path, allow_404: bool = False) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest}", flush=True)
        return True

    urls_to_try = [url]
    if "huggingface.co" in url:
        mirror_base = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
        mirror_url = url.replace("https://huggingface.co", mirror_base)
        urls_to_try = [mirror_url, mirror_url, url]

    last_err: Exception | None = None
    timeout = httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0)

    for attempt_idx, candidate in enumerate(urls_to_try, 1):
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                total_size, supports_range, code = _probe_remote_size(client, candidate)
                if code == 404 and allow_404:
                    return False
                if supports_range and total_size >= 4 * 1024 * 1024:
                    print(
                        f"  [parallel-12x #{attempt_idx}] {candidate} -> {dest.name} ({total_size / 1024 / 1024:.2f} MiB)",
                        flush=True,
                    )
                    _parallel_range_download(candidate, dest, total_size, workers=12)
                    print(f"  [ok] {dest} ({dest.stat().st_size / 1024 / 1024:.2f} MiB)", flush=True)
                    return True

                # Small files (< 4 MiB): fast single-request fetch
                tmp = dest.with_suffix(dest.suffix + ".part")
                print(f"  [downloading #{attempt_idx}] {candidate} -> {dest.name}", flush=True)
                with client.stream("GET", candidate) as resp:
                    if resp.status_code == 404 and allow_404:
                        return False
                    resp.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=262144):
                            f.write(chunk)
                tmp.rename(dest)
                print(f"  [ok] {dest} ({dest.stat().st_size / 1024:.1f} KiB)", flush=True)
                return True
        except Exception as exc:
            last_err = exc
            print(f"  [retry] failed from {candidate}: {exc}", flush=True)
            time.sleep(2.0)

    if allow_404:
        return False
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def fetch_safetensors_logit_calibration(hf_model_id: str, target_dir: Path) -> None:
    """Fetch exact learned logit_scale & logit_bias scalars (~64KB HTTP Range read) from model.safetensors."""
    cal_path = target_dir / "logit_calibration.json"
    if cal_path.exists():
        print(f"  [cached] {cal_path}")
        return

    endpoints = [os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"), "https://huggingface.co"]
    for ep in endpoints:
        url = f"{ep.rstrip('/')}/{hf_model_id}/resolve/main/model.safetensors"
        try:
            with httpx.Client(follow_redirects=True, timeout=30.0) as client:
                r0 = client.get(url, headers={"Range": "bytes=0-131071"})
                if r0.status_code not in (200, 206):
                    continue
                buf = r0.content
                header_len = struct.unpack("<Q", buf[:8])[0]
                if 8 + header_len <= len(buf):
                    header_bytes = buf[8 : 8 + header_len]
                else:
                    rh = client.get(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"})
                    rh.raise_for_status()
                    header_bytes = rh.content
                header = json.loads(header_bytes.decode("utf-8"))

                scalars: dict[str, float] = {}
                for tname in ("logit_scale", "logit_bias"):
                    if tname not in header:
                        raise KeyError(f"{tname} not in safetensors header")
                    meta = header[tname]
                    dtype = meta["dtype"]
                    s_off, e_off = meta["data_offsets"]
                    abs_s = 8 + header_len + int(s_off)
                    abs_e = 8 + header_len + int(e_off) - 1
                    rt = client.get(url, headers={"Range": f"bytes={abs_s}-{abs_e}"})
                    rt.raise_for_status()
                    raw = rt.content
                    if dtype == "F32":
                        val = float(struct.unpack("<f", raw[:4])[0])
                    elif dtype == "F16":
                        val = float(np.frombuffer(raw[:2], dtype="<f2")[0])
                    elif dtype == "BF16":
                        u16 = struct.unpack("<H", raw[:2])[0]
                        val = float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
                    else:
                        raise ValueError(f"Unsupported scalar dtype: {dtype}")
                    scalars[tname] = val

                cal = {
                    "hf_model_id": hf_model_id,
                    "raw_logit_scale": scalars["logit_scale"],
                    "exp_logit_scale": math.exp(scalars["logit_scale"]),
                    "logit_bias": scalars["logit_bias"],
                }
                cal_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
                print(
                    f"  [ok] calibrated SigLIP logits: exp(scale)={cal['exp_logit_scale']:.3f}, "
                    f"bias={cal['logit_bias']:.3f}"
                )
                return
        except Exception as exc:
            print(f"  [note] Range calibration fetch from {ep}: {exc}")


def download_siglip2(model_id: str, pcfg: dict, models_dir: Path) -> Path:
    target_dir = models_dir / model_id
    target_dir.mkdir(parents=True, exist_ok=True)
    repo_id = pcfg["onnx_repo_id"]

    # 1. Config & tokenizer files
    meta_files = [
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "special_tokens_map.json",
    ]
    for fname in meta_files:
        local_meta = target_dir / fname
        if local_meta.exists() and local_meta.stat().st_size > 0:
            continue
        _download_url_with_mirror(
            f"https://huggingface.co/{repo_id}/resolve/main/{fname}",
            local_meta,
            allow_404=True,
        )

    # 2. Vision & Text ONNX files (direct HTTP Range-resumable mirror stream without hf-xet hang!)
    for primary_key, fallback_key in [
        ("vision_onnx_file", "vision_onnx_fallback"),
        ("text_onnx_file", "text_onnx_fallback"),
    ]:
        candidates = [c for c in (pcfg.get(primary_key), pcfg.get(fallback_key)) if c]
        downloaded = False
        for rel_file in candidates:
            local_f = target_dir / rel_file
            ok = _download_url_with_mirror(
                f"https://huggingface.co/{repo_id}/resolve/main/{rel_file}",
                local_f,
                allow_404=True,
            )
            if ok:
                # Also attempt external .onnx_data if present (e.g. for SO400M)
                for data_rel in (rel_file + "_data", rel_file.replace(".onnx", ".onnx_data")):
                    _download_url_with_mirror(
                        f"https://huggingface.co/{repo_id}/resolve/main/{data_rel}",
                        target_dir / data_rel,
                        allow_404=True,
                    )
                downloaded = True
                break
        if not downloaded:
            raise RuntimeError(f"Could not download ONNX file {candidates} from {repo_id}")

    if pcfg.get("hf_model_id"):
        fetch_safetensors_logit_calibration(pcfg["hf_model_id"], target_dir)

    return target_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Specific model IDs from models.yaml to download (default: active local models)",
    )
    args = parser.parse_args()

    cfg = load_config()
    models_dir = cfg.resolve_path(cfg.runtime["models_dir"])

    target_ids = args.models or [
        cfg.active_models["embedding"],
        cfg.active_models["face"],
        cfg.active_models["text_det"],
    ]

    for mid in target_ids:
        pcfg = cfg.get_provider_cfg_by_id(mid)
        ptype = pcfg["type"]
        print(f"\n=== Preparing model: {mid} (type={ptype}) ===")
        if ptype == "siglip2":
            download_siglip2(mid, pcfg, models_dir)
        elif ptype in ("scrfd", "ppocr_det"):
            dest = models_dir / pcfg["local_subdir"] / pcfg["onnx_filename"]
            _download_url_with_mirror(pcfg["model_url"], dest)
        else:
            print(f"  [skip] {mid} uses external transport ({pcfg.get('transport')})")

    # Also prepare lightweight SFace 128-D model for Studio Person Identity Clustering
    sface_dest = models_dir / "sface" / "face_recognition_sface_2021dec.onnx"
    sibling_sface = Path("/home/nvidia/Desktop/LFM3-Photo-Studio/models/face_recognition_sface_2021dec.onnx")
    if not sface_dest.exists() and sibling_sface.is_file():
        import shutil

        sface_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sibling_sface, sface_dest)
        print(f"\n=== Copied local SFace model -> {sface_dest} ===")
    elif not sface_dest.exists():
        print("\n=== Preparing SFace Person Clustering model ===")
        _download_url_with_mirror(
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
            sface_dest,
        )

    print("\nAll requested models are ready in:", models_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
