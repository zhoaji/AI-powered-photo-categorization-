#!/usr/bin/env python3
"""Download ONNX weights and tokenizers/configs for active models (with HF mirror fallback)."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config


def _download_url_with_mirror(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  [cached] {dest}")
        return

    urls_to_try = [url]
    if "huggingface.co" in url:
        mirror_url = url.replace("https://huggingface.co", "https://hf-mirror.com")
        # Prefer mirror first if HF_ENDPOINT is set or try mirror on timeout
        if os.environ.get("HF_ENDPOINT"):
            urls_to_try = [url.replace("https://huggingface.co", os.environ["HF_ENDPOINT"]), url]
        else:
            urls_to_try = [mirror_url, url]

    last_err: Exception | None = None
    for candidate in urls_to_try:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            print(f"  [downloading] {candidate} -> {dest}")
            with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                with client.stream("GET", candidate) as resp:
                    resp.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            f.write(chunk)
            tmp.rename(dest)
            print(f"  [ok] {dest} ({dest.stat().st_size / 1024 / 1024:.2f} MiB)")
            return
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            print(f"  [retry] failed from {candidate}: {exc}")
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
    from huggingface_hub import hf_hub_download

    target_dir = models_dir / model_id
    target_dir.mkdir(parents=True, exist_ok=True)

    repo_id = pcfg["onnx_repo_id"]
    endpoints = [os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"), "https://huggingface.co"]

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
        if (target_dir / fname).exists():
            continue
        for ep in endpoints:
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fname,
                    local_dir=str(target_dir),
                    endpoint=ep,
                )
                break
            except Exception:
                continue

    # 2. Vision & Text ONNX files (prefer fp16 or standard onnx)
    for primary_key, fallback_key in [
        ("vision_onnx_file", "vision_onnx_fallback"),
        ("text_onnx_file", "text_onnx_fallback"),
    ]:
        candidates = [pcfg.get(primary_key), pcfg.get(fallback_key)]
        candidates = [c for c in candidates if c]
        downloaded = False
        for rel_file in candidates:
            local_f = target_dir / rel_file
            if local_f.exists() and local_f.stat().st_size > 1024:
                print(f"  [cached] {local_f}")
                downloaded = True
                break
            for ep in endpoints:
                try:
                    print(f"  [hf_download] {repo_id}/{rel_file} via {ep}")
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=rel_file,
                        local_dir=str(target_dir),
                        endpoint=ep,
                    )
                    # Also attempt external .onnx_data if present (e.g. for SO400M)
                    for ext_suffix in (".onnx_data", "_data"):
                        data_rel = rel_file + ext_suffix if ext_suffix == "_data" else rel_file.replace(".onnx", ".onnx_data")
                        try:
                            hf_hub_download(
                                repo_id=repo_id,
                                filename=data_rel,
                                local_dir=str(target_dir),
                                endpoint=ep,
                            )
                        except Exception:
                            pass
                    downloaded = True
                    break
                except Exception as exc:
                    print(f"  [note] {rel_file} via {ep}: {exc}")
            if downloaded:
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

    print("\nAll requested models are ready in:", models_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
