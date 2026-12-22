#!/usr/bin/env python3
"""Throughput, latency, and unified memory benchmark on NVIDIA Jetson Orin 16GB."""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.providers.registry import ModelRegistry
from src.providers.trt_runner import get_shared_cuda


def _rss_mib() -> float:
    # ru_maxrss is in KiB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> int:
    cfg = load_config()
    reg = ModelRegistry(cfg)
    gate1_cfg = cfg.taxonomy["face_gates"]["gate1_geometry"]

    rng = np.random.default_rng(42)
    imgs = [
        Image.fromarray(rng.integers(0, 255, size=(720, 960, 3), dtype=np.uint8))
        for _ in range(16)
    ]

    # Warmup (builds/loads TRT engines)
    emb = reg.get_embedding_provider()
    face = reg.get_face_provider()
    text = reg.get_text_det_provider()
    emb.embed_images(imgs[:2])
    face.detect(imgs[0], gate1_cfg)
    text.detect_layout(imgs[0])

    # 1. Batch Vision Embedding benchmark
    n_runs = 4
    t0 = time.perf_counter()
    for _ in range(n_runs):
        emb.embed_images(imgs)
    emb_total = time.perf_counter() - t0
    emb_ips = (len(imgs) * n_runs) / emb_total

    # 2. Face Detection benchmark
    t1 = time.perf_counter()
    for im in imgs:
        face.detect(im, gate1_cfg)
    face_ms = (time.perf_counter() - t1) * 1000.0 / len(imgs)

    # 3. Text Layout Detection benchmark
    t2 = time.perf_counter()
    for im in imgs:
        text.detect_layout(im)
    text_ms = (time.perf_counter() - t2) * 1000.0 / len(imgs)

    cuda_mem = get_shared_cuda().mem_info_gib()
    rss_gib = _rss_mib() / 1024.0

    print("=== Jetson Orin 16GB Benchmark Report ===")
    print(f"Active Embedding Model : {emb.model_id} ({getattr(emb, 'vision_backend', 'n/a')})")
    print(f"Active Face Model      : {face.model_id} ({getattr(face, 'backend', 'n/a')})")
    print(f"Active TextDet Model   : {text.model_id} ({getattr(text, 'backend', 'n/a')})")
    print(f"Vision Batch Throughput: {emb_ips:.1f} images/sec ({1000.0 / emb_ips:.2f} ms/img)")
    print(f"Face Gate 1 Latency    : {face_ms:.2f} ms/img")
    print(f"TextDet Layout Latency : {text_ms:.2f} ms/img")
    print(f"Process Peak Host RSS  : {rss_gib:.2f} GiB")
    print(f"Unified Memory Free    : {cuda_mem['free_gib']:.2f} GiB / {cuda_mem['total_gib']:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
