#!/usr/bin/env python3
"""Compile ONNX models into TensorRT 10.3 FP16 engines on Jetson Orin GPU & warm prompt cache."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.providers.registry import ModelRegistry
from src.providers.trt_runner import get_shared_cuda


def main() -> int:
    cfg = load_config()
    reg = ModelRegistry(cfg)
    dummy = Image.new("RGB", (960, 720), (120, 160, 200))

    print("=== Building TensorRT 10.3 FP16 Engines (Shared Single CUDA Context) ===")

    t0 = time.perf_counter()
    emb = reg.get_embedding_provider()
    out = emb.embed_images([dummy])
    print(
        f"[1/3] EmbeddingProvider ({emb.model_id}): backend={getattr(emb, 'vision_backend', 'ok')}, "
        f"dim={out[0].dim}, build+warmup={time.perf_counter() - t0:.2f}s"
    )

    t1 = time.perf_counter()
    face = reg.get_face_provider()
    fsig = face.detect(dummy, cfg.taxonomy["face_gates"]["gate1_geometry"])
    print(
        f"[2/3] FaceProvider ({face.model_id}): backend={getattr(face, 'backend', 'ok')}, "
        f"candidates={len(fsig.candidates)}, build+warmup={time.perf_counter() - t1:.2f}s"
    )

    t2 = time.perf_counter()
    text = reg.get_text_det_provider()
    tsig = text.detect_layout(dummy)
    print(
        f"[3/3] TextDetProvider ({text.model_id}): backend={getattr(text, 'backend', 'ok')}, "
        f"boxes={tsig.box_count}, build+warmup={time.perf_counter() - t2:.2f}s"
    )

    mem = get_shared_cuda().mem_info_gib()
    print(f"\nShared CUDA Unified Memory Free: {mem['free_gib']} GiB / {mem['total_gib']} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
