#!/usr/bin/env python3
"""Phase 0 environment & Jetson Orin GPU/TensorRT/Decoder self-check."""

from __future__ import annotations

import ctypes
import io
import os
import platform
import sys
from pathlib import Path


def check_system() -> dict:
    default_cuda = "/usr/local/cuda" if Path("/usr/local/cuda").exists() else "/usr/local/cuda-12.6"
    info = {
        "python": sys.version.split()[0],
        "arch": platform.machine(),
        "cuda_home": os.environ.get("CUDA_HOME", str(Path(default_cuda).resolve())),
    }
    meminfo = Path("/proc/meminfo").read_text()
    for line in meminfo.splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:")):
            k, v = line.split(":", 1)
            info[k] = f"{int(v.strip().split()[0]) / 1024 / 1024:.2f} GiB"
    return info


def check_cuda_runtime() -> dict:
    candidates = [
        "/usr/local/cuda-12.6/lib64/libcudart.so.12",
        "/usr/local/cuda-12.2/lib64/libcudart.so.12",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "libcudart.so.12",
    ]
    cudart = None
    loaded_path = None
    for path in candidates:
        try:
            cudart = ctypes.CDLL(path)
            loaded_path = path
            break
        except OSError:
            continue
    if cudart is None:
        raise RuntimeError("Could not load libcudart.so.12")

    count = ctypes.c_int(0)
    rc = cudart.cudaGetDeviceCount(ctypes.byref(count))
    if rc != 0 or count.value < 1:
        raise RuntimeError(f"cudaGetDeviceCount failed: rc={rc}, count={count.value}")

    rt_ver = ctypes.c_int(0)
    cudart.cudaRuntimeGetVersion(ctypes.byref(rt_ver))

    # Quick GPU malloc/free smoke test on unified memory
    ptr = ctypes.c_void_p()
    rc = cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(4 * 1024 * 1024))
    if rc != 0:
        raise RuntimeError(f"cudaMalloc failed with code {rc}")
    cudart.cudaFree(ptr)

    return {
        "libcudart": loaded_path,
        "device_count": count.value,
        "cuda_runtime_version": rt_ver.value,
        "gpu_malloc_test": "ok",
    }


def check_tensorrt_fp16() -> dict:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    inp = network.add_input("x", trt.DataType.FLOAT, (1, 3, 16, 16))
    identity = network.add_identity(inp)
    network.mark_output(identity.get_output(0))

    config = builder.create_builder_config()
    fp16_supported = builder.platform_has_fast_fp16
    if fp16_supported:
        config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 32 * 1024 * 1024)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build test FP16 serialized network")

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError("TensorRT failed to deserialize test engine")

    return {
        "tensorrt_version": trt.__version__,
        "fast_fp16": fp16_supported,
        "engine_build_smoke_test": "ok",
    }


def check_python_imaging_and_deps() -> dict:
    import blake3
    import cv2
    import exifread
    import fastapi
    import lancedb
    import numpy as np
    import onnxruntime as ort
    import pillow_heif
    import yaml
    from PIL import Image

    pillow_heif.register_heif_opener()

    # Verify OpenCV + NumPy interoperability (previously broken in system Python)
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[16:48, 16:48] = (120, 200, 80)
    resized = cv2.resize(arr, (32, 32), interpolation=cv2.INTER_AREA)
    assert resized.shape == (32, 32, 3)

    # Verify Pillow WebP encode/decode
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="WEBP", quality=82)
    buf.seek(0)
    reloaded = Image.open(buf)
    assert reloaded.size == (64, 64)

    rawpy_status = "not_installed"
    try:
        import rawpy

        rawpy_status = getattr(rawpy, "__version__", "installed")
    except Exception as exc:
        rawpy_status = f"unavailable ({exc})"

    return {
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pillow": Image.__version__,
        "pillow_heif": pillow_heif.__version__,
        "rawpy": rawpy_status,
        "onnxruntime": ort.__version__,
        "ort_providers": ort.get_available_providers(),
        "lancedb": lancedb.__version__,
        "blake3": blake3.__version__,
        "fastapi": fastapi.__version__,
        "exifread": getattr(exifread, "__version__", "installed"),
        "pyyaml": yaml.__version__,
    }


def main() -> int:
    print("=== Phase 0: Jetson Orin Environment Self-Check ===")
    checks = [
        ("System & Unified Memory", check_system),
        ("CUDA 12.6 Runtime", check_cuda_runtime),
        ("TensorRT 10.3 FP16 Engine Builder", check_tensorrt_fp16),
        ("Python Imaging, Vector & ML Stack", check_python_imaging_and_deps),
    ]
    failed = False
    for title, fn in checks:
        try:
            res = fn()
            print(f"\n[PASS] {title}:")
            for k, v in res.items():
                print(f"  - {k}: {v}")
        except Exception as exc:
            failed = True
            print(f"\n[FAIL] {title}: {exc}", file=sys.stderr)

    if failed:
        return 1
    print("\nALL ENVIRONMENT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
