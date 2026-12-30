"""Jetson Orin NVJPG + VIC + CUDA Hardware Accelerator Wrapper & System-Preserving Thread Governor."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Iterator

import cv2
import numpy as np

# Prevent OpenCV from spawning its own unpinned 8-core internal thread pool inside our pinned worker threads!
try:
    cv2.setNumThreads(1)
except Exception:
    pass

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SO_PATH = _PROJECT_ROOT / "src" / "native" / "liborin_hw_accel.so"
_BUILD_SCRIPT_PATH = _PROJECT_ROOT / "scripts" / "build_hw_accel.sh"


class JetsonNativeAccel:
    """ctypes binding to liborin_hw_accel.so (2x NVJPG + VIC hardware decode/scale + CUDA crop/resize/norm)."""

    def __init__(self, so_path: Path = _DEFAULT_SO_PATH) -> None:
        self.so_path = so_path
        self.lib: ctypes.CDLL | None = None
        self._load_error: str = ""
        self._cpu_fallback_counter = 0
        self._counter_lock = threading.Lock()
        self._nvjpg_tested = False
        self._nvjpg_ok = False
        self._cuda_tested = False
        self._cuda_ok = False
        self._load_library()

    def _try_build_native_so(self) -> None:
        if _BUILD_SCRIPT_PATH.is_file():
            try:
                subprocess.run(
                    ["bash", str(_BUILD_SCRIPT_PATH)],
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=60,
                )
            except Exception:
                pass

    def _load_library(self) -> None:
        if not self.so_path.is_file():
            self._try_build_native_so()

        if not self.so_path.is_file():
            self._load_error = f"Shared library not found: {self.so_path}"
            return

        for attempt in range(2):
            try:
                lib = ctypes.CDLL(str(self.so_path))
                self._load_error = ""
                break
            except OSError as exc:
                self._load_error = str(exc)
                self.lib = None
                if attempt == 0 and _BUILD_SCRIPT_PATH.is_file():
                    # Auto-rebuild once if pre-existing .so came from a mismatched JetPack/CUDA linker state
                    self._try_build_native_so()
                    continue
                return

        try:
            lib.orin_hw_nvjpg_vic_available.argtypes = []
            lib.orin_hw_nvjpg_vic_available.restype = ctypes.c_int

            lib.orin_hw_parse_jpeg_header.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.orin_hw_parse_jpeg_header.restype = ctypes.c_int

            lib.orin_hw_decode_and_scale_jpeg.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.orin_hw_decode_and_scale_jpeg.restype = ctypes.c_int

            lib.orin_hw_get_counters.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.orin_hw_get_counters.restype = None

            lib.orin_set_current_thread_nice.argtypes = [ctypes.c_int]
            lib.orin_set_current_thread_nice.restype = ctypes.c_int

            lib.orin_cuda_preprocess_available.argtypes = []
            lib.orin_cuda_preprocess_available.restype = ctypes.c_int

            lib.orin_cuda_upload_rgb.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.orin_cuda_upload_rgb.restype = ctypes.c_int

            lib.orin_cuda_crop_resize_norm_to_device.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint8,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.orin_cuda_crop_resize_norm_to_device.restype = ctypes.c_int

            lib.orin_cuda_get_preproc_count.argtypes = []
            lib.orin_cuda_get_preproc_count.restype = ctypes.c_uint64

            self.lib = lib
        except OSError as exc:
            self._load_error = str(exc)
            self.lib = None

    def nvjpg_vic_available(self) -> bool:
        if self.lib is None:
            return False
        if not self._nvjpg_tested:
            with self._counter_lock:
                if not self._nvjpg_tested:
                    try:
                        self._nvjpg_ok = bool(self.lib.orin_hw_nvjpg_vic_available() == 1)
                    except Exception:
                        self._nvjpg_ok = False
                    self._nvjpg_tested = True
        return self._nvjpg_ok

    def cuda_preprocess_available(self) -> bool:
        if self.lib is None:
            return False
        if not self._cuda_tested:
            with self._counter_lock:
                if not self._cuda_tested:
                    try:
                        self._cuda_ok = bool(self.lib.orin_cuda_preprocess_available() == 1)
                    except Exception:
                        self._cuda_ok = False
                    self._cuda_tested = True
        return self._cuda_ok

    def set_thread_nice(self, nice_val: int) -> None:
        if self.lib is not None and nice_val > 0:
            try:
                self.lib.orin_set_current_thread_nice(int(nice_val))
            except Exception:
                pass

    def record_cpu_decode(self) -> None:
        with self._counter_lock:
            self._cpu_fallback_counter += 1

    def parse_jpeg_header(self, jpg_bytes: bytes) -> tuple[int, int, int]:
        """Fast <0.5us header check returning (rc, raw_w, raw_h). rc == 0 means NVJPG-compatible baseline YCbCr."""
        if self.lib is None or not jpg_bytes:
            return -1, 0, 0
        raw_w = ctypes.c_int(0)
        raw_h = ctypes.c_int(0)
        buf_ptr = ctypes.cast(ctypes.c_char_p(jpg_bytes), ctypes.c_void_p)
        rc = int(
            self.lib.orin_hw_parse_jpeg_header(
                buf_ptr,
                ctypes.c_size_t(len(jpg_bytes)),
                ctypes.byref(raw_w),
                ctypes.byref(raw_h),
            )
        )
        return rc, int(raw_w.value), int(raw_h.value)

    def decode_and_scale_jpeg(
        self,
        jpg_bytes: bytes,
        *,
        exif_orientation: int = 1,
        work_wh: tuple[int, int] | None = None,
        thumb_wh: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None] | None:
        """
        Hardware decode baseline JPEG on 2x NVJPG ASICs and rotate/downscale on VIC ASIC.
        Returns (work_rgb, thumb_rgb) as contiguous uint8 HWC NumPy arrays, or None to trigger CPU fallback.
        """
        if self.lib is None or not jpg_bytes or not self.nvjpg_vic_available():
            return None

        work_arr: np.ndarray | None = None
        work_ptr = ctypes.c_void_p(0)
        ww, wh = 0, 0
        if work_wh is not None:
            ww, wh = int(work_wh[0]), int(work_wh[1])
            if ww < 32 or wh < 32:
                return None
            work_arr = np.empty((wh, ww, 3), dtype=np.uint8)
            work_ptr = ctypes.c_void_p(work_arr.ctypes.data)

        thumb_arr: np.ndarray | None = None
        thumb_ptr = ctypes.c_void_p(0)
        tw, th = 0, 0
        if thumb_wh is not None:
            tw, th = int(thumb_wh[0]), int(thumb_wh[1])
            if tw < 32 or th < 32:
                return None
            thumb_arr = np.empty((th, tw, 3), dtype=np.uint8)
            thumb_ptr = ctypes.c_void_p(thumb_arr.ctypes.data)

        if work_arr is None and thumb_arr is None:
            return None

        in_arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        rc = int(
            self.lib.orin_hw_decode_and_scale_jpeg(
                ctypes.c_void_p(in_arr.ctypes.data),
                ctypes.c_size_t(in_arr.nbytes),
                ctypes.c_int(exif_orientation),
                ctypes.c_int(ww),
                ctypes.c_int(wh),
                work_ptr,
                ctypes.c_int(tw),
                ctypes.c_int(th),
                thumb_ptr,
            )
        )
        if rc != 0:
            return None
        return work_arr, thumb_arr

    def cuda_upload_rgb(self, rgb_hwc: np.ndarray, stream_handle: int = 0) -> bool:
        if self.lib is None or not self.cuda_preprocess_available():
            return False
        arr = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return False
        h, w, _ = arr.shape
        rc = int(
            self.lib.orin_cuda_upload_rgb(
                ctypes.c_void_p(arr.ctypes.data),
                ctypes.c_int(w),
                ctypes.c_int(h),
                ctypes.c_void_p(stream_handle),
            )
        )
        return rc == 0

    def cuda_crop_resize_norm_to_device(
        self,
        *,
        crops_xyxy: np.ndarray,
        dst_rects_xywh: np.ndarray,
        dst_w: int,
        dst_h: int,
        pad_u8: int,
        swap_rb: bool,
        inv_scale: float,
        mean: tuple[float, float, float],
        inv_std: tuple[float, float, float],
        dst_device_ptr: int,
        out_is_fp16: bool,
        stream_handle: int = 0,
    ) -> bool:
        if self.lib is None or not self.cuda_preprocess_available() or dst_device_ptr == 0:
            return False
        crops_c = np.ascontiguousarray(crops_xyxy, dtype=np.float32).reshape(-1, 4)
        rects_c = np.ascontiguousarray(dst_rects_xywh, dtype=np.int32).reshape(-1, 4)
        batch_size = int(crops_c.shape[0])
        if batch_size <= 0 or rects_c.shape[0] != batch_size:
            return False

        rc = int(
            self.lib.orin_cuda_crop_resize_norm_to_device(
                ctypes.c_int(batch_size),
                crops_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rects_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.c_int(dst_w),
                ctypes.c_int(dst_h),
                ctypes.c_uint8(int(pad_u8) & 0xFF),
                ctypes.c_int(1 if swap_rb else 0),
                ctypes.c_float(inv_scale),
                ctypes.c_float(mean[0]),
                ctypes.c_float(mean[1]),
                ctypes.c_float(mean[2]),
                ctypes.c_float(inv_std[0]),
                ctypes.c_float(inv_std[1]),
                ctypes.c_float(inv_std[2]),
                ctypes.c_void_p(dst_device_ptr),
                ctypes.c_int(1 if out_is_fp16 else 0),
                ctypes.c_void_p(stream_handle),
            )
        )
        return rc == 0

    def get_counters(self) -> dict[str, int]:
        hw_ok = ctypes.c_uint64(0)
        hw_fb = ctypes.c_uint64(0)
        cuda_cnt = 0
        if self.lib is not None:
            try:
                self.lib.orin_hw_get_counters(ctypes.byref(hw_ok), ctypes.byref(hw_fb))
                cuda_cnt = int(self.lib.orin_cuda_get_preproc_count())
            except Exception:
                pass
        with self._counter_lock:
            cpu_cnt = self._cpu_fallback_counter
        return {
            "nvjpg_vic_decoded": int(hw_ok.value),
            "nvjpg_fallback_to_cpu": int(hw_fb.value),
            "cpu_simd_decoded": cpu_cnt,
            "cuda_preproc_batches": cuda_cnt,
        }


@dataclass(frozen=True)
class ThreadBudgetPlan:
    total_cores: int
    reserved_system_cores: int
    worker_core_budget: int
    reserved_core_ids: tuple[int, ...]
    worker_core_ids: tuple[int, ...]
    decode_workers: int
    cache_write_workers: int
    inflight_queue_size: int
    worker_nice: int
    hw_enabled: bool
    nvjpg_vic_enabled: bool
    cuda_preprocess_enabled: bool


def compute_thread_budget(runtime_cfg: dict[str, Any] | None = None) -> ThreadBudgetPlan:
    """
    Compute multi-threaded worker & CPU affinity layout that strictly reserves OS/UI/SMB cores
    so the desktop, network mounts, SQLite, and FastAPI web UI never become unresponsive.
    """
    rt = runtime_cfg or {}
    hw_cfg = rt.get("hardware_accel") or {}

    try:
        avail_cores = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cnt = os.cpu_count() or 4
        avail_cores = list(range(cnt))

    total_cores = max(1, len(avail_cores))
    req_reserved = int(hw_cfg.get("reserved_system_cores", 3 if total_cores >= 6 else max(1, total_cores // 3)))
    if total_cores <= 2:
        reserved_n = 1 if total_cores == 2 else 0
    else:
        reserved_n = min(max(1, req_reserved), total_cores - 1)

    # Reserve lower core IDs (CPU 0..reserved_n-1, which handle Linux hardware/network/NVMe IRQs) for OS & Web UI!
    reserved_ids = tuple(avail_cores[:reserved_n])
    worker_ids = tuple(avail_cores[reserved_n:]) if reserved_n < total_cores else tuple(avail_cores)
    budget = max(1, len(worker_ids))

    default_decode = min(4, budget) if budget >= 4 else budget
    req_decode = int(hw_cfg.get("max_decode_workers", default_decode))
    decode_workers = max(1, min(req_decode, budget))

    req_cache = int(hw_cfg.get("cache_write_workers", 2 if budget >= 3 else 1))
    cache_workers = max(1, min(req_cache, max(1, budget - 1 if budget > 1 else 1)))

    queue_sz = max(4, min(32, int(hw_cfg.get("inflight_queue_size", 10))))
    nice_inc = max(0, min(15, int(hw_cfg.get("worker_nice_increment", 5))))

    hw_enabled = bool(hw_cfg.get("enabled", True))
    nvjpg_en = hw_enabled and bool(hw_cfg.get("nvjpg_vic_enabled", True))
    cuda_en = hw_enabled and bool(hw_cfg.get("cuda_preprocess_enabled", True))

    return ThreadBudgetPlan(
        total_cores=total_cores,
        reserved_system_cores=len(reserved_ids),
        worker_core_budget=budget,
        reserved_core_ids=reserved_ids,
        worker_core_ids=worker_ids,
        decode_workers=decode_workers,
        cache_write_workers=cache_workers,
        inflight_queue_size=queue_sz,
        worker_nice=nice_inc,
        hw_enabled=hw_enabled,
        nvjpg_vic_enabled=nvjpg_en,
        cuda_preprocess_enabled=cuda_en,
    )


class SystemThreadGovernor:
    """
    Enforces per-thread CPU core affinity (keeping reserved cores 100% free for OS/UI/FastAPI),
    lower thread scheduling priority (`nice`), and a shared CPU token semaphore across all pools.
    """

    def __init__(self, runtime_cfg: dict[str, Any] | None = None) -> None:
        self.plan = compute_thread_budget(runtime_cfg)
        self._cpu_sem = threading.BoundedSemaphore(self.plan.worker_core_budget)
        self._native = get_native_accel()

    def init_worker_thread(self) -> None:
        """Initializer run inside background worker threads (never touches main Uvicorn/FastAPI thread!)."""
        if self.plan.worker_core_ids and self.plan.reserved_system_cores > 0:
            try:
                os.sched_setaffinity(0, set(self.plan.worker_core_ids))
            except (AttributeError, OSError):
                pass
        if self.plan.worker_nice > 0:
            self._native.set_thread_nice(self.plan.worker_nice)

    @contextmanager
    def cpu_compute_slot(self) -> Iterator[None]:
        """Bound concurrent CPU-intensive software decode / WebP encode operations to worker_core_budget."""
        self._cpu_sem.acquire()
        try:
            yield
        finally:
            self._cpu_sem.release()

    @contextmanager
    def pin_current_thread_temporarily(self) -> Iterator[None]:
        """Temporarily confine a background job thread to worker_core_ids and restore affinity on exit."""
        prev_aff: set[int] | None = None
        if self.plan.worker_core_ids and self.plan.reserved_system_cores > 0:
            try:
                prev_aff = set(os.sched_getaffinity(0))
                os.sched_setaffinity(0, set(self.plan.worker_core_ids))
            except (AttributeError, OSError):
                prev_aff = None
        try:
            yield
        finally:
            if prev_aff:
                try:
                    os.sched_setaffinity(0, prev_aff)
                except (AttributeError, OSError):
                    pass


def atomic_write_webp_array(rgb_arr: np.ndarray, dest: Path, quality: int = 82) -> None:
    """GIL-releasing SIMD WebP encoder via OpenCV libwebp with atomic tmp-file rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp.webp")
    try:
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb_arr, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError(f"cv2.imencode(.webp) failed for {dest}")
        tmp.write_bytes(enc.tobytes())
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class AsyncWebPCacheWriter:
    """
    Background WebP cache persistence pool with backpressure and per-path completion tracking.
    Decouples ~100-340ms WebP compression from NVJPG/VIC decode and TensorRT GPU classification
    while ensuring any reader or job completion cleanly awaits in-flight writes.
    """

    def __init__(self, governor: SystemThreadGovernor) -> None:
        self.governor = governor
        max_w = governor.plan.cache_write_workers
        self._executor = ThreadPoolExecutor(
            max_workers=max_w,
            thread_name_prefix="webp-cache",
            initializer=governor.init_worker_thread,
        )
        # Bound queued unwritten arrays in RAM (at most 16 images ~ 45 MB) so memory never balloons
        self._queue_sem = threading.BoundedSemaphore(max(8, max_w * 8))
        self._lock = threading.Lock()
        self._pending: dict[str, Future[None]] = {}

    def submit_webp(self, rgb_arr: np.ndarray, dest: Path, quality: int = 82) -> Future[None]:
        key = str(dest)
        self._queue_sem.acquire()

        def _task(arr: np.ndarray, target: Path, q: int, k: str) -> None:
            try:
                with self.governor.cpu_compute_slot():
                    atomic_write_webp_array(arr, target, quality=q)
            finally:
                with self._lock:
                    self._pending.pop(k, None)
                self._queue_sem.release()

        with self._lock:
            fut = self._executor.submit(_task, rgb_arr, dest, quality, key)
            self._pending[key] = fut
        return fut

    def is_pending(self, path: str | Path | None) -> bool:
        if not path:
            return False
        with self._lock:
            return str(path) in self._pending

    def wait_for_path(self, path: str | Path | None) -> None:
        if not path:
            return
        with self._lock:
            fut = self._pending.get(str(path))
        if fut is not None:
            fut.result()

    def flush(self) -> None:
        with self._lock:
            futs = list(self._pending.values())
        first_err: BaseException | None = None
        for f in futs:
            try:
                f.result()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def shutdown(self) -> None:
        try:
            self.flush()
        finally:
            self._executor.shutdown(wait=True)


_NATIVE_ACCEL_SINGLETON: JetsonNativeAccel | None = None
_GOVERNOR_LOCK = threading.RLock()
_SHARED_GOVERNOR: SystemThreadGovernor | None = None
_SHARED_CACHE_WRITER: AsyncWebPCacheWriter | None = None


def get_native_accel() -> JetsonNativeAccel:
    global _NATIVE_ACCEL_SINGLETON
    with _GOVERNOR_LOCK:
        if _NATIVE_ACCEL_SINGLETON is None:
            _NATIVE_ACCEL_SINGLETON = JetsonNativeAccel()
        return _NATIVE_ACCEL_SINGLETON


def get_shared_governor_and_writer(
    runtime_cfg: dict[str, Any] | None = None,
) -> tuple[SystemThreadGovernor, AsyncWebPCacheWriter]:
    global _SHARED_GOVERNOR, _SHARED_CACHE_WRITER
    with _GOVERNOR_LOCK:
        if _SHARED_GOVERNOR is None or _SHARED_CACHE_WRITER is None:
            _SHARED_GOVERNOR = SystemThreadGovernor(runtime_cfg)
            _SHARED_CACHE_WRITER = AsyncWebPCacheWriter(_SHARED_GOVERNOR)
        return _SHARED_GOVERNOR, _SHARED_CACHE_WRITER


def wait_for_cached_file(path: str | Path | None) -> None:
    """Wait if an async background WebP cache write is currently in-flight for `path`."""
    if not path:
        return
    writer = _SHARED_CACHE_WRITER
    if writer is not None:
        writer.wait_for_path(path)


def get_hw_accel_status(runtime_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    native = get_native_accel()
    plan = compute_thread_budget(runtime_cfg)
    nvjpg_ready = plan.nvjpg_vic_enabled and native.nvjpg_vic_available()
    cuda_ready = plan.cuda_preprocess_enabled and native.cuda_preprocess_available()
    return {
        "enabled": plan.hw_enabled,
        "native_library_loaded": native.lib is not None,
        "load_error": native._load_error,
        "nvjpg_vic_active": nvjpg_ready,
        "cuda_preprocess_active": cuda_ready,
        "nvjpg_engines": 2 if nvjpg_ready else 0,
        "vic_engine": nvjpg_ready,
        "cpu_threads": {
            "total_cores": plan.total_cores,
            "reserved_system_cores": plan.reserved_system_cores,
            "reserved_core_ids": list(plan.reserved_core_ids),
            "worker_core_budget": plan.worker_core_budget,
            "worker_core_ids": list(plan.worker_core_ids),
            "decode_workers": plan.decode_workers,
            "cache_write_workers": plan.cache_write_workers,
            "inflight_queue_size": plan.inflight_queue_size,
            "worker_nice": plan.worker_nice,
        },
        "counters": native.get_counters(),
    }
