"""Shared Single-Context TensorRT 10.3 FP16 Engine Builder & Runner with ONNXRuntime fallback."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np

CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2


class _CudaRuntime:
    """Lightweight ctypes wrapper around libcudart.so.12 sharing a single CUDA context & stream."""

    def __init__(self) -> None:
        candidates = [
            "/usr/local/cuda-12.6/lib64/libcudart.so.12",
            "/usr/local/cuda-12.2/lib64/libcudart.so.12",
            "/usr/local/cuda/lib64/libcudart.so.12",
            "libcudart.so.12",
        ]
        lib = None
        for c in candidates:
            try:
                lib = ctypes.CDLL(c)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("libcudart.so.12 not found")

        self.lib = lib
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int

        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int

        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int

        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int

        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int

        self.lib.cudaMemGetInfo.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.cudaMemGetInfo.restype = ctypes.c_int

        # Use event-driven blocking sync (cudaDeviceScheduleBlockingSync = 0x04) instead of busy-spinning a CPU core
        try:
            self.lib.cudaSetDeviceFlags.argtypes = [ctypes.c_uint]
            self.lib.cudaSetDeviceFlags.restype = ctypes.c_int
            self.lib.cudaSetDeviceFlags(ctypes.c_uint(4))
        except Exception:
            pass

        self.stream = ctypes.c_void_p()
        rc = self.lib.cudaStreamCreate(ctypes.byref(self.stream))
        if rc != 0:
            raise RuntimeError(f"cudaStreamCreate failed: rc={rc}")
        self.lock = threading.RLock()
        self._staged_rgb_token: tuple[int, int, int, int] | None = None

    def stage_rgb_for_preprocess(self, rgb_hwc: np.ndarray) -> bool:
        """Upload uint8 HWC working image to pooled GPU staging buffer ONCE across SCRFD + PP-OCR + SigLIP2."""
        from src.core.hw_accel import get_native_accel

        native = get_native_accel()
        if not native.cuda_preprocess_available():
            return False
        arr = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        token = (id(rgb_hwc), int(arr.ctypes.data), int(arr.shape[1]), int(arr.shape[0]))
        with self.lock:
            if self._staged_rgb_token == token:
                return True
            ok = native.cuda_upload_rgb(arr, int(self.stream.value or 0))
            if ok:
                self._staged_rgb_token = token
            return ok

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        rc = self.lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(max(16, nbytes)))
        if rc != 0:
            raise RuntimeError(f"cudaMalloc({nbytes} bytes) failed: rc={rc}")
        return ptr

    def free(self, ptr: ctypes.c_void_p | None) -> None:
        if ptr and ptr.value:
            self.lib.cudaFree(ptr)

    def memcpy_h2d_async(self, dst_dev: ctypes.c_void_p, src_np: np.ndarray) -> None:
        rc = self.lib.cudaMemcpyAsync(
            dst_dev,
            ctypes.c_void_p(src_np.ctypes.data),
            ctypes.c_size_t(src_np.nbytes),
            CUDA_MEMCPY_HOST_TO_DEVICE,
            self.stream,
        )
        if rc != 0:
            raise RuntimeError(f"cudaMemcpyAsync H2D failed: rc={rc}")

    def memcpy_d2h_async(self, dst_np: np.ndarray, src_dev: ctypes.c_void_p) -> None:
        rc = self.lib.cudaMemcpyAsync(
            ctypes.c_void_p(dst_np.ctypes.data),
            src_dev,
            ctypes.c_size_t(dst_np.nbytes),
            CUDA_MEMCPY_DEVICE_TO_HOST,
            self.stream,
        )
        if rc != 0:
            raise RuntimeError(f"cudaMemcpyAsync D2H failed: rc={rc}")

    def sync(self) -> None:
        rc = self.lib.cudaStreamSynchronize(self.stream)
        if rc != 0:
            raise RuntimeError(f"cudaStreamSynchronize failed: rc={rc}")

    def mem_info_gib(self) -> dict[str, float]:
        free_b = ctypes.c_size_t(0)
        total_b = ctypes.c_size_t(0)
        rc = self.lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
        if rc != 0:
            return {"free_gib": 0.0, "total_gib": 0.0}
        return {
            "free_gib": round(free_b.value / (1024**3), 2),
            "total_gib": round(total_b.value / (1024**3), 2),
        }


_SHARED_CUDA: _CudaRuntime | None = None
_SHARED_TRT_RUNTIME: Any = None
_SHARED_TRT_LOGGER: Any = None
_INIT_LOCK = threading.Lock()


def get_shared_cuda() -> _CudaRuntime:
    global _SHARED_CUDA
    with _INIT_LOCK:
        if _SHARED_CUDA is None:
            _SHARED_CUDA = _CudaRuntime()
        return _SHARED_CUDA


def _get_shared_trt() -> tuple[Any, Any]:
    global _SHARED_TRT_LOGGER, _SHARED_TRT_RUNTIME
    import tensorrt as trt

    with _INIT_LOCK:
        if _SHARED_TRT_LOGGER is None:
            _SHARED_TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
            _SHARED_TRT_RUNTIME = trt.Runtime(_SHARED_TRT_LOGGER)
        return _SHARED_TRT_LOGGER, _SHARED_TRT_RUNTIME


@dataclass
class _PooledGpuBuffer:
    ptr: ctypes.c_void_p
    capacity: int


class TRTEngineSession:
    """TensorRT 10.3 GPU inference session sharing the global single CUDA context."""

    def __init__(self, engine_path: Path) -> None:
        import tensorrt as trt

        self.trt = trt
        self.cuda = get_shared_cuda()
        _, runtime = _get_shared_trt()

        engine_bytes = engine_path.read_bytes()
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Failed to create TensorRT execution context: {engine_path}")

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.tensor_dtypes: dict[str, np.dtype] = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            self.tensor_dtypes[name] = dtype
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self._buffers: dict[str, _PooledGpuBuffer] = {}

    def _ensure_buffer(self, name: str, nbytes: int) -> ctypes.c_void_p:
        existing = self._buffers.get(name)
        if existing is not None and existing.capacity >= nbytes:
            return existing.ptr
        if existing is not None:
            self.cuda.free(existing.ptr)
        # Allocate with slight headroom for dynamic batch sizes to minimize reallocations
        alloc_size = max(nbytes, 1024)
        ptr = self.cuda.malloc(alloc_size)
        self._buffers[name] = _PooledGpuBuffer(ptr=ptr, capacity=alloc_size)
        return ptr

    def run(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        with self.cuda.lock:
            staged_inputs: list[tuple[str, np.ndarray]] = []
            for name in self.input_names:
                if name not in feed:
                    raise KeyError(f"Missing required TensorRT input '{name}'")
                arr = np.ascontiguousarray(feed[name], dtype=self.tensor_dtypes[name])
                if not self.context.set_input_shape(name, tuple(int(x) for x in arr.shape)):
                    raise RuntimeError(f"Invalid shape {arr.shape} for TensorRT input '{name}'")
                ptr = self._ensure_buffer(name, arr.nbytes)
                self.context.set_tensor_address(name, int(ptr.value))
                staged_inputs.append((name, arr))

            host_outputs: dict[str, np.ndarray] = {}
            for name in self.output_names:
                shape = tuple(int(x) for x in self.context.get_tensor_shape(name))
                if any(dim < 0 for dim in shape):
                    raise RuntimeError(f"Unresolved dynamic output shape {shape} for '{name}'")
                out_arr = np.empty(shape, dtype=self.tensor_dtypes[name])
                ptr = self._ensure_buffer(name, out_arr.nbytes)
                self.context.set_tensor_address(name, int(ptr.value))
                host_outputs[name] = out_arr

            for name, arr in staged_inputs:
                self.cuda.memcpy_h2d_async(self._buffers[name].ptr, arr)

            stream_handle = int(self.cuda.stream.value or 0)
            ok = self.context.execute_async_v3(stream_handle)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")

            for name, out_arr in host_outputs.items():
                self.cuda.memcpy_d2h_async(out_arr, self._buffers[name].ptr)

            self.cuda.sync()

            return {
                name: (arr.astype(np.float32) if arr.dtype == np.float16 else arr)
                for name, arr in host_outputs.items()
            }

    def run_device_populated(
        self,
        input_name: str,
        input_shape: tuple[int, ...],
        populate_fn: Callable[[int, bool, int], bool],
    ) -> dict[str, np.ndarray] | None:
        """
        Zero-H2D-float-copy execution: `populate_fn(dst_dev_ptr, is_fp16, stream_handle)` writes
        normalized input tensor directly on GPU into TensorRT's pooled input device buffer.
        """
        with self.cuda.lock:
            if input_name not in self.tensor_dtypes:
                return None
            in_dtype = self.tensor_dtypes[input_name]
            shape_tup = tuple(int(x) for x in input_shape)
            if not self.context.set_input_shape(input_name, shape_tup):
                raise RuntimeError(f"Invalid shape {shape_tup} for TensorRT input '{input_name}'")

            elem_count = 1
            for d in shape_tup:
                elem_count *= d
            in_nbytes = elem_count * int(in_dtype.itemsize)
            in_ptr = self._ensure_buffer(input_name, in_nbytes)
            self.context.set_tensor_address(input_name, int(in_ptr.value))

            host_outputs: dict[str, np.ndarray] = {}
            for name in self.output_names:
                shape = tuple(int(x) for x in self.context.get_tensor_shape(name))
                if any(dim < 0 for dim in shape):
                    raise RuntimeError(f"Unresolved dynamic output shape {shape} for '{name}'")
                out_arr = np.empty(shape, dtype=self.tensor_dtypes[name])
                ptr = self._ensure_buffer(name, out_arr.nbytes)
                self.context.set_tensor_address(name, int(ptr.value))
                host_outputs[name] = out_arr

            stream_handle = int(self.cuda.stream.value or 0)
            is_fp16 = in_dtype == np.dtype(np.float16)
            if not populate_fn(int(in_ptr.value), is_fp16, stream_handle):
                return None

            ok = self.context.execute_async_v3(stream_handle)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")

            for name, out_arr in host_outputs.items():
                self.cuda.memcpy_d2h_async(out_arr, self._buffers[name].ptr)

            self.cuda.sync()

            return {
                name: (arr.astype(np.float32) if arr.dtype == np.float16 else arr)
                for name, arr in host_outputs.items()
            }

    def close(self) -> None:
        with self.cuda.lock:
            for buf in self._buffers.values():
                self.cuda.free(buf.ptr)
            self._buffers.clear()
            self.context = None
            self.engine = None


def build_trt_engine_from_onnx(
    *,
    onnx_path: Path,
    engine_path: Path,
    input_profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]],
    fp16: bool = True,
    workspace_mb: int = 512,
) -> Path:
    """Compile ONNX model to TensorRT 10.3 FP16 serialized engine on Orin GPU."""
    import tensorrt as trt

    if engine_path.exists() and engine_path.stat().st_size > 1024:
        return engine_path

    # Ensure shared CUDA context is initialized first
    get_shared_cuda()
    logger, _ = _get_shared_trt()

    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    # parse_from_file automatically resolves external .onnx_data files in the same directory!
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_path}:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        name = inp.name
        if name in input_profiles:
            min_s, opt_s, max_s = input_profiles[name]
            profile.set_shape(name, min_s, opt_s, max_s)
        else:
            raw_shape = tuple(1 if d < 0 else int(d) for d in inp.shape)
            profile.set_shape(name, raw_shape, raw_shape, raw_shape)
    config.add_optimization_profile(profile)

    serialized = None
    print(
        f"  [TensorRT] 正在编译 Jetson GPU FP16 引擎: {onnx_path.name} -> {engine_path.name} "
        f"(首次编译约需数分钟，完成后永久缓存，请稍候...)",
        flush=True,
    )
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build engine for {onnx_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = engine_path.with_suffix(".engine.part")
    tmp_path.write_bytes(bytes(serialized))
    tmp_path.rename(engine_path)
    print(
        f"  [TensorRT] 引擎编译完成: {engine_path.name} ({engine_path.stat().st_size / 1024 / 1024:.1f} MiB)",
        flush=True,
    )
    return engine_path


class UnifiedModelSession:
    """Transparently wraps TensorRT 10.3 FP16 GPU engine with automatic ONNXRuntime fallback."""

    def __init__(
        self,
        *,
        onnx_path: Path,
        prefer_tensorrt: bool = True,
        fp16: bool = True,
        input_profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] | None = None,
        engine_tag: str = "default",
        workspace_mb: int = 1024,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.backend = "onnxruntime"
        self._trt_sess: TRTEngineSession | None = None
        self._ort_sess: Any = None
        self._ort_input_types: dict[str, np.dtype] = {}

        if prefer_tensorrt:
            prec = "fp16" if fp16 else "fp32"
            try:
                import tensorrt as trt

                ver_parts = trt.__version__.split(".")
                ver_tag = f"{ver_parts[0]}{ver_parts[1]}" if len(ver_parts) >= 2 else "trt"
                engine_path = self.onnx_path.with_suffix(f".trt{ver_tag}_{prec}_{engine_tag}.engine")
                build_trt_engine_from_onnx(
                    onnx_path=self.onnx_path,
                    engine_path=engine_path,
                    input_profiles=input_profiles or {},
                    fp16=fp16,
                    workspace_mb=workspace_mb,
                )
                self._trt_sess = TRTEngineSession(engine_path)
                self.backend = f"tensorrt_{prec}"
            except Exception as exc:
                print(f"[UnifiedModelSession] TensorRT fallback to ONNXRuntime for {onnx_path.name}: {exc}")
                self._trt_sess = None

        if self._trt_sess is None:
            import onnxruntime as ort

            if hasattr(ort, "set_default_logger_severity"):
                ort.set_default_logger_severity(3)
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.intra_op_num_threads = 4
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            self._ort_sess = ort.InferenceSession(
                str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            for inp in self._ort_sess.get_inputs():
                if "float16" in inp.type:
                    self._ort_input_types[inp.name] = np.dtype(np.float16)
                elif "int64" in inp.type:
                    self._ort_input_types[inp.name] = np.dtype(np.int64)
                elif "int32" in inp.type:
                    self._ort_input_types[inp.name] = np.dtype(np.int32)
                else:
                    self._ort_input_types[inp.name] = np.dtype(np.float32)

    @property
    def input_names(self) -> list[str]:
        if self._trt_sess is not None:
            return self._trt_sess.input_names
        return [i.name for i in self._ort_sess.get_inputs()]

    @property
    def output_names(self) -> list[str]:
        if self._trt_sess is not None:
            return self._trt_sess.output_names
        return [o.name for o in self._ort_sess.get_outputs()]

    @property
    def is_tensorrt(self) -> bool:
        return self._trt_sess is not None

    def run_device_populated(
        self,
        input_name: str,
        input_shape: tuple[int, ...],
        populate_fn: Callable[[int, bool, int], bool],
    ) -> dict[str, np.ndarray] | None:
        if self._trt_sess is None:
            return None
        return self._trt_sess.run_device_populated(input_name, input_shape, populate_fn)

    def run(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self._trt_sess is not None:
            return self._trt_sess.run(feed)
        ort_feed = {}
        for k, v in feed.items():
            if k in self._ort_input_types:
                ort_feed[k] = np.ascontiguousarray(v, dtype=self._ort_input_types[k])
        out_names = self.output_names
        outs = self._ort_sess.run(out_names, ort_feed)
        return {
            name: (arr.astype(np.float32) if arr.dtype == np.float16 else arr)
            for name, arr in zip(out_names, outs)
        }

    def close(self) -> None:
        if self._trt_sess is not None:
            self._trt_sess.close()
            self._trt_sess = None
        self._ort_sess = None
