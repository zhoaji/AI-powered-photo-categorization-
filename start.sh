#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

HOST="${HOST:-0.0.0.0}"
# 默认监听 8090 端口（避开本机常驻占用 8080 的 llama-server 服务；可通过 PORT=xxxx 自定义）
PORT="${PORT:-8090}"

# 屏蔽第三方库在 Jetson 无 PyTorch / Tegra SoC 架构下的无关告警（实际 GPU 加速由 TensorRT 承担）
export PYTHONWARNINGS="ignore::UserWarning,ignore::FutureWarning,ignore"
export TRANSFORMERS_VERBOSITY="error"
export TRANSFORMERS_NO_ADVISORY_WARNINGS="1"
export ORT_LOG_SEVERITY_LEVEL="3"
# 限制底层 OpenBLAS/OMP/Rust(LanceDB Tokio/Rayon) 内部隐式线程池扩张，配合 Python 侧核心亲和度保留系统响应核心
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export TOKIO_WORKER_THREADS="${TOKIO_WORKER_THREADS:-2}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-2}"

if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  echo "[ERROR] 未找到虚拟环境 .venv，请先创建虚拟环境并安装依赖。"
  exit 1
fi

if [[ -x "$PROJECT_DIR/scripts/build_hw_accel.sh" ]] && [[ ! -f "$PROJECT_DIR/src/native/liborin_hw_accel.so" \
  || "$PROJECT_DIR/src/native/orin_nvjpg_vic.cpp" -nt "$PROJECT_DIR/src/native/liborin_hw_accel.so" \
  || "$PROJECT_DIR/src/native/orin_cuda_kernels.cu" -nt "$PROJECT_DIR/src/native/liborin_hw_accel.so" \
  || "$PROJECT_DIR/scripts/build_hw_accel.sh" -nt "$PROJECT_DIR/src/native/liborin_hw_accel.so" ]]; then
  echo "[INFO] 正在编译/更新 Jetson Orin 专用硬件加速库 (双核 NVJPG + VIC + CUDA)..."
  "$PROJECT_DIR/scripts/build_hw_accel.sh"
fi

# 首次运行若尚未准备模型权重，则自动拉取并预编译 TensorRT FP16 引擎与提示词向量缓存
ACTIVE_EMB_ID="$("$PROJECT_DIR/.venv/bin/python" -c "from src.core.config import load_config; print(load_config().active_models['embedding'])")"
if [[ ! -f "$PROJECT_DIR/data/models/scrfd_10g/det_10g.onnx" ]] \
  || [[ ! -f "$PROJECT_DIR/data/models/ppocr_v4_det/ch_PP-OCRv4_det_infer.onnx" ]] \
  || [[ ! -f "$PROJECT_DIR/data/models/sface/face_recognition_sface_2021dec.onnx" ]] \
  || [[ ! -d "$PROJECT_DIR/data/models/${ACTIVE_EMB_ID}" ]]; then
  echo "[INFO] 首次启动：正在准备本地视觉 (${ACTIVE_EMB_ID})、人脸、聚类与文本检测模型权重..."
  "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/download_models.py"
fi

if ! compgen -G "$PROJECT_DIR/data/models/${ACTIVE_EMB_ID}/prompt_cache_*.npz" > /dev/null \
  || ! compgen -G "$PROJECT_DIR/data/models/${ACTIVE_EMB_ID}/onnx/*.engine" > /dev/null; then
  echo "[INFO] 正在构建/预热 GPU TensorRT FP16 引擎 (${ACTIVE_EMB_ID}) 并预缓存分类提示词向量（首次编译约需 4~8 分钟，请勿关闭终端）..."
  "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/export_trt.py"
fi

echo "=================================================================="
echo "  NAS Photo Studio · 高精度多标签分类与语义检索工作台已启动!"
echo "  工程目录: $PROJECT_DIR"
echo "  前端界面: http://127.0.0.1:${PORT}"
echo "  接口文档: http://127.0.0.1:${PORT}/docs"
echo "=================================================================="

exec "$PROJECT_DIR/.venv/bin/python" -m uvicorn src.api.main:app --host "$HOST" --port "$PORT" --workers 1
