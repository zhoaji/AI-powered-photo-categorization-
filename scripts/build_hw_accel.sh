#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NATIVE_DIR="$PROJECT_DIR/src/native"
OUT_SO="$NATIVE_DIR/liborin_hw_accel.so"
BUILD_TMP="$NATIVE_DIR/.build"

mkdir -p "$BUILD_TMP"

NVCC="/usr/local/cuda/bin/nvcc"
CXX="/usr/bin/g++"
MMAPI_INC="/usr/src/jetson_multimedia_api/include"
NVIDIA_LIB="/usr/lib/aarch64-linux-gnu/nvidia"
CUDA_LIB="/usr/local/cuda/lib64"

if [[ ! -x "$NVCC" || ! -d "$MMAPI_INC" || ! -f "$NVIDIA_LIB/libnvbufsurface.so" ]]; then
  echo "[WARN] Jetson Multimedia API / CUDA toolchain not detected; skipping native liborin_hw_accel.so build."
  exit 0
fi

echo "[HW-ACCEL] Compiling Jetson NVJPG + VIC hardware decoder/scaler (orin_nvjpg_vic.cpp)..."
"$CXX" -O3 -std=c++17 -fPIC -Wall -Wextra \
  -DTEGRA_ACCELERATE \
  -I"$MMAPI_INC" \
  -I"$MMAPI_INC/libjpeg-8b" \
  -c "$NATIVE_DIR/orin_nvjpg_vic.cpp" \
  -o "$BUILD_TMP/orin_nvjpg_vic.o"

echo "[HW-ACCEL] Compiling Jetson Orin sm_87 CUDA multi-crop/resize/norm kernels (orin_cuda_kernels.cu)..."
"$NVCC" -O3 -std=c++17 --compiler-options "-fPIC -Wall" \
  -gencode arch=compute_87,code=sm_87 \
  -c "$NATIVE_DIR/orin_cuda_kernels.cu" \
  -o "$BUILD_TMP/orin_cuda_kernels.o"

echo "[HW-ACCEL] Linking $OUT_SO (with DT_RPATH & -Wl,-z,defs strict symbol check)..."
"$CXX" -shared -O3 \
  "$BUILD_TMP/orin_nvjpg_vic.o" \
  "$BUILD_TMP/orin_cuda_kernels.o" \
  -L"$NVIDIA_LIB" \
  -L"$CUDA_LIB" \
  -Wl,--disable-new-dtags \
  -Wl,-z,defs \
  -Wl,-rpath,"$NVIDIA_LIB" \
  -Wl,-rpath,"$CUDA_LIB" \
  -lnvbufsurface -lnvbufsurftransform -lcudart -ldl -lpthread \
  -o "$OUT_SO.tmp"

mv -f "$OUT_SO.tmp" "$OUT_SO"
rm -rf "$BUILD_TMP"
echo "[HW-ACCEL] Built successfully: $OUT_SO"
