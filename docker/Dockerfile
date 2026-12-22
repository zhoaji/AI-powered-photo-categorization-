# NVIDIA JetPack 6 (L4T R36.4 / CUDA 12.6 / TensorRT 10.3) Production Container
FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda-12.6 \
    HF_ENDPOINT=https://hf-mirror.com

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip python3-venv libheif1 libraw20 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
RUN pip3 install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "numpy>=1.26,<2.0" opencv-python-headless "pillow>=10.3" pillow-heif \
    exifread blake3 pyyaml "pydantic>=2.7" fastapi "uvicorn[standard]" \
    python-multipart httpx onnx onnxruntime transformers tokenizers \
    huggingface-hub safetensors sentencepiece protobuf scikit-learn lancedb rawpy

COPY configs ./configs
COPY src ./src
COPY scripts ./scripts
COPY web ./web

EXPOSE 8080
CMD ["python3", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
