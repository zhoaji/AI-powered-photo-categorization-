"""SigLIP 2 EmbeddingProvider with TensorRT 10.3 FP16 Vision Tower & Startup Prompt Caching."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.providers.base import EmbeddingOutput, EmbeddingProvider
from src.providers.trt_runner import UnifiedModelSession


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-8)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class SigLIP2Provider(EmbeddingProvider):
    """
    Decoupled SigLIP 2 provider:
    - Vision Tower runs on Orin TensorRT 10.3 FP16 inside the shared CUDA context.
    - Text Tower precomputes static taxonomy prompts once on startup, saves .npz cache,
      and immediately unloads to free ~600-800 MB of Jetson unified memory!
    """

    def __init__(self, model_id: str, pcfg: dict[str, Any], models_dir: Path) -> None:
        self.model_id = model_id
        self.pcfg = pcfg
        self.model_dir = models_dir / model_id
        self.input_size = int(pcfg.get("input_size", 224))
        self.embedding_dim = int(pcfg.get("embedding_dim", 768))
        self.batch_size = int(pcfg.get("batch_size", 16))
        self.max_seq_len = int(pcfg.get("max_seq_len", 64))
        self.prefer_tensorrt = bool(pcfg.get("prefer_tensorrt", True))
        self.fp16 = bool(pcfg.get("fp16", True))
        self.unload_text_after_cache = bool(pcfg.get("unload_text_tower_after_cache", True))

        # Read image normalization & SigLIP logit scale/bias from model config files
        self.image_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(1, 3, 1, 1)
        self.image_std = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(1, 3, 1, 1)
        self._load_preprocessor_config()

        # Pretrained SigLIP 2 learned logit scale (~exp(4.7)=112.7) & bias (~-16.8), plus WebLI batch prior offset
        self.logit_scale: float = 112.67
        self.logit_bias: float = -16.77
        self.zero_shot_bias_offset: float = float(pcfg.get("zero_shot_bias_offset", 12.0))
        self._load_logit_calibration()

        self._vision_session: UnifiedModelSession | None = None
        self._text_session: UnifiedModelSession | None = None
        self._tokenizer: Any = None
        self._prompt_cache: dict[str, np.ndarray] = {}

    def _load_preprocessor_config(self) -> None:
        p_file = self.model_dir / "preprocessor_config.json"
        if p_file.exists():
            try:
                data = json.loads(p_file.read_text(encoding="utf-8"))
                if "image_mean" in data:
                    self.image_mean = np.array(data["image_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
                if "image_std" in data:
                    self.image_std = np.array(data["image_std"], dtype=np.float32).reshape(1, 3, 1, 1)
            except Exception:
                pass

    def _load_logit_calibration(self) -> None:
        cal_file = self.model_dir / "logit_calibration.json"
        if cal_file.exists():
            try:
                cal = json.loads(cal_file.read_text(encoding="utf-8"))
                self.logit_scale = float(cal["exp_logit_scale"])
                self.logit_bias = float(cal["logit_bias"])
                return
            except Exception:
                pass

        c_file = self.model_dir / "config.json"
        if c_file.exists():
            try:
                data = json.loads(c_file.read_text(encoding="utf-8"))
                if "exp_logit_scale" in data:
                    self.logit_scale = float(data["exp_logit_scale"])
                if "logit_bias" in data:
                    self.logit_bias = float(data["logit_bias"])
            except Exception:
                pass

    def _resolve_onnx_path(self, primary_key: str, fallback_key: str) -> Path:
        for key in (primary_key, fallback_key):
            rel = self.pcfg.get(key)
            if rel:
                p = self.model_dir / rel
                if p.exists():
                    return p
        raise FileNotFoundError(
            f"ONNX file not found in {self.model_dir} for {primary_key}/{fallback_key}. "
            f"Run scripts/download_models.py first."
        )

    def _get_vision_session(self) -> UnifiedModelSession:
        if self._vision_session is None:
            v_onnx = self._resolve_onnx_path("vision_onnx_file", "vision_onnx_fallback")
            h = self.input_size
            if h >= 384:
                max_b = max(self.batch_size, 4)
                opt_b = min(2, max_b)
            else:
                max_b = max(self.batch_size, 8)
                opt_b = min(4, max_b)
            # Determine actual input tensor name via lightweight onnx header or default 'pixel_values'
            profiles = {
                "pixel_values": ((1, 3, h, h), (opt_b, 3, h, h), (max_b, 3, h, h)),
            }
            self._vision_session = UnifiedModelSession(
                onnx_path=v_onnx,
                prefer_tensorrt=self.prefer_tensorrt,
                fp16=self.fp16,
                input_profiles=profiles,
                engine_tag=f"b{max_b}_{h}",
                workspace_mb=1024,
            )
        return self._vision_session

    def _get_text_session_and_tokenizer(self) -> tuple[UnifiedModelSession, Any]:
        if self._tokenizer is None:
            import os
            import warnings

            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
            warnings.filterwarnings("ignore", message=".*doesn't match a supported version.*")
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        if self._text_session is None:
            t_onnx = self._resolve_onnx_path("text_onnx_file", "text_onnx_fallback")
            # Use ONNXRuntime for one-off text prompt encoding so we don't spend TRT build time/VRAM on Text Tower!
            self._text_session = UnifiedModelSession(
                onnx_path=t_onnx,
                prefer_tensorrt=False,
                fp16=False,
                engine_tag="text",
            )
        return self._text_session, self._tokenizer

    def _unload_text_tower(self) -> None:
        if self._text_session is not None:
            self._text_session.close()
            self._text_session = None
        self._tokenizer = None
        gc.collect()

    def _preprocess_batch(self, images: list[Image.Image]) -> np.ndarray:
        h = self.input_size
        arrs = []
        for img in images:
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            resized = rgb.resize((h, h), Image.Resampling.BICUBIC)
            x = np.asarray(resized, dtype=np.float32) / 255.0
            x = np.transpose(x, (2, 0, 1))  # CHW
            arrs.append(x)
        batch = np.stack(arrs, axis=0)
        batch = (batch - self.image_mean) / self.image_std
        return np.ascontiguousarray(batch, dtype=np.float32)

    @staticmethod
    def _select_pooled_embedding(outputs: dict[str, np.ndarray], expected_dim: int) -> np.ndarray:
        # Prefer explicit normalized/pooled output names
        for preferred in ("image_embeds", "text_embeds", "pooler_output", "embeds"):
            if preferred in outputs and outputs[preferred].ndim == 2:
                return outputs[preferred]
        # Otherwise pick 2D tensor (B, D) matching expected_dim
        for arr in outputs.values():
            if arr.ndim == 2 and arr.shape[-1] == expected_dim:
                return arr
        for arr in outputs.values():
            if arr.ndim == 2:
                return arr
        # Fallback mean pool over sequence length (B, L, D)
        first = next(iter(outputs.values()))
        return first.mean(axis=1)

    def embed_rgb_crops(
        self,
        rgb_hwc: np.ndarray,
        crops_xyxy: list[tuple[int, int, int, int]],
        *,
        use_cuda_preprocess: bool = True,
    ) -> list[EmbeddingOutput]:
        """
        Zero-CPU-crop/resize GPU batched embedding extractor:
        Slices, antialias-resizes to (H, H), and normalizes all regions of `rgb_hwc`
        directly on Orin GPU from the single staged RGB image into TensorRT's FP16 input buffer.
        """
        if not crops_xyxy:
            return []
        rgb = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        sess = self._get_vision_session()
        inp_name = sess.input_names[0]
        h = self.input_size

        if use_cuda_preprocess and sess.is_tensorrt:
            from src.core.hw_accel import get_native_accel
            from src.providers.trt_runner import get_shared_cuda

            cuda = get_shared_cuda()
            native = get_native_accel()
            if cuda.stage_rgb_for_preprocess(rgb):
                m_tup = (
                    float(self.image_mean.flat[0]),
                    float(self.image_mean.flat[1]),
                    float(self.image_mean.flat[2]),
                )
                inv_s = (
                    1.0 / float(self.image_std.flat[0]),
                    1.0 / float(self.image_std.flat[1]),
                    1.0 / float(self.image_std.flat[2]),
                )
                results: list[EmbeddingOutput] = []
                all_ok = True
                for start in range(0, len(crops_xyxy), self.batch_size):
                    chunk_boxes = crops_xyxy[start : start + self.batch_size]
                    b_cnt = len(chunk_boxes)
                    crops_arr = np.array(
                        [[float(x1), float(y1), float(x2), float(y2)] for (x1, y1, x2, y2) in chunk_boxes],
                        dtype=np.float32,
                    )
                    rects_arr = np.tile(np.array([[0, 0, h, h]], dtype=np.int32), (b_cnt, 1))
                    outs = sess.run_device_populated(
                        inp_name,
                        (b_cnt, 3, h, h),
                        lambda d_ptr, is_fp16, stream_h, ca=crops_arr, ra=rects_arr: native.cuda_crop_resize_norm_to_device(
                            crops_xyxy=ca,
                            dst_rects_xywh=ra,
                            dst_w=h,
                            dst_h=h,
                            pad_u8=0,
                            swap_rb=False,
                            inv_scale=1.0 / 255.0,
                            mean=m_tup,
                            inv_std=inv_s,
                            dst_device_ptr=d_ptr,
                            out_is_fp16=is_fp16,
                            stream_handle=stream_h,
                        ),
                    )
                    if outs is None:
                        all_ok = False
                        break
                    pooled = self._select_pooled_embedding(outs, self.embedding_dim)
                    normed = _l2_normalize(pooled.astype(np.float32))
                    for vec in normed:
                        results.append(
                            EmbeddingOutput(
                                model_id=self.model_id,
                                dim=int(vec.shape[0]),
                                vector=vec,
                                logit_scale=self.logit_scale,
                                logit_bias=self.logit_bias,
                            )
                        )
                if all_ok and len(results) == len(crops_xyxy):
                    return results

        # Automatic CPU fallback (e.g. ONNXRuntime CPU backend)
        img_h, img_w = rgb.shape[:2]
        pil_crops: list[Image.Image] = []
        for x1, y1, x2, y2 in crops_xyxy:
            cx1 = max(0, min(img_w - 1, int(x1)))
            cy1 = max(0, min(img_h - 1, int(y1)))
            cx2 = max(cx1 + 1, min(img_w, int(x2)))
            cy2 = max(cy1 + 1, min(img_h, int(y2)))
            pil_crops.append(Image.fromarray(rgb[cy1:cy2, cx1:cx2]))
        return self.embed_images(pil_crops)

    def embed_images(self, images: list[Image.Image]) -> list[EmbeddingOutput]:
        if not images:
            return []
        sess = self._get_vision_session()
        inp_name = sess.input_names[0]
        results: list[EmbeddingOutput] = []

        for start in range(0, len(images), self.batch_size):
            chunk = images[start : start + self.batch_size]
            pixel_values = self._preprocess_batch(chunk)
            outs = sess.run({inp_name: pixel_values})
            pooled = self._select_pooled_embedding(outs, self.embedding_dim)
            normed = _l2_normalize(pooled.astype(np.float32))
            for vec in normed:
                results.append(
                    EmbeddingOutput(
                        model_id=self.model_id,
                        dim=int(vec.shape[0]),
                        vector=vec,
                        logit_scale=self.logit_scale,
                        logit_bias=self.logit_bias,
                    )
                )
        return results

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        # Return directly from memory cache if all prompts are already cached!
        if all(t in self._prompt_cache for t in texts):
            return np.stack([self._prompt_cache[t] for t in texts], axis=0)

        sess, tokenizer = self._get_text_session_and_tokenizer()
        all_vecs: list[np.ndarray] = []
        chunk_size = 32
        # Standard SigLIP / SigLIP 2 prompt template wrapper
        for start in range(0, len(texts), chunk_size):
            batch_texts = [t.lower() for t in texts[start : start + chunk_size]]
            tok = tokenizer(
                batch_texts,
                padding="max_length",
                max_length=self.max_seq_len,
                truncation=True,
                return_tensors="np",
            )
            feed = {}
            for name in sess.input_names:
                if name in tok:
                    feed[name] = tok[name]
                elif name == "attention_mask" and "input_ids" in tok:
                    pad_id = tokenizer.pad_token_id or 0
                    feed[name] = (tok["input_ids"] != pad_id).astype(np.int64)
            outs = sess.run(feed)
            pooled = self._select_pooled_embedding(outs, self.embedding_dim)
            normed = _l2_normalize(pooled.astype(np.float32))
            all_vecs.append(normed)

        mat = np.concatenate(all_vecs, axis=0)
        for t, v in zip(texts, mat):
            self._prompt_cache[t] = v
        return mat

    def ensure_prompt_cache(self, prompts: list[str], digest: str) -> None:
        cache_file = self.model_dir / f"prompt_cache_{digest}.npz"
        if cache_file.exists():
            try:
                data = np.load(cache_file, allow_pickle=False)
                saved_prompts = data["prompts"].tolist()
                saved_vecs = data["vectors"].astype(np.float32)
                if len(saved_prompts) == len(saved_vecs):
                    for p, v in zip(saved_prompts, saved_vecs):
                        self._prompt_cache[str(p)] = v
                    if all(p in self._prompt_cache for p in prompts):
                        return
            except Exception:
                pass

        # Reuse already-encoded prompt vectors from any prior prompt_cache_*.npz so editing
        # a few lines in taxonomy.yaml only encodes the newly added prompt strings!
        for prev_npz in sorted(self.model_dir.glob("prompt_cache_*.npz")):
            try:
                pdata = np.load(prev_npz, allow_pickle=False)
                sp = pdata["prompts"].tolist()
                sv = pdata["vectors"].astype(np.float32)
                if len(sp) == len(sv) and (sv.ndim == 2 and sv.shape[1] == self.embedding_dim):
                    for p, v in zip(sp, sv):
                        if str(p) not in self._prompt_cache:
                            self._prompt_cache[str(p)] = v
            except Exception:
                continue

        missing = [p for p in prompts if p not in self._prompt_cache]
        if missing:
            self.embed_texts(missing)
        mat = np.stack([self._prompt_cache[p] for p in prompts], axis=0)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_file,
            prompts=np.array(prompts, dtype=str),
            vectors=mat,
        )
        if self.unload_text_after_cache:
            self._unload_text_tower()

    def score_image_against_prompts(
        self, image_vec: np.ndarray, prompts: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        if not prompts:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        txt_mat = self.embed_texts(prompts)
        v = np.asarray(image_vec, dtype=np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
        cos_sim = txt_mat @ v  # (N,)
        logits = cos_sim * self.logit_scale + (self.logit_bias + self.zero_shot_bias_offset)
        probs = _sigmoid(logits)
        return logits.astype(np.float32), probs.astype(np.float32)

    @property
    def vision_backend(self) -> str:
        if self._vision_session is None:
            return "unloaded"
        return self._vision_session.backend

    def unload(self) -> None:
        if self._vision_session is not None:
            self._vision_session.close()
            self._vision_session = None
        self._unload_text_tower()
        gc.collect()
