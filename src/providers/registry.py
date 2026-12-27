"""Decoupled Model Provider Registry & Factory driven purely by configs/models.yaml."""

from __future__ import annotations

import threading
from typing import Any

from src.core.config import AppConfig
from src.providers.base import (
    EmbeddingProvider,
    FaceProvider,
    TextDetProvider,
    VerifierProvider,
)
from src.providers.ocr_det_provider import PPOCRDetProvider
from src.providers.scrfd_provider import SCRFDProvider
from src.providers.siglip_provider import SigLIP2Provider
from src.providers.vlm_provider import OllamaVLMVerifier


class ModelRegistry:
    """
    Central lifecycle manager for decoupled model providers.
    All local GPU providers share the single CUDA context in trt_runner.py.
    """

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._embedding_providers: dict[str, EmbeddingProvider] = {}
        self._face_providers: dict[str, FaceProvider] = {}
        self._text_providers: dict[str, TextDetProvider] = {}
        self._verifier_providers: dict[str, VerifierProvider] = {}

    @property
    def models_dir(self):
        return self.cfg.resolve_path(self.cfg.runtime["models_dir"])

    def get_embedding_provider(self, model_id: str | None = None) -> EmbeddingProvider:
        mid = model_id or self.cfg.active_models["embedding"]
        with self._lock:
            if mid not in self._embedding_providers:
                pcfg = self.cfg.get_provider_cfg_by_id(mid)
                ptype = pcfg["type"]
                if ptype == "siglip2":
                    prov = SigLIP2Provider(mid, pcfg, self.models_dir)
                else:
                    raise ValueError(f"Unsupported EmbeddingProvider type: {ptype}")
                # Warm prompt cache and unload Text Tower immediately to save unified memory
                prompts = self.cfg.collect_all_prompts()
                prov.ensure_prompt_cache(prompts, self.cfg.prompt_bank_digest())
                self._embedding_providers[mid] = prov
            return self._embedding_providers[mid]

    def get_face_provider(self, model_id: str | None = None) -> FaceProvider:
        mid = model_id or self.cfg.active_models["face"]
        with self._lock:
            if mid not in self._face_providers:
                pcfg = self.cfg.get_provider_cfg_by_id(mid)
                ptype = pcfg["type"]
                if ptype == "scrfd":
                    self._face_providers[mid] = SCRFDProvider(mid, pcfg, self.models_dir)
                else:
                    raise ValueError(f"Unsupported FaceProvider type: {ptype}")
            return self._face_providers[mid]

    def get_text_det_provider(self, model_id: str | None = None) -> TextDetProvider:
        mid = model_id or self.cfg.active_models["text_det"]
        with self._lock:
            if mid not in self._text_providers:
                pcfg = self.cfg.get_provider_cfg_by_id(mid)
                ptype = pcfg["type"]
                if ptype == "ppocr_det":
                    self._text_providers[mid] = PPOCRDetProvider(mid, pcfg, self.models_dir)
                else:
                    raise ValueError(f"Unsupported TextDetProvider type: {ptype}")
            return self._text_providers[mid]

    def get_verifier_provider(self, model_id: str | None = None) -> VerifierProvider:
        mid = model_id or self.cfg.active_models["verifier"]
        with self._lock:
            if mid not in self._verifier_providers:
                pcfg = self.cfg.get_provider_cfg_by_id(mid)
                ptype = pcfg["type"]
                if ptype == "ollama_vlm":
                    self._verifier_providers[mid] = OllamaVLMVerifier(
                        mid, pcfg, state_dir=self.models_dir
                    )
                else:
                    raise ValueError(f"Unsupported VerifierProvider type: {ptype}")
            return self._verifier_providers[mid]

    def refresh_prompt_caches(self) -> None:
        prompts = self.cfg.collect_all_prompts()
        digest = self.cfg.prompt_bank_digest()
        with self._lock:
            for prov in self._embedding_providers.values():
                prov.ensure_prompt_cache(prompts, digest)

    def unload_all(self) -> None:
        with self._lock:
            for d in (
                self._embedding_providers,
                self._face_providers,
                self._text_providers,
                self._verifier_providers,
            ):
                for prov in d.values():
                    prov.unload()
                d.clear()

    def status_summary(self) -> dict[str, Any]:
        return {
            "active_models": dict(self.cfg.active_models),
            "loaded_embedding_models": {
                k: getattr(v, "vision_backend", "loaded")
                for k, v in self._embedding_providers.items()
            },
            "loaded_face_models": {
                k: getattr(v, "backend", "loaded") for k, v in self._face_providers.items()
            },
            "loaded_text_models": {
                k: getattr(v, "backend", "loaded") for k, v in self._text_providers.items()
            },
        }
