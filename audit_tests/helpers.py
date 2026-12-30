"""Shared helpers for the independent audit test-suite (isolated from the project's own tests).

Everything runs against a temporary data directory with scripted (CPU-only) model providers so the
audit never touches GPU models or the real ``data/`` vault.
"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from typing import Any
from typing import Callable

import numpy as np
from fastapi import FastAPI
from PIL import Image

from src.api.main import create_app
from src.core.config import load_config
from src.providers.base import EmbeddingOutput
from tests.test_api_and_hotswap import (
    DummyFaceProvider,
    DummyTextProvider,
    ScriptedEmbeddingProvider,
)


def color_key(mean_rgb) -> tuple[int, int, int]:
    """Coarse 32-wide colour bins; audit fixtures only use channel values of the form 32*k+16."""
    return tuple(int(v) // 32 for v in mean_rgb)


def jpeg_bytes(color: tuple[int, int, int] = (70, 140, 220), size: tuple[int, int] = (640, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def write_jpeg(path: Path, color: tuple[int, int, int] = (70, 140, 220), size: tuple[int, int] = (640, 480)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jpeg_bytes(color, size))
    return path


class ScriptedCountingEmbedding(ScriptedEmbeddingProvider):
    """Scripted provider that counts inference calls, can fail on demand and can be slowed down."""

    def __init__(self, model_id: str, dim: int = 8, prompt_scores: dict[str, float] | None = None) -> None:
        super().__init__(model_id, dim, prompt_scores or {"scenic landscape": 4.3, "delicious food": 4.2})
        self.lock = threading.Lock()
        self.embed_calls = 0
        self.image_calls = 0
        self.per_image_calls: dict[tuple[int, int, int], int] = {}
        self.fail_for_colors: set[tuple[int, int, int]] = set()
        self.fail_times: dict[tuple[int, int, int], int] = {}
        self.delay_sec = 0.0
        self.inflight_peak = 0
        self._inflight = 0

    def embed_images(self, images: list[Image.Image]) -> list[Any]:
        with self.lock:
            self.embed_calls += 1
            self._inflight += 1
            self.inflight_peak = max(self.inflight_peak, self._inflight)
        try:
            if self.delay_sec:
                time.sleep(self.delay_sec)
            outs = []
            for img in images:
                arr = np.asarray(img.convert("RGB"), dtype=np.float32)
                mean_rgb = color_key(arr.mean(axis=(0, 1)))
                with self.lock:
                    self.image_calls += 1
                    self.per_image_calls[mean_rgb] = self.per_image_calls.get(mean_rgb, 0) + 1
                if mean_rgb in self.fail_for_colors or self.fail_times.get(mean_rgb, 0) > 0:
                    with self.lock:
                        if mean_rgb in self.fail_times:
                            self.fail_times[mean_rgb] -= 1
                    raise RuntimeError(f"injected inference failure for {mean_rgb}")
                v = np.zeros(self.embedding_dim, dtype=np.float32)
                v[:3] = mean_rgb
                v[3] = 0.5
                v = v / (np.linalg.norm(v) + 1e-8)
                outs.append(EmbeddingOutput(model_id=self.model_id, dim=self.embedding_dim, vector=v))
            return outs
        finally:
            with self.lock:
                self._inflight -= 1


def _redirect_runtime(cfg, root: Path) -> None:
    cfg.models["runtime"]["data_dir"] = str(root / "data")
    cfg.models["runtime"]["db_path"] = str(root / "data" / "db" / "photos.db")
    cfg.models["runtime"]["lancedb_dir"] = str(root / "data" / "db" / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(root / "data" / "cache_work")
    cfg.models["runtime"]["thumbs_dir"] = str(root / "data" / "thumbs")
    cfg.models["runtime"]["models_dir"] = str(root / "data" / "models")
    cfg.models["active_models"]["embedding"] = "mock_siglip_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_siglip_8d"] = {"type": "siglip2"}
    cfg.models["providers"]["mock_siglip_16d"] = {"type": "siglip2"}
    cfg.models["providers"].setdefault("ollama_vlm_verifier", {"type": "ollama_vlm", "enabled": False})


def install_mocks(app: FastAPI) -> tuple[ScriptedCountingEmbedding, DummyFaceProvider, DummyTextProvider]:
    reg = app.state.registry
    emb = ScriptedCountingEmbedding("mock_siglip_8d", 8)
    emb2 = ScriptedCountingEmbedding("mock_siglip_16d", 16)
    face = DummyFaceProvider("dummy_face")
    text = DummyTextProvider("dummy_text")
    reg._embedding_providers["mock_siglip_8d"] = emb
    reg._embedding_providers["mock_siglip_16d"] = emb2
    reg._face_providers["dummy_face"] = face
    reg._text_providers["dummy_text"] = text
    return emb, face, text


def build_standalone_app(root: Path) -> FastAPI:
    """Single-user (auth disabled) app whose entire data vault lives under ``root``."""
    cfg = load_config()
    _redirect_runtime(cfg, root)
    cfg.ensure_dirs()
    app = create_app(cfg)
    install_mocks(app)
    return app


def build_multiuser_app(root: Path, *, allow_user_upload: bool = True) -> FastAPI:
    cfg = load_config()
    _redirect_runtime(cfg, root)
    cfg.models["auth"] = {
        "enabled": True,
        "force_enabled": True,
        "auth_db_path": str(root / "data" / "auth" / "auth.db"),
        "users_dir": str(root / "data" / "users"),
        "cookie_name": "nps_session",
        "session_ttl_days": 14,
        "registration_mode": "open",
        "allow_user_upload": allow_user_upload,
    }
    cfg.ensure_dirs()
    app = create_app(cfg)
    install_mocks(app)
    return app


def wait_until(pred: Callable[[], bool], timeout: float = 20.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())
