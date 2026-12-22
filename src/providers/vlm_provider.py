"""Optional Lazy-Loaded Gate 3 VLM Verifier via Ollama HTTP API (keep_alive=0s auto-unload)."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import httpx
from PIL import Image

from src.providers.base import VerifierProvider, VerifierResult


def _pil_to_b64(img: Image.Image, max_edge: int = 512) -> str:
    cp = img.convert("RGB").copy()
    cp.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cp.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OllamaVLMVerifier(VerifierProvider):
    """
    Adjudicates the 1%~3% ambiguous Gate 2 face crops using a local VLM via Ollama,
    immediately unloading VRAM afterward via keep_alive='0s'.
    """

    def __init__(self, model_id: str, pcfg: dict[str, Any]) -> None:
        self.model_id = model_id
        self.pcfg = pcfg
        self.endpoint = str(pcfg.get("endpoint", "http://127.0.0.1:11434")).rstrip("/")
        self.model_name = str(pcfg.get("model_name", "qwen2.5vl:3b"))
        self.enabled = bool(pcfg.get("enabled", False))
        self.keep_alive = str(pcfg.get("keep_alive", "0s"))
        self.timeout_sec = float(pcfg.get("timeout_sec", 45.0))

    def verify_face_crop(
        self, full_image: Image.Image, crop_image: Image.Image
    ) -> VerifierResult:
        if not self.enabled:
            return VerifierResult(
                model_id=self.model_id,
                is_real_human=False,
                entity_type="vlm_disabled_ambiguous",
                confidence=0.0,
                raw_json={"note": "VerifierProvider disabled in models.yaml"},
            )

        crop_b64 = _pil_to_b64(crop_image, max_edge=448)
        prompt = (
            "Inspect this cropped region carefully. Is the main subject a REAL LIVING HUMAN person "
            "(not a flower, not a monkey/ape/animal, not a statue/doll/toy, not an anime/cartoon, "
            "and not a screenshot/printed poster)? "
            'Reply ONLY with JSON: {"is_real_human": true/false, "entity_type": '
            '"human|monkey|animal|flower|statue_or_toy|cartoon_or_screen|other", "confidence": 0.0-1.0}'
        )
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [crop_b64],
                }
            ],
            "format": "json",
            "stream": False,
            "keep_alive": self.keep_alive,
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.endpoint}/api/chat", json=payload)
            resp.raise_for_status()
            body = resp.json()
            content = body.get("message", {}).get("content", "{}")
            parsed = json.loads(content)
            return VerifierResult(
                model_id=self.model_id,
                is_real_human=bool(parsed.get("is_real_human", False)),
                entity_type=str(parsed.get("entity_type", "unknown")),
                confidence=float(parsed.get("confidence", 0.5)),
                raw_json=parsed,
            )

    def unload(self) -> None:
        if not self.enabled:
            return
        try:
            with httpx.Client(timeout=5.0) as client:
                client.post(
                    f"{self.endpoint}/api/generate",
                    json={"model": self.model_name, "keep_alive": 0},
                )
        except Exception:
            pass
