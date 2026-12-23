"""Optional Lazy-Loaded Gate 3 & 9-Category Assist VLM Verifier (Ollama & OpenAI/llama-server)."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import httpx
from PIL import Image

from src.providers.base import VerifierProvider, VerifierResult

ALLOWED_9_CATEGORIES = (
    "人物",
    "合照",
    "是否手机截图",
    "文档",
    "风景",
    "宠物",
    "植物",
    "天空",
    "旅游照片",
    "美食/饮品",
)


def _pil_to_b64(img: Image.Image, max_edge: int = 512) -> str:
    cp = img.convert("RGB").copy()
    cp.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cp.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(text: str) -> dict[str, Any]:
    """Strip <think>...</think> blocks and markdown code fences before parsing JSON."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class OllamaVLMVerifier(VerifierProvider):
    """
    Supports two local HTTP API styles:
    - api_style="ollama": Ollama /api/chat (with keep_alive='0s' auto-unload)
    - api_style="openai": OpenAI-compatible /v1/chat/completions (e.g. llama-server Qwen3-VL)
    """

    def __init__(self, model_id: str, pcfg: dict[str, Any]) -> None:
        self.model_id = model_id
        self.pcfg = pcfg
        self.api_style = str(pcfg.get("api_style", "ollama")).lower()
        self.endpoint = str(pcfg.get("endpoint", "http://127.0.0.1:11434")).rstrip("/")
        self.model_name = str(pcfg.get("model_name", "qwen3-vl:4b"))
        self.enabled = bool(pcfg.get("enabled", False))
        self.assist_mode = str(pcfg.get("assist_mode", "untagged_and_borderline")).lower()
        self.borderline_conf_thresh = float(pcfg.get("borderline_conf_thresh", 0.72))
        self.keep_alive = str(pcfg.get("keep_alive", "0s"))
        self.timeout_sec = float(pcfg.get("timeout_sec", 45.0))

    def _call_vlm_json(self, prompt: str, img_b64: str) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_sec) as client:
            if self.api_style == "openai":
                payload = {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                                },
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 256,
                }
                resp = client.post(f"{self.endpoint}/v1/chat/completions", json=payload)
                resp.raise_for_status()
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
            else:
                payload = {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                            "images": [img_b64],
                        }
                    ],
                    "format": "json",
                    "stream": False,
                    "keep_alive": self.keep_alive,
                }
                resp = client.post(f"{self.endpoint}/api/chat", json=payload)
                resp.raise_for_status()
                body = resp.json()
                content = body.get("message", {}).get("content", "{}")
        return _extract_json_object(content)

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
        parsed = self._call_vlm_json(prompt, crop_b64)
        return VerifierResult(
            model_id=self.model_id,
            is_real_human=bool(parsed.get("is_real_human", False)),
            entity_type=str(parsed.get("entity_type", "unknown")),
            confidence=float(parsed.get("confidence", 0.5)),
            raw_json=parsed,
        )

    def classify_photo_9cat(
        self, image: Image.Image, context_hints: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        if not self.enabled or self.assist_mode == "off":
            return None

        hints = context_hints or {}
        has_exif = bool(hints.get("has_camera_exif", False))
        hint_line = (
            "元信息提示：该图包含真实相机拍摄 EXIF 参数，通常不是原生手机截图。"
            if has_exif
            else "元信息提示：该图无相机 EXIF 参数（可能是手机截图、社交软件保存图或普通无EXIF图）。"
        )
        prompt = (
            "你是一个高精度本地相册分类审核助手。请严格根据画面内容，从以下 10 个固定标签中选择所有适用的标签（可多选，不适用可返回空数组）：\n"
            "可选标签：人物, 合照, 是否手机截图, 文档, 风景, 宠物, 植物, 天空, 旅游照片, 美食/饮品\n\n"
            "防误判规则：\n"
            "1. 花朵、雕像、玩偶、卡通插画、猴子/猩猩等灵长类，绝不能标为【人物】或【合照】。\n"
            "2. 猴子、猩猩、鹿、大象等动物园/野生动物，绝不能标为家养【宠物】（只有猫、狗、兔、仓鼠、宠物鸟等算宠物）。\n"
            "3. 若画面是【是否手机截图】（含 App 界面、聊天记录、状态栏、网页截屏），通常不要再标【人物/合照/风景/天空/旅游照片/美食/饮品】。\n"
            "4. 【合照】必须有 2 名及以上明显的前景真实人类，忽略远景微小路人。\n"
            "5. 【文档】指纸质合同、发票、收据、书页、笔记、白板、证件、现场拍的 PPT，以及翻拍报纸剪报/书页上的印刷老照片与带图注页面。\n"
            "6. 【植物】以花草、盆栽、树木叶片为主体时标记；【天空】在蓝天白云、晚霞、星空显著时标记。\n"
            "7. 【旅游照片】仅在出现著名景区地标、海岛度假、飞机舷窗、登机牌/车票等明显旅行特征时标记。\n"
            "8. 【美食/饮品】指菜肴、餐点、三明治、甜点、水果、咖啡、茶饮、酒水等食物或饮品主体照片。\n"
            f"{hint_line}\n\n"
            '仅输出 JSON 对象，格式为：{"tags": ["标签1", "标签2"], "is_real_human_present": true/false, "real_human_count": 0, "reason": "简短中文依据", "confidence": 0.0-1.0}'
        )
        img_b64 = _pil_to_b64(image, max_edge=768)
        parsed = self._call_vlm_json(prompt, img_b64)
        raw_tags = parsed.get("tags", [])
        valid_tags = [str(t).strip() for t in raw_tags if str(t).strip() in ALLOWED_9_CATEGORIES]
        return {
            "tags": valid_tags,
            "is_real_human_present": bool(parsed.get("is_real_human_present", False)),
            "real_human_count": int(parsed.get("real_human_count", 0) or 0),
            "reason": str(parsed.get("reason", "")),
            "confidence": float(parsed.get("confidence", 0.84)),
        }

    def unload(self) -> None:
        if not self.enabled or self.api_style != "ollama":
            return
        try:
            with httpx.Client(timeout=5.0) as client:
                client.post(
                    f"{self.endpoint}/api/generate",
                    json={"model": self.model_name, "keep_alive": 0},
                )
        except Exception:
            pass
