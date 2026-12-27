"""Controllable Fast/Slow Dual-System VLM Verifier & Process/VRAM Lifecycle Manager.

Supports:
1. Web-driven enable/disable with genuine Unified Memory release on Jetson Orin:
   - OpenAI/llama-server (e.g. local LFM3-Omni-2B via scripts/run-model.sh on 127.0.0.1:8080):
     spawns process group on enable if stopped; terminates process group / owned llama-server
     on disable to return ~2.2-3.5 GiB Unified Memory immediately to the OS.
   - Ollama (/api/chat): warms model on enable, sends keep_alive=0 immediate VRAM unload on disable.
2. Selective on-demand VLM classification (never dumps entire library into VLM unless asked):
   - User-triggered on 'untagged' photos or explicitly selected photo_ids.
"""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image

from src.providers.base import VerifierProvider, VerifierResult

ALLOWED_10_CATEGORIES = (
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

# Synonym normalization so compact 2B/3B VLMs (like LFM3-Omni-2B) always map cleanly to taxonomy keys
_VLM_SYNONYM_MAP: dict[str, list[str]] = {
    "人物": ["人物"],
    "单人照片": ["人物"],
    "人像": ["人物"],
    "合照": ["合照", "人物"],
    "人物合照": ["合照", "人物"],
    "多人合照": ["合照", "人物"],
    "是否手机截图": ["是否手机截图"],
    "手机截图": ["是否手机截图"],
    "截图": ["是否手机截图"],
    "屏幕截图": ["是否手机截图"],
    "文档": ["文档"],
    "文档资料": ["文档"],
    "票据": ["文档"],
    "风景": ["风景"],
    "风景照片": ["风景"],
    "自然风光": ["风景"],
    "建筑街景": ["风景"],
    "宠物": ["宠物"],
    "宠物动物": ["宠物"],
    "植物": ["植物"],
    "花草植物": ["植物"],
    "天空": ["天空"],
    "旅游照片": ["旅游照片"],
    "旅行": ["旅游照片"],
    "旅游": ["旅游照片"],
    "美食/饮品": ["美食/饮品"],
    "美食饮品": ["美食/饮品"],
    "美食餐饮": ["美食/饮品"],
    "美食": ["美食/饮品"],
    "饮品": ["美食/饮品"],
    "食物": ["美食/饮品"],
}


def _pil_to_b64(img: Image.Image, max_edge: int = 640) -> str:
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


_NONE_CATEGORY_TOKENS = {
    "无",
    "未分类",
    "其他",
    "其它",
    "无适用",
    "无标签",
    "日常物品",
    "电子产品",
    "电子设备",
    "硬件",
    "工具",
    "杂物",
    "none",
    "null",
    "other",
    "untagged",
    "n/a",
}

_NEGATED_ALL_RE = re.compile(
    r"(不符合任何|不属于任何|不包含任何|未包含任何|无适用标签|无匹配标签|没有适用的|不属于指定|不符合指定)"
)
_HAND_ONLY_RE = re.compile(
    r"(手部|手指|手掌|手拿|手持|手握|一只手|单手|双手持|握着|拿着)"
)
_REAL_PERSON_SUBJECT_RE = re.compile(
    r"(人脸|面容|面部|正脸|侧脸|头部|半身|全身|站立|行走|坐着|背影|女孩|男孩|男人|女人|女士|男士|老人|儿童|小孩|游客|合影|合照|人群)"
)
_DEVICE_LABEL_NOT_DOC_RE = re.compile(
    r"(设备背面|产品背面|机身背面|路由器|光猫|交换机|主板|电器背面|外壳标签|机身铭牌)"
)


def sanitize_vlm_tags_with_reason(
    tags: list[str],
    reason: str = "",
    has_person_head_or_body: bool | None = None,
) -> list[str]:
    """
    Filter out common compact-VLM hallucinations:
    1. Model explicitly states in `reason` that the image matches none of the categories.
    2. Model tags `人物`/`合照` solely because fingers/hands are holding an object/component/tool.
    3. Model tags `文档` on the plastic back housing/serial sticker of a router/appliance.
    """
    if not tags:
        return []
    r_text = (reason or "").strip()
    if r_text and _NEGATED_ALL_RE.search(r_text):
        return []

    cleaned: list[str] = []
    for t in tags:
        if t in ("人物", "合照"):
            if has_person_head_or_body is False:
                continue
            if r_text and ("不包含任何人物" in r_text or "未包含任何人物" in r_text or "无人物" in r_text):
                continue
            if r_text and _HAND_ONLY_RE.search(r_text) and not _REAL_PERSON_SUBJECT_RE.search(r_text):
                continue
        if t == "文档" and r_text and _DEVICE_LABEL_NOT_DOC_RE.search(r_text):
            continue
        if t not in cleaned:
            cleaned.append(t)
    return cleaned


def _normalize_vlm_tags(raw_tags: Any, raw_category: str = "", raw_text: str = "") -> list[str]:
    out: list[str] = []
    candidates: list[str] = []
    if raw_category:
        candidates.append(str(raw_category).strip())
    if isinstance(raw_tags, list):
        candidates.extend(str(x).strip() for x in raw_tags if x)
    elif isinstance(raw_tags, str):
        candidates.extend(x.strip() for x in re.split(r"[,，、/|]+", raw_tags) if x.strip())

    for cand in candidates:
        low = cand.lower().strip()
        if not low or low in _NONE_CATEGORY_TOKENS or cand in _NONE_CATEGORY_TOKENS:
            continue
        if cand in ALLOWED_10_CATEGORIES and cand not in out:
            out.append(cand)
        elif cand in _VLM_SYNONYM_MAP:
            for mapped in _VLM_SYNONYM_MAP[cand]:
                if mapped not in out:
                    out.append(mapped)

    # IMPORTANT: Only fall back to raw_text when JSON had neither `tags` nor `category` keys,
    # and NEVER match inside negated sentences (e.g. "不包含任何人物")!
    if not out and raw_text and not _NEGATED_ALL_RE.search(raw_text):
        for syn, mapped_list in _VLM_SYNONYM_MAP.items():
            if len(syn) >= 2 and syn in raw_text:
                if re.search(rf"(不含|不包含|未包含|没有|无|非){re.escape(syn)}", raw_text):
                    continue
                for m in mapped_list:
                    if m not in out:
                        out.append(m)
                break
    return out


class OllamaVLMVerifier(VerifierProvider):
    """
    Fast/Slow Dual-System Slow-Brain Verifier with Process & Unified Memory Lifecycle Control.
    """

    def __init__(self, model_id: str, pcfg: dict[str, Any], state_dir: Path | None = None) -> None:
        self.model_id = model_id
        self.pcfg = pcfg
        self.api_style = str(pcfg.get("api_style", "openai")).lower()
        self.endpoint = str(pcfg.get("endpoint", "http://127.0.0.1:8080")).rstrip("/")
        self.model_name = str(pcfg.get("model_name", "lfm3-omni-2b"))
        self.repo_dir = Path(
            str(
                pcfg.get(
                    "repo_dir",
                    "/home/nvidia/Desktop/LFM3-Omni-2B/LFM3-Omni-2B-with-Kokoro-82M-main",
                )
            )
        )
        self.run_script = self.repo_dir / str(pcfg.get("run_script", "scripts/run-model.sh"))
        self.enabled = bool(pcfg.get("enabled", False))
        self.auto_fallback_untagged = bool(pcfg.get("auto_fallback_untagged", False))
        self.assist_mode = str(pcfg.get("assist_mode", "manual_only")).lower()
        self.borderline_conf_thresh = float(pcfg.get("borderline_conf_thresh", 0.72))
        self.keep_alive = str(pcfg.get("keep_alive", "0s"))
        self.timeout_sec = float(pcfg.get("timeout_sec", 55.0))

        self._lock = threading.Lock()
        self._child_proc: subprocess.Popen[bytes] | None = None
        self._last_error: str | None = None
        self._state_dir = state_dir
        self._load_persisted_toggle()

    def _state_file(self) -> Path | None:
        if self._state_dir is None:
            return None
        return self._state_dir / "vlm_dual_system_state.json"

    def _load_persisted_toggle(self) -> None:
        sf = self._state_file()
        if sf and sf.is_file():
            try:
                data = json.loads(sf.read_text(encoding="utf-8"))
                self.enabled = bool(data.get("enabled", self.enabled))
                self.auto_fallback_untagged = bool(
                    data.get("auto_fallback_untagged", self.auto_fallback_untagged)
                )
            except Exception:
                pass

    def _save_persisted_toggle(self) -> None:
        sf = self._state_file()
        if not sf:
            return
        try:
            sf.parent.mkdir(parents=True, exist_ok=True)
            sf.write_text(
                json.dumps(
                    {
                        "enabled": self.enabled,
                        "auto_fallback_untagged": self.auto_fallback_untagged,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _endpoint_port(self) -> int:
        parsed = urlparse(self.endpoint)
        if parsed.port:
            return int(parsed.port)
        return 8080 if self.api_style == "openai" else 11434

    def get_runtime_status(self) -> dict[str, Any]:
        """Probe live VLM process / HTTP endpoint health."""
        managed_alive = False
        with self._lock:
            if self._child_proc is not None:
                rc = self._child_proc.poll()
                if rc is None:
                    managed_alive = True
                else:
                    self._child_proc = None
                    if self.enabled:
                        self._last_error = f"VLM 进程已退出 (code={rc})"

        state = "stopped"
        msg = "已关闭 · 显存已释放"

        try:
            with httpx.Client(timeout=2.0) as client:
                if self.api_style == "openai":
                    r = client.get(f"{self.endpoint}/health")
                    if r.status_code == 200:
                        state = "ready"
                        msg = f"{self.model_name} 在线就绪"
                    elif r.status_code == 503:
                        state = "loading"
                        msg = f"正在加载 {self.model_name} 权重至统一内存…"
                else:
                    r = client.get(f"{self.endpoint}/api/ps")
                    if r.status_code == 200:
                        models = r.json().get("models", [])
                        loaded = any(self.model_name in str(m.get("name", "")) for m in models)
                        state = "ready" if loaded else ("ready" if self.enabled else "stopped")
                        msg = (
                            f"Ollama ({self.model_name}) 已驻留显存"
                            if loaded
                            else ("Ollama 服务在线（按需加载）" if self.enabled else "已卸载显存")
                        )
        except Exception:
            if managed_alive:
                state = "loading"
                msg = f"正在初始化 {self.model_name} CUDA 服务…"
            elif self.enabled and self._last_error:
                state = "error"
                msg = self._last_error
            elif self.enabled:
                state = "stopped"
                msg = "等待唤醒加载…"

        if not self.enabled and state == "ready":
            msg = "双系统开关已关（检测到外部常驻模型在线）"

        return {
            "enabled": self.enabled,
            "auto_fallback_untagged": self.auto_fallback_untagged,
            "state": state,  # "ready" | "loading" | "stopped" | "error"
            "api_style": self.api_style,
            "endpoint": self.endpoint,
            "model_name": self.model_name,
            "managed_by_app": managed_alive,
            "message": msg,
        }

    def ensure_loaded(self, wait_ready_sec: float = 0.0) -> dict[str, Any]:
        """Start or reload VLM into Unified Memory if not currently running."""
        cur = self.get_runtime_status()
        if cur["state"] in ("ready", "loading"):
            if wait_ready_sec > 0 and cur["state"] == "loading":
                return self._wait_for_ready(wait_ready_sec)
            return cur

        with self._lock:
            self._last_error = None
            if self.api_style == "openai":
                if not self.run_script.is_file():
                    self._last_error = f"未找到启动脚本: {self.run_script}"
                    return self.get_runtime_status()
                log_dir = (self._state_dir or Path("/tmp")) / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                log_fp = open(log_dir / "vlm_llama_server.log", "ab")
                try:
                    self._child_proc = subprocess.Popen(
                        ["bash", str(self.run_script)],
                        cwd=str(self.repo_dir),
                        stdin=subprocess.DEVNULL,
                        stdout=log_fp,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except Exception as exc:
                    self._last_error = f"启动 VLM 失败: {exc}"
            else:
                # Ensure ollama daemon is running
                try:
                    subprocess.Popen(
                        ["ollama", "serve"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                except Exception as exc:
                    self._last_error = f"唤醒 Ollama 失败: {exc}"

        time.sleep(0.4)
        if wait_ready_sec > 0:
            return self._wait_for_ready(wait_ready_sec)
        return self.get_runtime_status()

    def _wait_for_ready(self, max_wait_sec: float) -> dict[str, Any]:
        deadline = time.monotonic() + max_wait_sec
        while time.monotonic() < deadline:
            st = self.get_runtime_status()
            if st["state"] == "ready":
                return st
            if st["state"] == "error":
                return st
            time.sleep(1.2)
        return self.get_runtime_status()

    def _terminate_owned_llama_server_on_port(self, port: int) -> int:
        """Gracefully stop user-owned llama-server process matching our VLM port to free Unified Memory."""
        my_uid = os.getuid()
        my_pid = os.getpid()
        killed = 0
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return 0

        target_pids: list[int] = []
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid:
                continue
            try:
                if entry.stat().st_uid != my_uid:
                    continue
                raw_cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
                if "llama-server" not in raw_cmd:
                    continue
                # Match either explicit port argument or default 8080 / LFM3 repo path
                if (
                    f"{port}" in raw_cmd
                    or (port == 8080 and "--port" not in raw_cmd)
                    or "LFM3" in raw_cmd
                    or "lfm3" in raw_cmd
                ):
                    target_pids.append(pid)
            except Exception:
                continue

        for pid in target_pids:
            try:
                os.kill(pid, signal.SIGTERM)
                killed += 1
            except Exception:
                pass

        if target_pids:
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline:
                alive = [p for p in target_pids if Path(f"/proc/{p}").exists()]
                if not alive:
                    break
                time.sleep(0.2)
            for p in target_pids:
                if Path(f"/proc/{p}").exists():
                    try:
                        os.kill(p, signal.SIGKILL)
                    except Exception:
                        pass
        return killed

    def release_memory(self) -> dict[str, Any]:
        """Actively unload VLM weights / stop VLM server process to free Jetson Unified Memory."""
        released_procs = 0
        with self._lock:
            proc = self._child_proc
            self._child_proc = None
            self._last_error = None

        if proc is not None and proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                released_procs += 1
            except Exception:
                try:
                    proc.terminate()
                    released_procs += 1
                except Exception:
                    pass
            try:
                proc.wait(timeout=3.5)
            except Exception:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                except Exception:
                    proc.kill()

        if self.api_style == "openai":
            released_procs += self._terminate_owned_llama_server_on_port(self._endpoint_port())
        else:
            try:
                with httpx.Client(timeout=4.0) as client:
                    client.post(
                        f"{self.endpoint}/api/generate",
                        json={"model": self.model_name, "keep_alive": 0},
                    )
            except Exception:
                pass

        gc.collect()
        st = self.get_runtime_status()
        st["released_processes"] = released_procs
        return st

    def set_dual_system_mode(
        self, enabled: bool, auto_fallback_untagged: bool | None = None
    ) -> dict[str, Any]:
        """Toggle Fast/Slow Dual-System from Web UI; loads VLM on enable, frees VRAM on disable."""
        self.enabled = bool(enabled)
        if auto_fallback_untagged is not None:
            self.auto_fallback_untagged = bool(auto_fallback_untagged)
        self._save_persisted_toggle()

        if self.enabled:
            return self.ensure_loaded(wait_ready_sec=0.0)
        return self.release_memory()

    def _call_vlm_json(self, prompt: str, img_b64: str) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_sec) as client:
            if self.api_style == "openai":
                messages = [
                    {
                        "role": "system",
                        "content": "你是精准的本地相册多模态分类精审引擎。只输出合法的 JSON 对象。",
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                            },
                            {"type": "text", "text": prompt},
                        ],
                    },
                ]
                payload: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 220,
                    "repeat_penalty": 1.15,
                    "stream": False,
                    "response_format": {"type": "json_object"},
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                resp = client.post(f"{self.endpoint}/v1/chat/completions", json=payload)
                if resp.status_code >= 400:
                    # Fallback without extra llama.cpp-specific fields
                    slim_payload = {
                        "model": self.model_name,
                        "messages": messages,
                        "temperature": 0.0,
                        "max_tokens": 220,
                    }
                    resp = client.post(f"{self.endpoint}/v1/chat/completions", json=slim_payload)
                resp.raise_for_status()
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
            else:
                payload = {
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
                    "format": "json",
                    "stream": False,
                    "keep_alive": "5m" if self.enabled else self.keep_alive,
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
                raw_json={"note": "Dual-system VLM disabled"},
            )

        st = self.ensure_loaded(wait_ready_sec=35.0)
        if st["state"] != "ready":
            return VerifierResult(
                model_id=self.model_id,
                is_real_human=False,
                entity_type="vlm_not_ready",
                confidence=0.0,
                raw_json=st,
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
        self,
        image: Image.Image,
        context_hints: dict[str, Any] | None = None,
        force_on_demand: bool = False,
    ) -> dict[str, Any] | None:
        if not force_on_demand:
            if not self.enabled or not self.auto_fallback_untagged:
                return None

        st = self.ensure_loaded(wait_ready_sec=45.0)
        if st["state"] != "ready":
            raise RuntimeError(f"VLM 引擎尚未就绪 ({st['message']})")

        hints = context_hints or {}
        has_exif = bool(hints.get("has_camera_exif", False))
        hint_line = (
            "元信息：含真实相机拍摄 EXIF 参数，不是原生手机截屏。"
            if has_exif
            else "元信息：无相机 EXIF 参数。"
        )
        prompt = (
            "请仔细观察照片画面主体，从以下 10 个专属相册分类中选择真正适用的标签（可选 0~3 项）：\n"
            "可选标签：人物, 合照, 是否手机截图, 文档, 风景, 宠物, 植物, 天空, 旅游照片, 美食/饮品\n\n"
            "【核心原则：宁缺毋滥，不属于上述 10 类时必须输出空数组 \"tags\": []】\n"
            "- 若照片主体是电子硬件（主板、路由器、光猫、网线模块、数码配件）、维修工具、快递纸箱、家电杂物等日常物品，不属于任何上述标签，必须返回 \"tags\": []！\n"
            "- 【人物】/【合照】严格禁令：特写画面中如果只是手指、手掌、手臂拿着某个物品/线缆/元件/工具，或角落边缘拍到局部脚部/鞋子和地板，绝不属于【人物】！只有画面中出现清晰人物头部/面部、完整半身/全身人像或户外人物背影主体时，`has_person_head_or_body` 才为 true 并可标【人物】（2人及以上主体同框标【合照】）；花朵/猴子/雕像/玩偶绝不可标人物。\n"
            "- 【文档】严格禁令：路由器/电器外壳背面的机身铭牌贴纸、条形码二维码、电子产品包装盒不属于【文档】（应输出 \"tags\": []）；仅纸质文件、合同票据、书页正文、身份证件、白板PPT标【文档】。\n"
            "- 【美食/饮品】：真实食物菜肴、甜点水果、咖啡茶酒饮料（电子主板/零件绝不可标美食）。\n"
            "- 【风景】/【旅游照片】：真实自然山水、城市风光、地标古迹景区（室内纸箱/普通房间/桌面电子屏小摆件绝不可标风景或旅游）。\n"
            "- 【宠物】：家养猫、狗、兔等宠物；【植物】：花卉绿植树木为主体；【是否手机截图】：原生手机软件电子截屏。\n"
            f"{hint_line}\n"
            '仅输出 JSON：{"tags": [], "has_person_head_or_body": false, "reason": "15字内画面主体描述", "confidence": 0.88}'
        )
        img_b64 = _pil_to_b64(image, max_edge=640)
        parsed = self._call_vlm_json(prompt, img_b64)
        reason = str(parsed.get("reason") or parsed.get("caption") or "").strip()
        has_person_body = parsed.get("has_person_head_or_body")
        if not isinstance(has_person_body, bool):
            has_person_body = None
        # Do NOT pass `reason` as `raw_text`, otherwise negated words in `reason` get matched!
        raw_norm = _normalize_vlm_tags(
            parsed.get("tags", []),
            raw_category=str(parsed.get("category", "")),
            raw_text="",
        )
        valid_tags = sanitize_vlm_tags_with_reason(
            raw_norm,
            reason=reason,
            has_person_head_or_body=has_person_body,
        )
        return {
            "tags": valid_tags,
            "has_person_head_or_body": has_person_body,
            "reason": reason,
            "confidence": float(parsed.get("confidence", 0.88) or 0.88),
        }

    def unload(self) -> None:
        if not self.enabled:
            self.release_memory()
