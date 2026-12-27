"""Tests for Gate 2 anti-false-positive logic, cross-category suppression, REST API contract,
and zero-downtime backend model hot-swap (8D -> 16D shadow re-indexing)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import create_app
from src.core.config import load_config
from src.core.fusion import FusionEngine
from src.providers.base import (
    EmbeddingOutput,
    EmbeddingProvider,
    FaceCandidate,
    FaceDetectionSignal,
    FaceProvider,
    TextDetProvider,
    TextLayoutSignal,
)


class ScriptedEmbeddingProvider(EmbeddingProvider):
    """Deterministic embedding provider for testing fusion math & multi-dim model hot-swap."""

    def __init__(self, model_id: str, dim: int, prompt_scores: dict[str, float] | None = None) -> None:
        self.model_id = model_id
        self.embedding_dim = dim
        self.prompt_scores = prompt_scores or {}

    def embed_images(self, images: list[Image.Image]) -> list[EmbeddingOutput]:
        outs = []
        for img in images:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
            # Encode simple color signature into first 3 dims
            mean_rgb = arr.mean(axis=(0, 1)) / 255.0
            v = np.zeros(self.embedding_dim, dtype=np.float32)
            v[:3] = mean_rgb
            v[3] = 0.5
            v = v / (np.linalg.norm(v) + 1e-8)
            outs.append(EmbeddingOutput(model_id=self.model_id, dim=self.embedding_dim, vector=v))
        return outs

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        mat[:, 0] = 1.0
        return mat

    def ensure_prompt_cache(self, prompts: list[str], digest: str) -> None:
        return None

    def score_image_against_prompts(
        self, image_vec: np.ndarray, prompts: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        logits = []
        for p in prompts:
            # Lookup scripted logit by substring match, default -4.0
            val = -4.0
            for kw, score in self.prompt_scores.items():
                if kw.lower() in p.lower():
                    val = score
                    break
            logits.append(val)
        l_arr = np.array(logits, dtype=np.float32)
        probs = 1.0 / (1.0 + np.exp(-np.clip(l_arr, -30.0, 30.0)))
        return l_arr, probs.astype(np.float32)


class DummyFaceProvider(FaceProvider):
    def __init__(self, model_id: str = "dummy_face_v1") -> None:
        self.model_id = model_id
        self.call_count = 0

    def detect(self, image: Image.Image, gate1_cfg: dict[str, Any]) -> FaceDetectionSignal:
        self.call_count += 1
        w, h = image.size
        return FaceDetectionSignal(model_id=self.model_id, image_width=w, image_height=h, candidates=[])


class DummyTextProvider(TextDetProvider):
    def __init__(self, model_id: str = "dummy_text_v1") -> None:
        self.model_id = model_id
        self.call_count = 0

    def detect_layout(self, image: Image.Image) -> TextLayoutSignal:
        self.call_count += 1
        return TextLayoutSignal(
            model_id=self.model_id,
            box_count=0,
            area_density=0.0,
            horizontal_ratio=0.0,
            median_aspect_ratio=0.0,
            alignment_regularity=0.0,
            boxes=[],
        )


def _make_face_cand(area_ratio: float, score: float = 0.88) -> dict[str, Any]:
    return FaceCandidate(
        bbox_xyxy=[100.0, 100.0, 260.0, 280.0],
        norm_bbox_xyxy=[0.1, 0.1, 0.26, 0.28],
        score=score,
        landmarks_5=[[140, 160], [220, 160], [180, 200], [150, 240], [210, 240]],
        area_ratio=area_ratio,
        short_edge_px=160.0,
        passed_gate1=True,
        gate1_reason="ok",
    ).to_dict()


def test_gate2_rejects_flower_and_monkey_and_passerby() -> None:
    cfg = load_config()
    fusion = FusionEngine(cfg)
    dummy_vec = np.ones(16, dtype=np.float32) / 4.0
    base_photo = {
        "photo_id": "test_p",
        "width": 1600,
        "height": 1200,
        "mime_type": "image/jpeg",
        "has_camera_exif": 1,
    }

    # Case 1: Sunflower falsely detected by face detector -> Gate 2 G_flora wins -> 植物 only, 0% 人物!
    flower_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "sunflower": 5.5,
            "blooming flowers": 5.2,
            "human face": -1.5,
            "real human": -1.5,
        },
    )
    flower_signals = {
        "face_gate1": {"payload": {"candidates": [_make_face_cand(0.08)]}},
        "face_crop_embeddings": {"payload": {"crop_vectors": [dummy_vec.tolist()]}},
    }
    res_flower = fusion.fuse_photo(
        photo_row=base_photo, global_vec=dummy_vec, signals=flower_signals, emb_prov=flower_emb
    )
    flower_tags = {t["tag"] for t in res_flower.predicted_tags}
    assert "植物" in flower_tags
    assert "人物" not in flower_tags
    assert res_flower.gate2_face_reports[0]["decision"] == "reject"
    assert res_flower.gate2_face_reports[0]["winning_group"] == "G_flora"

    # Case 2: Monkey portrait detected by face detector -> Gate 2 G_primate wins -> NEITHER 人物 NOR 宠物!
    monkey_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "monkey": 6.0,
            "wild zoo animal": 5.5,
            "pet dog": 1.2,
            "human face": 0.5,
        },
    )
    res_monkey = fusion.fuse_photo(
        photo_row=base_photo, global_vec=dummy_vec, signals=flower_signals, emb_prov=monkey_emb
    )
    monkey_tags = {t["tag"] for t in res_monkey.predicted_tags}
    assert "人物" not in monkey_tags
    assert "宠物" not in monkey_tags
    assert res_monkey.gate2_face_reports[0]["winning_group"] == "G_primate"

    # Case 3: Single foreground human (area=0.06) + tiny background passerby (area=0.005, ratio=8.3%) -> 人物, NOT 合照!
    human_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "human face": 5.0,
            "real human person": 5.0,
        },
    )
    passerby_signals = {
        "face_gate1": {
            "payload": {"candidates": [_make_face_cand(0.06), _make_face_cand(0.005)]}
        },
        "face_crop_embeddings": {
            "payload": {"crop_vectors": [dummy_vec.tolist(), dummy_vec.tolist()]}
        },
    }
    res_single = fusion.fuse_photo(
        photo_row=base_photo, global_vec=dummy_vec, signals=passerby_signals, emb_prov=human_emb
    )
    single_tags = {t["tag"] for t in res_single.predicted_tags}
    assert "人物" in single_tags
    assert "合照" not in single_tags

    # Case 4: Two foreground friends (area=0.05 and 0.035, ratio=70%) -> BOTH 人物 AND 合照!
    group_signals = {
        "face_gate1": {
            "payload": {"candidates": [_make_face_cand(0.05), _make_face_cand(0.035)]}
        },
        "face_crop_embeddings": {
            "payload": {"crop_vectors": [dummy_vec.tolist(), dummy_vec.tolist()]}
        },
    }
    res_group = fusion.fuse_photo(
        photo_row=base_photo, global_vec=dummy_vec, signals=group_signals, emb_prov=human_emb
    )
    group_tags = {t["tag"] for t in res_group.predicted_tags}
    assert "人物" in group_tags
    assert "合照" in group_tags


def test_screenshot_suppresses_person_and_landscape_pollution() -> None:
    cfg = load_config()
    fusion = FusionEngine(cfg)
    dummy_vec = np.ones(16, dtype=np.float32) / 4.0

    # Xiaohongshu phone screenshot containing both a real influencer face AND mountain landscape
    sc_photo = {
        "photo_id": "sc_001",
        "width": 1179,
        "height": 2556,
        "mime_type": "image/png",
        "has_camera_exif": 0,
        "filenames": "Screenshot_20261201.png",
        "folder_hints": "Screenshots",
    }
    # Tight crop around the person inside the screenshot doesn't show phone UI borders (so Gate 2 passes it),
    # proving Step C cross-category suppression still cleanly suppresses '人物' and '风景'!
    sc_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "a mobile phone screenshot showing app user interface": 4.8,
            "human face": 5.0,
            "scenic landscape": 4.2,
        },
    )
    signals = {
        "face_gate1": {"payload": {"candidates": [_make_face_cand(0.05)]}},
        "face_crop_embeddings": {"payload": {"crop_vectors": [dummy_vec.tolist()]}},
    }
    res = fusion.fuse_photo(
        photo_row=sc_photo, global_vec=dummy_vec, signals=signals, emb_prov=sc_emb
    )
    tags = {t["tag"] for t in res.predicted_tags}
    assert tags == {"是否手机截图"}
    suppressed_names = {s["tag"] for s in res.suppressed_tags}
    assert "人物" in suppressed_names
    assert "风景" in suppressed_names


def test_decoupled_api_and_shadow_reindex_model_hotswap(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.models["runtime"]["db_path"] = str(tmp_path / "api.db")
    cfg.models["runtime"]["lancedb_dir"] = str(tmp_path / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(tmp_path / "work")
    cfg.models["runtime"]["thumbs_dir"] = str(tmp_path / "thumbs")
    cfg.models["active_models"]["embedding"] = "mock_v1_8d"
    cfg.models["active_models"]["face"] = "dummy_face"
    cfg.models["active_models"]["text_det"] = "dummy_text"
    cfg.models["providers"]["mock_v1_8d"] = {"type": "mock"}
    cfg.models["providers"]["mock_v2_16d"] = {"type": "mock"}
    cfg.ensure_dirs()

    app = create_app(cfg)
    reg = app.state.registry
    face_prov = DummyFaceProvider("dummy_face")
    text_prov = DummyTextProvider("dummy_text")
    reg._embedding_providers["mock_v1_8d"] = ScriptedEmbeddingProvider(
        "mock_v1_8d", 8, {"scenic landscape": 4.0}
    )
    reg._embedding_providers["mock_v2_16d"] = ScriptedEmbeddingProvider(
        "mock_v2_16d", 16, {"scenic landscape": 4.5, "blue sky": 4.2}
    )
    reg._face_providers["dummy_face"] = face_prov
    reg._text_providers["dummy_text"] = text_prov

    photos_dir = tmp_path / "nas_album"
    photos_dir.mkdir()
    Image.new("RGB", (1200, 800), (60, 140, 220)).save(photos_dir / "lake.jpg")

    client = TestClient(app)

    # 1. Scan directory synchronously via REST API
    r_scan = client.post(
        "/api/v1/jobs/scan",
        json={"target_path": str(photos_dir), "run_async": False},
    )
    assert r_scan.status_code == 200
    assert face_prov.call_count == 1
    assert text_prov.call_count == 1

    # 2. Frontend lists photos (verify clean DTO without leaking internal model names/vectors)
    r_list = client.get("/api/v1/photos?tags=风景")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["total"] == 1
    pid = body["items"][0]["photo_id"]
    assert "model_id" not in body["items"][0]

    # 3. User locks a custom positive override AND a negative override
    r_patch = client.patch(
        f"/api/v1/photos/{pid}/tags",
        json={
            "updates": [
                {"tag": "旅游照片", "state": "active", "note": "My trip"},
                {"tag": "植物", "state": "rejected", "note": "Not plant"},
            ]
        },
    )
    assert r_patch.status_code == 200

    # 4. Hot-swap backend embedding model from 8-dim mock_v1_8d -> 16-dim mock_v2_16d via shadow re-index!
    r_reidx = client.post(
        "/api/v1/admin/reindex",
        json={
            "target_embedding_model_id": "mock_v2_16d",
            "activate_on_complete": True,
            "run_async": False,
        },
    )
    assert r_reidx.status_code == 200
    assert r_reidx.json()["shadow_indexed_photos"] == 1

    # Verify FaceProvider & TextDetProvider were NOT redundantly re-run during embedding upgrade!
    assert face_prov.call_count == 1
    assert text_prov.call_count == 1

    # Verify BOTH 8D and 16D vector tables coexist in LanceDB
    assert app.state.vectors.count("mock_v1_8d") == 1
    assert app.state.vectors.count("mock_v2_16d") == 1

    # Verify new model added '天空', while user override '旅游照片' (active) and '植物' (rejected) stayed intact!
    r_detail = client.get(f"/api/v1/photos/{pid}")
    assert r_detail.status_code == 200
    detail = r_detail.json()
    final_tags = {t["tag"] for t in detail["tags"]}
    assert {"风景", "天空", "旅游照片"}.issubset(final_tags)
    assert "植物" not in final_tags


def test_body_fallback_recovers_full_body_but_blocks_rejected_monkey_and_flower() -> None:
    cfg = load_config()
    fusion = FusionEngine(cfg)
    dummy_vec = np.ones(16, dtype=np.float32) / 4.0
    base_photo = {
        "photo_id": "test_fb",
        "width": 1600,
        "height": 1200,
        "mime_type": "image/jpeg",
        "has_camera_exif": 1,
    }

    # Case A: Gate 1 rejected a tiny/low-score face candidate (passed_gate1=False), no Gate 2 non-human rejection.
    # Full-body fallback MUST recover '人物'!
    tiny_failed_gate1 = FaceCandidate(
        bbox_xyxy=[600.0, 200.0, 616.0, 218.0],
        norm_bbox_xyxy=[0.375, 0.166, 0.385, 0.181],
        score=0.61,
        landmarks_5=[[604, 205], [612, 205], [608, 209], [605, 214], [611, 214]],
        area_ratio=0.00015,
        short_edge_px=16.0,
        passed_gate1=False,
        gate1_reason="tiny_background_face",
    ).to_dict()
    person_body_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "full-body photo of a person": 4.2,
            "people walking": 3.8,
        },
    )
    res_rec = fusion.fuse_photo(
        photo_row=base_photo,
        global_vec=dummy_vec,
        signals={"face_gate1": {"payload": {"candidates": [tiny_failed_gate1]}}},
        emb_prov=person_body_emb,
    )
    assert "人物" in {t["tag"] for t in res_rec.predicted_tags}
    assert any(t["source"] == "body_fallback" for t in res_rec.predicted_tags if t["tag"] == "人物")

    # Case B: Gate 2 explicitly rejected crop as G_primate -> body_fallback MUST stay blocked!
    monkey_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "monkey": 5.5,
            "full-body photo of a person": 4.2,
            "people walking": 3.8,
        },
    )
    res_blk = fusion.fuse_photo(
        photo_row=base_photo,
        global_vec=dummy_vec,
        signals={
            "face_gate1": {"payload": {"candidates": [_make_face_cand(0.05)]}},
            "face_crop_embeddings": {"payload": {"crop_vectors": [dummy_vec.tolist()]}},
        },
        emb_prov=monkey_emb,
    )
    assert "人物" not in {t["tag"] for t in res_blk.predicted_tags}


def test_vlm_json_parser_and_9cat_assist_fusion() -> None:
    from src.providers.vlm_provider import _extract_json_object

    raw = """<think>
    The image shows a cute dog sitting on grass next to a park bench.
    </think>
    ```json
    {"tags": ["宠物", "风景"], "is_real_human_present": false, "real_human_count": 0, "reason": "草地上的宠物狗", "confidence": 0.91}
    ```"""
    parsed = _extract_json_object(raw)
    assert parsed["tags"] == ["宠物", "风景"]
    assert parsed["is_real_human_present"] is False

    # Verify FusionEngine merges valid vlm_classify tags while rescuing an otherwise untagged photo
    cfg = load_config()
    fusion = FusionEngine(cfg)
    dummy_vec = np.ones(16, dtype=np.float32) / 4.0
    weak_emb = ScriptedEmbeddingProvider("test_emb", 16, {})
    photo = {
        "photo_id": "vlm_rescue_01",
        "width": 1200,
        "height": 900,
        "mime_type": "image/jpeg",
        "has_camera_exif": 1,
    }
    res = fusion.fuse_photo(
        photo_row=photo,
        global_vec=dummy_vec,
        signals={
            "vlm_classify": {
                "payload": {
                    "tags": ["宠物", "风景", "不存在的标签"],
                    "reason": "草地上的宠物狗",
                    "confidence": 0.88,
                }
            }
        },
        emb_prov=weak_emb,
    )
    tag_map = {t["tag"]: t for t in res.predicted_tags}
    assert set(tag_map.keys()) == {"宠物", "风景"}
    assert tag_map["宠物"]["source"] == "vlm_assist"

    # Regression guard: VLM negated reasons, hand-holding-component close-ups, and router back stickers
    # must NEVER produce false-positive `人物`, `美食/饮品`, or `文档` tags!
    from src.providers.vlm_provider import _normalize_vlm_tags, sanitize_vlm_tags_with_reason

    assert _normalize_vlm_tags([], raw_text="照片展示电气元件与工具，未包含任何人物、合照或相关类别元素") == []
    assert (
        sanitize_vlm_tags_with_reason(
            ["人物"],
            reason="照片中可见一只手持电气元件的真人手部，符合人物分类要求。",
        )
        == []
    )
    assert (
        sanitize_vlm_tags_with_reason(
            ["美食/饮品"],
            reason="照片展示一块电脑主板，属于电子设备类，不符合任何指定分类标签。",
        )
        == []
    )
    assert (
        sanitize_vlm_tags_with_reason(
            ["文档"],
            reason="照片展示设备背面的产品标签和二维码，属于纸质文件/白板类内容",
        )
        == []
    )

    # Even with a generic reason, SigLIP2 hand-holding-wire negative margin vetoes VLM `人物` when 0 faces exist
    hand_wire_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "close-up of a human hand or fingers holding an electronic component": 4.5,
            "a real human standing": 0.4,
        },
    )
    res_wire = fusion.fuse_photo(
        photo_row=photo,
        global_vec=dummy_vec,
        signals={
            "vlm_classify": {
                "payload": {
                    "tags": ["人物"],
                    "reason": "接网线水晶头模块",
                    "confidence": 0.88,
                }
            }
        },
        emb_prov=hand_wire_emb,
    )
    assert {t["tag"] for t in res_wire.predicted_tags} == set()


def test_newspaper_clipping_routed_to_document_and_food_drink_category() -> None:
    cfg = load_config()
    fusion = FusionEngine(cfg)
    dummy_vec = np.ones(16, dtype=np.float32) / 4.0

    # 1. Newspaper clipping with printed old halftone group photo (G_2d_media wins face crop) + OCR caption lines -> 文档!
    clipping_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "printed portrait": 4.2,
            "human face": 3.8,
            "newspaper clipping": 1.1,
            "archival printed page": 0.9,
        },
    )
    clipping_photo = {
        "photo_id": "clipping_01",
        "width": 1031,
        "height": 860,
        "mime_type": "image/jpeg",
        "has_camera_exif": 0,
    }
    clipping_signals = {
        "face_gate1": {"payload": {"candidates": [_make_face_cand(0.005), _make_face_cand(0.004)]}},
        "face_crop_embeddings": {"payload": {"crop_vectors": [dummy_vec.tolist(), dummy_vec.tolist()]}},
        "text_det": {"payload": {"box_count": 5, "area_density": 0.05, "horizontal_ratio": 0.85}},
    }
    res_clip = fusion.fuse_photo(
        photo_row=clipping_photo,
        global_vec=dummy_vec,
        signals=clipping_signals,
        emb_prov=clipping_emb,
    )
    clip_tags = {t["tag"] for t in res_clip.predicted_tags}
    assert "文档" in clip_tags
    assert "人物" not in clip_tags
    assert "合照" not in clip_tags

    # 2. Food / latte coffee photo -> 美食/饮品!
    food_emb = ScriptedEmbeddingProvider(
        "test_emb",
        16,
        {
            "delicious food": 4.6,
            "cup of coffee": 4.4,
        },
    )
    res_food = fusion.fuse_photo(
        photo_row=clipping_photo,
        global_vec=dummy_vec,
        signals={},
        emb_prov=food_emb,
    )
    food_tags = {t["tag"] for t in res_food.predicted_tags}
    assert food_tags == {"美食/饮品"}
