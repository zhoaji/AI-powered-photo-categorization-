"""Multi-Label Fusion Engine: Gate 2 Contrastive Anti-False-Positive Competition + Cross-Category Suppression."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.core.calibration import LinearProbeCalibrator
from src.core.config import AppConfig
from src.core.exif_rules import evaluate_screenshot_metadata_prior
from src.providers.base import EmbeddingProvider


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps), 1e-8)


def _sigmoid_scalar(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, x))))


@dataclass
class FusionDecision:
    photo_id: str
    predicted_tags: list[dict[str, Any]]
    gate2_face_reports: list[dict[str, Any]] = field(default_factory=list)
    ambiguous_crops_for_vlm: list[list[float]] = field(default_factory=list)
    suppressed_tags: list[dict[str, Any]] = field(default_factory=list)


class FusionEngine:
    """
    Pure signal-to-decision engine:
    Consumes stored vectors & raw detector signals (no image I/O needed!), allowing
    sub-second re-fusion across tens of thousands of photos whenever taxonomy.yaml changes.
    """

    def __init__(self, cfg: AppConfig, calibrator: LinearProbeCalibrator | None = None) -> None:
        self.cfg = cfg
        self.calibrator = calibrator

    def _contrastive_score(
        self,
        emb_prov: EmbeddingProvider,
        vec: np.ndarray,
        pos_prompts: list[str],
        neg_prompts: list[str],
    ) -> dict[str, Any]:
        pos_logits, pos_probs = emb_prov.score_image_against_prompts(vec, pos_prompts)
        best_idx = int(np.argmax(pos_logits)) if len(pos_logits) else 0
        best_pos_prompt = pos_prompts[best_idx] if pos_prompts else ""
        if len(pos_logits) >= 2:
            sorted_pos = np.sort(pos_logits)[::-1]
            # Avoid penalizing single-subconcept hits (e.g. a drink prompt inside Food/Drink);
            # add a small synergy bonus only when top-2 prompts agree closely.
            if (sorted_pos[0] - sorted_pos[1]) <= 1.6:
                eff_pos_logit = float(0.82 * sorted_pos[0] + 0.18 * sorted_pos[1] + 0.12)
            else:
                eff_pos_logit = float(sorted_pos[0])
            eff_pos_prob = _sigmoid_scalar(eff_pos_logit)
        elif len(pos_logits) == 1:
            eff_pos_logit = float(pos_logits[0])
            eff_pos_prob = float(pos_probs[0])
        else:
            eff_pos_logit = -20.0
            eff_pos_prob = 0.0
        best_pos_logit = eff_pos_logit
        best_pos_prob = eff_pos_prob

        if neg_prompts:
            neg_logits, _ = emb_prov.score_image_against_prompts(vec, neg_prompts)
            neg_idx = int(np.argmax(neg_logits))
            best_neg_logit = float(neg_logits[neg_idx])
            best_neg_prompt = neg_prompts[neg_idx]
        else:
            best_neg_logit = -20.0
            best_neg_prompt = ""

        margin = best_pos_logit - best_neg_logit
        # Combine absolute sigmoid presence and contrastive win margin into a smooth confidence in [0, 1]
        contrastive_conf = _sigmoid_scalar(margin * 1.15)
        blended_conf = min(0.99, 0.45 * min(1.0, best_pos_prob * 3.2) + 0.55 * contrastive_conf)

        return {
            "best_pos_logit": round(best_pos_logit, 4),
            "best_pos_prob": round(best_pos_prob, 4),
            "best_pos_prompt": best_pos_prompt,
            "best_neg_logit": round(best_neg_logit, 4),
            "best_neg_prompt": best_neg_prompt,
            "margin": round(margin, 4),
            "confidence": round(blended_conf, 4),
        }

    @staticmethod
    def _passes_semantic_gate(
        score: dict[str, Any],
        min_prob: float,
        min_margin: float,
        high_margin_factor: float = 2.35,
    ) -> bool:
        """
        Dual-track semantic gate:
        1. Standard track: passes both absolute sigmoid probability and contrastive margin.
        2. High-margin adaptive track: when positive semantics decisively beat all negative
           anchors by a wide margin (e.g. +4.5..+13.0 logits) with a non-trivial positive logit,
           recover true positives whose absolute sigmoid bias was slightly conservative.
        """
        prob = float(score["best_pos_prob"])
        margin = float(score["margin"])
        pos_logit = float(score["best_pos_logit"])
        if prob >= min_prob and margin >= min_margin:
            return True
        strong_margin_req = max(min_margin * high_margin_factor, min_margin + 2.6)
        if margin >= strong_margin_req and pos_logit >= -4.9 and prob >= min(0.010, min_prob * 0.08):
            return True
        return False

    def evaluate_gate2_face_crop(
        self,
        emb_prov: EmbeddingProvider,
        crop_vec: np.ndarray,
        candidate: dict[str, Any],
        vlm_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Gate 2: 6-group contrastive competition (G_human vs G_primate/G_animal/G_flora/G_artificial/G_2d_media).
        Eliminates monkeys, flowers, pets, statues, cartoons, and printed/screen portraits!
        """
        if vlm_override is not None:
            is_human = bool(vlm_override.get("is_real_human", False))
            return {
                "bbox_xyxy": candidate["bbox_xyxy"],
                "area_ratio": candidate["area_ratio"],
                "detector_score": candidate["score"],
                "decision": "accept" if is_human else "reject",
                "source": "vlm_gate3",
                "winning_group": "G_human" if is_human else f"vlm:{vlm_override.get('entity_type')}",
                "human_group_prob": float(vlm_override.get("confidence", 0.85)) if is_human else 0.05,
                "margin": 2.0 if is_human else -2.0,
            }

        g2_cfg = self.cfg.taxonomy["face_gates"]["gate2_contrastive"]
        groups: dict[str, list[str]] = g2_cfg["groups"]
        temp = float(g2_cfg.get("temperature", 1.0))

        group_names = list(groups.keys())
        group_max_logits: list[float] = []
        group_max_probs: dict[str, float] = {}

        for g_name in group_names:
            g_logits, g_probs = emb_prov.score_image_against_prompts(crop_vec, groups[g_name])
            group_max_logits.append(float(np.max(g_logits)))
            group_max_probs[g_name] = float(np.max(g_probs))

        logits_arr = np.array(group_max_logits, dtype=np.float32)
        probs_arr = _softmax(logits_arr, temperature=temp)
        group_softmax = {g: round(float(p), 4) for g, p in zip(group_names, probs_arr)}
        group_logits_map = {g: round(float(l), 4) for g, l in zip(group_names, logits_arr)}

        human_logit = group_logits_map["G_human"]
        human_group_prob = group_softmax["G_human"]
        human_abs_prob = group_max_probs["G_human"]

        non_human_pairs = [(g, l) for g, l in group_logits_map.items() if g != "G_human"]
        top_neg_group, top_neg_logit = max(non_human_pairs, key=lambda x: x[1])
        margin = human_logit - top_neg_logit

        accept_prob = float(g2_cfg.get("accept_human_group_prob", 0.58))
        reject_prob = float(g2_cfg.get("reject_human_group_prob", 0.32))
        accept_margin = float(g2_cfg.get("accept_logit_margin", 0.45))
        min_abs_prob = float(g2_cfg.get("min_human_sigmoid_prob", 0.04))

        if (
            human_group_prob >= accept_prob
            and margin >= accept_margin
            and human_abs_prob >= min_abs_prob
        ):
            decision = "accept"
            winning_group = "G_human"
        elif (
            human_group_prob <= reject_prob
            or margin < 0.0
            or human_abs_prob < min_abs_prob * 0.4
        ):
            decision = "reject"
            winning_group = top_neg_group
        else:
            decision = "ambiguous"
            winning_group = f"ambiguous_vs_{top_neg_group}"

        return {
            "bbox_xyxy": candidate["bbox_xyxy"],
            "area_ratio": candidate["area_ratio"],
            "detector_score": candidate["score"],
            "decision": decision,
            "source": "siglip_gate2",
            "winning_group": winning_group,
            "human_group_prob": human_group_prob,
            "human_abs_sigmoid": round(human_abs_prob, 4),
            "margin": round(margin, 4),
            "group_softmax": group_softmax,
        }

    def fuse_photo(
        self,
        *,
        photo_row: dict[str, Any],
        global_vec: np.ndarray,
        signals: dict[str, dict[str, Any]],
        emb_prov: EmbeddingProvider,
    ) -> FusionDecision:
        """Compute all 9 multi-label business tags from versioned signals & rules."""
        pid = photo_row["photo_id"]
        tax = self.cfg.taxonomy
        cats_cfg = tax["categories"]
        fg_cfg = tax["face_gates"]

        exif_dict: dict[str, Any] = {}
        if photo_row.get("exif_json"):
            try:
                exif_dict = json.loads(photo_row["exif_json"])
            except Exception:
                exif_dict = {}

        width = int(photo_row.get("width") or 0)
        height = int(photo_row.get("height") or 0)
        has_camera_exif = bool(photo_row.get("has_camera_exif"))
        folder_hints = str(photo_row.get("folder_hints") or "")
        filenames = str(photo_row.get("filenames") or "")
        first_filename = filenames.split("|")[0].strip() if filenames else ""

        # Optional region embeddings (upper/mid for long images, sky_upper for sky dominance)
        reg_payload = signals.get("region_embeddings", {}).get("payload", {})
        upper_vec = (
            np.asarray(reg_payload["upper_vec"], dtype=np.float32)
            if "upper_vec" in reg_payload
            else None
        )
        mid_vec = (
            np.asarray(reg_payload["mid_vec"], dtype=np.float32)
            if "mid_vec" in reg_payload
            else None
        )
        sky_upper_vec = (
            np.asarray(reg_payload["sky_upper_vec"], dtype=np.float32)
            if "sky_upper_vec" in reg_payload
            else None
        )

        # Text layout signal
        text_sig = signals.get("text_det", {}).get("payload", {})
        ocr_boxes = int(text_sig.get("box_count", 0))
        ocr_density = float(text_sig.get("area_density", 0.0))
        ocr_horiz = float(text_sig.get("horizontal_ratio", 0.0))
        ocr_reg = float(text_sig.get("alignment_regularity", 0.0))

        # ------------------------------------------------------------------
        # Step A: Evaluate Face Gate 1 + Gate 2 (+ optional Gate 3 VLM overrides)
        # ------------------------------------------------------------------
        face_sig = signals.get("face_gate1", {}).get("payload", {})
        candidates: list[dict[str, Any]] = face_sig.get("candidates", [])
        crop_embs_payload = signals.get("face_crop_embeddings", {}).get("payload", {})
        crop_vecs_list: list[list[float]] = crop_embs_payload.get("crop_vectors", [])
        vlm_payload = signals.get("vlm_gate3", {}).get("payload", {})
        vlm_by_bbox: dict[str, dict[str, Any]] = vlm_payload.get("by_bbox", {})

        gate1_passed = [c for c in candidates if c.get("passed_gate1")]
        gate2_reports: list[dict[str, Any]] = []
        verified_faces: list[dict[str, Any]] = []
        ambiguous_bboxes: list[list[float]] = []

        for idx, cand in enumerate(gate1_passed):
            if idx >= len(crop_vecs_list):
                continue
            c_vec = np.asarray(crop_vecs_list[idx], dtype=np.float32)
            bbox_key = json.dumps([round(x, 1) for x in cand["bbox_xyxy"]])
            rep = self.evaluate_gate2_face_crop(
                emb_prov, c_vec, cand, vlm_override=vlm_by_bbox.get(bbox_key)
            )
            gate2_reports.append(rep)
            if rep["decision"] == "accept":
                verified_faces.append(rep)
            elif rep["decision"] == "ambiguous":
                ambiguous_bboxes.append(cand["bbox_xyxy"])

        verified_faces.sort(key=lambda f: float(f["area_ratio"]), reverse=True)
        max_face_area = float(verified_faces[0]["area_ratio"]) if verified_faces else 0.0

        active_tags: dict[str, dict[str, Any]] = {}

        # ------------------------------------------------------------------
        # 1. 是否手机截图 (Metadata Prior + Visual UI + OCR Structured Layout)
        # ------------------------------------------------------------------
        sc_cfg = cats_cfg["是否手机截图"]
        meta_prior = evaluate_screenshot_metadata_prior(
            filename=first_filename,
            folder_hint=folder_hints,
            mime_type=str(photo_row.get("mime_type") or ""),
            width=width,
            height=height,
            has_camera_exif=has_camera_exif,
            exif_dict=exif_dict,
            common_widths=sc_cfg.get("screenshot_common_widths", []),
        )
        # Evaluate visual UI semantics across global_vec and (for long images) upper/mid windows
        ui_eval_vecs = [v for v in (global_vec, upper_vec, mid_vec) if v is not None]
        ui_scores = [
            self._contrastive_score(
                emb_prov, v, sc_cfg["positive_prompts"], sc_cfg["negative_prompts"]
            )
            for v in ui_eval_vecs
        ]
        best_ui = max(ui_scores, key=lambda s: s["margin"])

        if has_camera_exif and not exif_dict.get("is_exif_marked_screenshot"):
            # Real camera hardware EXIF present -> cannot be a native phone screenshot
            sc_final = 0.05
        else:
            ui_visual_score = (
                best_ui["confidence"]
                if (best_ui["margin"] > 0.25 and best_ui["best_pos_prob"] >= 0.08)
                else best_ui["confidence"] * 0.35
            )
            ocr_ui_bonus = 0.0
            if ocr_boxes >= 4 and ocr_horiz >= 0.72 and (ocr_reg >= 0.30 or ocr_density >= 0.04):
                ocr_ui_bonus = 0.16
            if meta_prior["hard_match"]:
                sc_final = max(meta_prior["prior_score"], 0.60 * meta_prior["prior_score"] + 0.40 * ui_visual_score)
            elif (
                best_ui["margin"] >= 1.5
                and best_ui["best_pos_prob"] >= 0.35
                and (
                    meta_prior["prior_score"] >= 0.25
                    or (ocr_boxes >= 3 and ocr_horiz >= 0.65)
                )
            ):
                # Non-EXIF mobile screenshots (including JPGs without "Screenshot" in filename)
                sc_final = min(
                    0.96,
                    max(0.74, 0.30 * meta_prior["prior_score"] + 0.72 * ui_visual_score + ocr_ui_bonus),
                )
            else:
                # For WeChat JPGs without EXIF (prior_score == 0), requires strong UI visual + OCR layout!
                sc_final = min(0.98, 0.35 * meta_prior["prior_score"] + 0.80 * ui_visual_score + ocr_ui_bonus)
                if best_ui["margin"] < 0.30:
                    sc_final = min(sc_final, 0.45)

        if sc_final >= float(sc_cfg.get("min_score", 0.70)):
            active_tags["是否手机截图"] = {
                "tag": "是否手机截图",
                "confidence": round(sc_final, 4),
                "source": "rule+fusion" if meta_prior["prior_score"] > 0.3 else "fusion",
                "evidence": {
                    "metadata_prior": meta_prior,
                    "ui_visual_margin": best_ui["margin"],
                    "ui_pos_prob": best_ui["best_pos_prob"],
                    "ocr_boxes": ocr_boxes,
                },
            }

        # ------------------------------------------------------------------
        # 2. 文档 (Physical paper/invoice/contract/book/ID/whiteboard/PPT + OCR Density)
        # ------------------------------------------------------------------
        doc_cfg = cats_cfg["文档"]
        doc_eval_vecs = [v for v in (global_vec, mid_vec) if v is not None]
        doc_scores = [
            self._contrastive_score(
                emb_prov, v, doc_cfg["positive_prompts"], doc_cfg["negative_prompts"]
            )
            for v in doc_eval_vecs
        ]
        best_doc = max(doc_scores, key=lambda s: s["margin"])
        ocr_doc_boost = 0.0
        if ocr_boxes >= int(doc_cfg.get("min_ocr_boxes_boost", 5)) and ocr_horiz >= 0.60:
            ocr_doc_boost = 0.14 if ocr_density >= 0.03 else 0.08

        # Printed newspaper/book-page old-photo clipping synergy:
        # Gate 2 recognized halftone/2D printed portraits (G_2d_media) + OCR detected printed text captions!
        has_printed_2d_faces = any(
            "G_2d_media" in str(r.get("winning_group", "")) for r in gate2_reports
        )
        printed_clipping_synergy = bool(
            has_printed_2d_faces and ocr_boxes >= 2 and ocr_horiz >= 0.50
        )
        clipping_conf_boost = 0.22 if printed_clipping_synergy else 0.0
        clipping_margin_boost = 2.80 if printed_clipping_synergy else 0.0

        doc_margin_eff = best_doc["margin"] + (ocr_doc_boost * 2.5) + clipping_margin_boost
        prob_relax = 0.50 if printed_clipping_synergy else (0.75 if ocr_doc_boost > 0 else 1.0)
        is_already_pure_screenshot = (
            "是否手机截图" in active_tags and active_tags["是否手机截图"]["confidence"] >= 0.82
        )
        if (
            not is_already_pure_screenshot
            and best_doc["best_pos_prob"] >= float(doc_cfg.get("min_sigmoid_prob", 0.14)) * prob_relax
            and doc_margin_eff >= float(doc_cfg.get("min_logit_margin", 0.45))
        ):
            active_tags["文档"] = {
                "tag": "文档",
                "confidence": round(
                    min(0.99, best_doc["confidence"] + ocr_doc_boost + clipping_conf_boost), 4
                ),
                "source": "fusion",
                "evidence": {
                    "visual_margin": best_doc["margin"],
                    "pos_prob": best_doc["best_pos_prob"],
                    "ocr_boxes": ocr_boxes,
                    "ocr_density": round(ocr_density, 4),
                    "printed_2d_clipping_synergy": printed_clipping_synergy,
                },
            }

        # ------------------------------------------------------------------
        # 3 & 4. 人物 & 合照 (Driven by 3-Gate Verified Real Human Faces!)
        # ------------------------------------------------------------------
        person_cfg = cats_cfg["人物"]
        min_face_area = float(person_cfg.get("min_primary_face_area_ratio", 0.0030))

        has_non_human_face_rejection = any(
            r["decision"] == "reject"
            and r["winning_group"] in ("G_flora", "G_primate", "G_animal", "G_artificial", "G_2d_media")
            for r in gate2_reports
        )

        if verified_faces and max_face_area >= min_face_area:
            top_f = verified_faces[0]
            person_conf = min(
                0.99,
                0.55 * float(top_f["detector_score"]) + 0.45 * float(top_f["human_group_prob"]),
            )
            active_tags["人物"] = {
                "tag": "人物",
                "confidence": round(max(0.75, person_conf), 4),
                "source": top_f["source"],
                "evidence": {
                    "verified_human_faces": len(verified_faces),
                    "max_face_area_ratio": round(max_face_area, 5),
                    "top_face_human_prob": top_f["human_group_prob"],
                    "top_face_margin": top_f["margin"],
                    "rejected_candidates": [
                        {"winning_group": r["winning_group"], "margin": r["margin"]}
                        for r in gate2_reports
                        if r["decision"] == "reject"
                    ],
                },
            }
        elif (
            not verified_faces
            and not has_non_human_face_rejection
            and fg_cfg.get("body_fallback", {}).get("enabled", True)
        ):
            # Full-body / side-profile / back-view / distant person fallback:
            # Recovers real humans whose faces failed Gate 1 (tiny/blurry/low-score),
            # while STILL staying 100% blocked whenever Gate 2 explicitly rejected a flower/monkey/statue/cartoon!
            bf_cfg = fg_cfg["body_fallback"]
            bf_score = self._contrastive_score(
                emb_prov, global_vec, bf_cfg["positive_prompts"], bf_cfg["negative_prompts"]
            )
            if (
                bf_score["best_pos_prob"] >= float(bf_cfg.get("min_sigmoid_prob", 0.22))
                and bf_score["margin"] >= float(bf_cfg.get("min_margin_over_negatives", 1.10))
            ):
                active_tags["人物"] = {
                    "tag": "人物",
                    "confidence": round(min(0.90, bf_score["confidence"]), 4),
                    "source": "body_fallback",
                    "evidence": {
                        "mode": "back_or_side_view_no_frontal_face",
                        "pos_prob": bf_score["best_pos_prob"],
                        "margin": bf_score["margin"],
                    },
                }

        # 合照 (Group photo with foreground passerby filtering!)
        gp_cfg = fg_cfg["group_photo_rules"]
        if (
            cats_cfg.get("合照", {}).get("enabled", True)
            and len(verified_faces) >= int(gp_cfg.get("min_valid_faces", 2))
            and max_face_area >= float(gp_cfg.get("min_foreground_face_area_ratio", 0.0035))
        ):
            second_area = float(verified_faces[1]["area_ratio"])
            sec_ratio = second_area / max(max_face_area, 1e-6)
            req_sec_ratio = float(gp_cfg.get("secondary_to_primary_area_ratio", 0.22))

            is_valid_group = sec_ratio >= req_sec_ratio
            if not is_valid_group and len(verified_faces) >= int(gp_cfg.get("crowd_mode_min_faces", 4)):
                top3_med = float(np.median([float(f["area_ratio"]) for f in verified_faces[:3]]))
                if (top3_med / max(max_face_area, 1e-6)) >= float(
                    gp_cfg.get("crowd_median_to_max_ratio", 0.16)
                ):
                    is_valid_group = True

            if is_valid_group:
                # Count how many faces belong to foreground group (>= 15% of largest face)
                fg_group_faces = [
                    f for f in verified_faces if float(f["area_ratio"]) >= 0.15 * max_face_area
                ]
                if len(fg_group_faces) >= 2:
                    mean_prob = float(np.mean([f["human_group_prob"] for f in fg_group_faces]))
                    active_tags["合照"] = {
                        "tag": "合照",
                        "confidence": round(min(0.99, max(0.78, mean_prob)), 4),
                        "source": "fusion",
                        "evidence": {
                            "foreground_group_people": len(fg_group_faces),
                            "total_verified_faces": len(verified_faces),
                            "second_to_first_area_ratio": round(sec_ratio, 4),
                        },
                    }

        # ------------------------------------------------------------------
        # 5. 宠物 (Domestic pets, explicitly rejecting zoo monkeys/wild animals & plush toys)
        # ------------------------------------------------------------------
        pet_cfg = cats_cfg["宠物"]
        pet_sc = self._contrastive_score(
            emb_prov, global_vec, pet_cfg["positive_prompts"], pet_cfg["negative_prompts"]
        )
        # Extra guard: if Gate 2 explicitly rejected a crop in this photo as G_primate (monkey/ape), suppress 宠物!
        has_primate_rejection = any(r["winning_group"] == "G_primate" for r in gate2_reports)
        if not has_primate_rejection and self._passes_semantic_gate(
            pet_sc,
            float(pet_cfg.get("min_sigmoid_prob", 0.14)),
            float(pet_cfg.get("min_logit_margin", 0.55)),
        ):
            active_tags["宠物"] = {
                "tag": "宠物",
                "confidence": pet_sc["confidence"],
                "source": "fusion",
                "evidence": {
                    "pos_prob": pet_sc["best_pos_prob"],
                    "margin": pet_sc["margin"],
                    "matched_prompt": pet_sc["best_pos_prompt"],
                },
            }

        # ------------------------------------------------------------------
        # 6. 植物 (Main subject flora; raised bar when human portrait dominates foreground)
        # ------------------------------------------------------------------
        pl_cfg = cats_cfg["植物"]
        pl_sc = self._contrastive_score(
            emb_prov, global_vec, pl_cfg["positive_prompts"], pl_cfg["negative_prompts"]
        )
        req_pl_margin = float(pl_cfg.get("min_logit_margin", 0.50))
        if max_face_area > float(pl_cfg.get("strict_when_face_area_above", 0.015)):
            req_pl_margin += 0.50
        if self._passes_semantic_gate(
            pl_sc,
            float(pl_cfg.get("min_sigmoid_prob", 0.15)),
            req_pl_margin,
        ):
            active_tags["植物"] = {
                "tag": "植物",
                "confidence": pl_sc["confidence"],
                "source": "fusion",
                "evidence": {
                    "pos_prob": pl_sc["best_pos_prob"],
                    "margin": pl_sc["margin"],
                },
            }

        # ------------------------------------------------------------------
        # 7. 天空 (Global + Upper-2/3 sky prominence verification)
        # ------------------------------------------------------------------
        sky_cfg = cats_cfg["天空"]
        if max_face_area <= float(sky_cfg.get("max_face_area_ratio_suppress", 0.10)):
            sky_global = self._contrastive_score(
                emb_prov, global_vec, sky_cfg["positive_prompts"], sky_cfg["negative_prompts"]
            )
            sky_upper = (
                self._contrastive_score(
                    emb_prov, sky_upper_vec, sky_cfg["positive_prompts"], sky_cfg["negative_prompts"]
                )
                if sky_upper_vec is not None
                else sky_global
            )
            eff_prob = 0.40 * sky_global["best_pos_prob"] + 0.60 * sky_upper["best_pos_prob"]
            eff_margin = 0.40 * sky_global["margin"] + 0.60 * sky_upper["margin"]
            if (
                eff_prob >= float(sky_cfg.get("min_sigmoid_prob", 0.15))
                and eff_margin >= float(sky_cfg.get("min_logit_margin", 0.45))
            ):
                active_tags["天空"] = {
                    "tag": "天空",
                    "confidence": round(0.40 * sky_global["confidence"] + 0.60 * sky_upper["confidence"], 4),
                    "source": "fusion",
                    "evidence": {
                        "global_margin": sky_global["margin"],
                        "upper_region_margin": sky_upper["margin"],
                        "eff_prob": round(eff_prob, 4),
                    },
                }

        # ------------------------------------------------------------------
        # 8. 风景 (Scenic nature/cityscape, suppressed on giant close-up selfies)
        # ------------------------------------------------------------------
        land_cfg = cats_cfg["风景"]
        if max_face_area <= float(land_cfg.get("max_face_area_ratio_suppress", 0.12)):
            land_sc = self._contrastive_score(
                emb_prov, global_vec, land_cfg["positive_prompts"], land_cfg["negative_prompts"]
            )
            if self._passes_semantic_gate(
                land_sc,
                float(land_cfg.get("min_sigmoid_prob", 0.12)),
                float(land_cfg.get("min_logit_margin", 0.35)),
            ):
                active_tags["风景"] = {
                    "tag": "风景",
                    "confidence": land_sc["confidence"],
                    "source": "fusion",
                    "evidence": {
                        "pos_prob": land_sc["best_pos_prob"],
                        "margin": land_sc["margin"],
                    },
                }

        # ------------------------------------------------------------------
        # 9. 旅游照片 (Trip Session GPS Primary + Folder Hint + Visual Landmark Fallback)
        # ------------------------------------------------------------------
        tr_cfg = cats_cfg["旅游照片"]
        travel_rules = tax.get("travel_rules", {})
        trip_id = photo_row.get("trip_id")

        folder_hit_kw = None
        if travel_rules.get("use_folder_name_hints", True) and folder_hints:
            lower_hint = folder_hints.lower()
            for kw in travel_rules.get("folder_keywords", []):
                if kw.lower() in lower_hint:
                    folder_hit_kw = kw
                    break

        if trip_id:
            active_tags["旅游照片"] = {
                "tag": "旅游照片",
                "confidence": 0.95,
                "source": "trip_cluster",
                "evidence": {"trip_id": trip_id, "folder_keyword": folder_hit_kw},
            }
        elif folder_hit_kw and has_camera_exif:
            active_tags["旅游照片"] = {
                "tag": "旅游照片",
                "confidence": 0.86,
                "source": "folder_hint+exif",
                "evidence": {"folder_keyword": folder_hit_kw},
            }
        else:
            tr_sc = self._contrastive_score(
                emb_prov, global_vec, tr_cfg["positive_prompts"], tr_cfg["negative_prompts"]
            )
            if self._passes_semantic_gate(
                tr_sc,
                float(tr_cfg.get("visual_fallback_min_sigmoid_prob", 0.22)),
                float(tr_cfg.get("visual_fallback_min_logit_margin", 0.80)),
            ):
                active_tags["旅游照片"] = {
                    "tag": "旅游照片",
                    "confidence": round(min(0.92, tr_sc["confidence"]), 4),
                    "source": "visual_landmark_fallback",
                    "evidence": {
                        "pos_prob": tr_sc["best_pos_prob"],
                        "margin": tr_sc["margin"],
                        "matched_prompt": tr_sc["best_pos_prompt"],
                    },
                }

        # ------------------------------------------------------------------
        # 10. 美食/饮品 & Extensible Prompt-Driven Categories in taxonomy.yaml
        # ------------------------------------------------------------------
        core_handled = {
            "是否手机截图",
            "文档",
            "人物",
            "合照",
            "宠物",
            "植物",
            "天空",
            "风景",
            "旅游照片",
        }
        for extra_cat, extra_cfg in cats_cfg.items():
            if extra_cat in core_handled or not isinstance(extra_cfg, dict):
                continue
            pos_list = extra_cfg.get("positive_prompts")
            if not pos_list:
                continue
            neg_list = extra_cfg.get("negative_prompts", [])
            ex_sc = self._contrastive_score(emb_prov, global_vec, pos_list, neg_list)
            if self._passes_semantic_gate(
                ex_sc,
                float(extra_cfg.get("min_sigmoid_prob", 0.18)),
                float(extra_cfg.get("min_logit_margin", 1.75)),
            ):
                active_tags[extra_cat] = {
                    "tag": extra_cat,
                    "confidence": ex_sc["confidence"],
                    "source": "fusion",
                    "evidence": {
                        "pos_prob": ex_sc["best_pos_prob"],
                        "margin": ex_sc["margin"],
                        "matched_prompt": ex_sc["best_pos_prompt"],
                    },
                }

        # ------------------------------------------------------------------
        # Step B: Optional Personal Linear Probe Calibration Blending
        # ------------------------------------------------------------------
        if self.calibrator is not None and self.calibrator.is_available(emb_prov.model_id):
            probe_probs = self.calibrator.predict_probs(emb_prov.model_id, global_vec)
            for tag_name, p_prob in probe_probs.items():
                if tag_name in active_tags:
                    old_c = active_tags[tag_name]["confidence"]
                    blended = 0.65 * old_c + 0.35 * p_prob
                    if p_prob < 0.20 and active_tags[tag_name]["source"] == "fusion":
                        # Personal probe strongly vetoed a borderline zero-shot tag
                        del active_tags[tag_name]
                    else:
                        active_tags[tag_name]["confidence"] = round(blended, 4)
                elif p_prob >= 0.82 and tag_name not in ("人物", "合照"):
                    active_tags[tag_name] = {
                        "tag": tag_name,
                        "confidence": round(p_prob, 4),
                        "source": "probe",
                        "evidence": {"linear_probe_prob": p_prob},
                    }

        # ------------------------------------------------------------------
        # Step B.5: Optional VLM 9-Category Assist Merge (with Fast-System Multimodal Cross-Check!)
        # ------------------------------------------------------------------
        vlm_cls_payload = signals.get("vlm_classify", {}).get("payload")
        if isinstance(vlm_cls_payload, dict) and vlm_cls_payload.get("tags"):
            from src.providers.vlm_provider import sanitize_vlm_tags_with_reason

            allowed_cats = set(cats_cfg.keys())
            raw_vlm_tags = [
                str(t).strip() for t in vlm_cls_payload.get("tags", []) if str(t).strip() in allowed_cats
            ]
            vlm_reason = str(vlm_cls_payload.get("reason", ""))
            vlm_has_body = vlm_cls_payload.get("has_person_head_or_body")
            if not isinstance(vlm_has_body, bool):
                vlm_has_body = None
            vlm_tags = sanitize_vlm_tags_with_reason(
                raw_vlm_tags,
                reason=vlm_reason,
                has_person_head_or_body=vlm_has_body,
            )

            for vtag in vlm_tags:
                # 1. Hard metadata & Gate-2 anti-trap guards
                if vtag == "是否手机截图" and has_camera_exif and not exif_dict.get("is_exif_marked_screenshot"):
                    continue
                if vtag in ("人物", "合照") and has_non_human_face_rejection and not verified_faces:
                    continue
                if vtag == "宠物" and any(r["winning_group"] == "G_primate" for r in gate2_reports):
                    continue

                # 2. Fast/Slow Dual-System Multimodal Cross-Check:
                # Prevent compact 2B VLMs from hallucinating `人物` on hands holding cables/gadgets
                # or forcing unrelated tags onto motherboards, routers, or cardboard boxes!
                if vtag in ("人物", "合照"):
                    if not verified_faces:
                        bf_cfg = fg_cfg.get("body_fallback", {})
                        bf_pos = bf_cfg.get("positive_prompts", [])
                        bf_neg = bf_cfg.get("negative_prompts", [])
                        if bf_pos:
                            bf_check = self._contrastive_score(emb_prov, global_vec, bf_pos, bf_neg)
                            if bf_check["margin"] < 0.0 or bf_check["best_pos_logit"] < -2.8:
                                continue
                        if vtag == "合照":
                            # Without >=2 verified faces, require strong multi-person visual evidence
                            continue
                elif vtag in cats_cfg and isinstance(cats_cfg[vtag], dict):
                    c_pos = cats_cfg[vtag].get("positive_prompts")
                    c_neg = cats_cfg[vtag].get("negative_prompts", [])
                    if c_pos:
                        v_check = self._contrastive_score(emb_prov, global_vec, c_pos, c_neg)
                        if v_check["margin"] < -0.45 or v_check["best_pos_logit"] < -4.8:
                            continue

                if vtag not in active_tags:
                    active_tags[vtag] = {
                        "tag": vtag,
                        "confidence": round(float(vlm_cls_payload.get("confidence", 0.84)), 4),
                        "source": "vlm_assist",
                        "evidence": {"vlm_reason": vlm_reason},
                    }

        # ------------------------------------------------------------------
        # Step C: Cross-Category Priority & Suppression Matrix
        # (Prevents mobile screenshots & printed documents from polluting life albums!)
        # ------------------------------------------------------------------
        sup_cfg = tax.get("suppression_rules", {})
        suppressed: list[dict[str, Any]] = []

        sc_tag = active_tags.get("是否手机截图")
        ws_cfg = sup_cfg.get("when_screenshot", {})
        if sc_tag and sc_tag["confidence"] >= float(ws_cfg.get("trigger_confidence", 0.72)):
            for target in ws_cfg.get("suppress_tags", []):
                if target in active_tags:
                    removed = active_tags.pop(target)
                    suppressed.append(
                        {"tag": target, "suppressed_by": "是否手机截图", "prev_conf": removed["confidence"]}
                    )

        doc_tag = active_tags.get("文档")
        wd_cfg = sup_cfg.get("when_document", {})
        if doc_tag and doc_tag["confidence"] >= float(wd_cfg.get("trigger_confidence", 0.76)):
            for target in wd_cfg.get("suppress_tags", []):
                if target in active_tags:
                    removed = active_tags.pop(target)
                    suppressed.append(
                        {"tag": target, "suppressed_by": "文档", "prev_conf": removed["confidence"]}
                    )
            face_cap = float(wd_cfg.get("suppress_person_if_max_face_area_below", 0.05))
            if max_face_area < face_cap:
                for p_target in ("人物", "合照"):
                    if p_target in active_tags:
                        removed = active_tags.pop(p_target)
                        suppressed.append(
                            {
                                "tag": p_target,
                                "suppressed_by": "文档(小面积印刷/证件头像)",
                                "prev_conf": removed["confidence"],
                            }
                        )

        if suppressed:
            for keeper in ("是否手机截图", "文档"):
                if keeper in active_tags:
                    active_tags[keeper]["evidence"]["suppressed_tags"] = suppressed

        sorted_tags = sorted(active_tags.values(), key=lambda x: x["confidence"], reverse=True)
        return FusionDecision(
            photo_id=pid,
            predicted_tags=sorted_tags,
            gate2_face_reports=gate2_reports,
            ambiguous_crops_for_vlm=ambiguous_bboxes,
            suppressed_tags=suppressed,
        )
