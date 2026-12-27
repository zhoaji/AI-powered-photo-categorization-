"""Tier-2 Online Personal Calibration: Few-Shot Prototype Memory + Background-Anchor Logistic Probe."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np


def _l2_norm(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(n, 1e-8)


class LinearProbeCalibrator:
    """
    Hybrid Online Personal Learner on frozen SigLIP 2 image embeddings:
    1. Few-Shot Prototype Memory (works immediately from >= 1 user tag lock or rejection!):
       - Positive prototypes rescue visually similar personal photos (e.g. niche dishes, venues).
       - Negative prototypes veto recurring personal false positives across similar shots.
    2. Calibrated Logistic Regression Head (activates once >= 2 positive samples exist, pairing
       explicit user rejections with distant background anchor vectors from the library).
    Trains in < 30 ms on CPU with zero GPU VRAM overhead.
    """

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _probe_path(self, model_id: str) -> Path:
        return self.models_dir / f"linear_probe_{model_id}.joblib"

    def is_available(self, model_id: str) -> bool:
        return self._probe_path(model_id).exists()

    def _load_bundle(self, model_id: str) -> dict[str, Any] | None:
        path = self._probe_path(model_id)
        if not path.exists():
            return None
        mtime = path.stat().st_mtime
        cached = self._cache.get(model_id)
        if cached and abs(cached[0] - mtime) < 1e-6:
            return cached[1]
        bundle = joblib.load(path)
        self._cache[model_id] = (mtime, bundle)
        return bundle

    def _format_status(self, model_id: str, bundle: dict[str, Any] | None) -> dict[str, Any]:
        if not bundle:
            return {
                "available": False,
                "model_id": model_id,
                "learned_tags": [],
                "trained_categories": [],
                "logistic_tags": [],
                "total_overrides": 0,
                "total_override_samples": 0,
                "updated_at": None,
            }
        learned = list(bundle.get("learned_tags", []))
        total_ov = int(bundle.get("total_overrides", 0))
        return {
            "available": bool(learned),
            "model_id": model_id,
            "learned_tags": learned,
            "trained_categories": learned,
            "logistic_tags": list(bundle.get("heads", {}).keys()),
            "total_overrides": total_ov,
            "total_override_samples": total_ov,
            "updated_at": bundle.get("updated_at"),
        }

    def get_status(self, model_id: str) -> dict[str, Any]:
        return self._format_status(model_id, self._load_bundle(model_id))

    def train_from_overrides(
        self,
        model_id: str,
        overrides: list[dict[str, Any]],
        embeddings_map: dict[str, np.ndarray],
        min_samples_per_class: int = 2,
    ) -> dict[str, Any]:
        from sklearn.linear_model import LogisticRegression

        by_tag_pos: dict[str, list[np.ndarray]] = {}
        by_tag_neg: dict[str, list[np.ndarray]] = {}
        pos_pids_by_tag: dict[str, set[str]] = {}
        valid_override_count = 0

        for row in overrides:
            pid = row["photo_id"]
            if pid not in embeddings_map:
                continue
            valid_override_count += 1
            tag = str(row["tag"])
            vec = _l2_norm(embeddings_map[pid]).reshape(-1)
            if row["state"] == "active":
                by_tag_pos.setdefault(tag, []).append(vec)
                pos_pids_by_tag.setdefault(tag, set()).add(pid)
            else:
                by_tag_neg.setdefault(tag, []).append(vec)

        all_tags = sorted(set(by_tag_pos.keys()) | set(by_tag_neg.keys()))
        if not all_tags:
            out_path = self._probe_path(model_id)
            if out_path.exists():
                out_path.unlink()
            self._cache.pop(model_id, None)
            base = self._format_status(model_id, None)
            return {**base, "trained_tags": [], "details": {}}

        all_library_items = [(pid, _l2_norm(v).reshape(-1)) for pid, v in embeddings_map.items()]
        # Structural geometry/OCR categories should not expand positive prototypes without Gate A
        structural_only_pos_skip = {"是否手机截图"}

        pos_protos: dict[str, np.ndarray] = {}
        pos_bg_p80: dict[str, float] = {}
        neg_protos: dict[str, np.ndarray] = {}
        trained_heads: dict[str, Any] = {}
        stats: dict[str, Any] = {}

        for tag in all_tags:
            p_vecs = by_tag_pos.get(tag, [])
            n_vecs = list(by_tag_neg.get(tag, []))
            excluded_pids = pos_pids_by_tag.get(tag, set())
            if p_vecs and tag not in structural_only_pos_skip:
                pos_mat = np.stack(p_vecs, axis=0)
                pos_protos[tag] = pos_mat
                other_sims = [
                    float(np.max(pos_mat @ cand_v))
                    for pid, cand_v in all_library_items
                    if pid not in excluded_pids
                ]
                pos_bg_p80[tag] = float(np.percentile(other_sims, 80)) if other_sims else 0.45
            if n_vecs:
                neg_protos[tag] = np.stack(n_vecs, axis=0)

            explicit_neg_cnt = len(n_vecs)
            # Supplement background negatives from distant library photos when user only locked positives
            if (
                tag not in structural_only_pos_skip
                and len(p_vecs) >= min_samples_per_class
                and len(n_vecs) < max(min_samples_per_class, len(p_vecs) * 2)
            ):
                pos_mat = np.stack(p_vecs, axis=0)
                bg_candidates: list[tuple[float, np.ndarray]] = []
                for pid, cand_v in all_library_items:
                    if pid in excluded_pids:
                        continue
                    max_sim = float(np.max(pos_mat @ cand_v))
                    if max_sim < 0.62:
                        bg_candidates.append((max_sim, cand_v))
                bg_candidates.sort(key=lambda item: item[0])
                needed = min(len(bg_candidates), max(min_samples_per_class, len(p_vecs) * 3) - len(n_vecs))
                if needed > 0:
                    # Pick evenly spaced distant background anchors
                    step = max(1, len(bg_candidates) // needed)
                    for idx in range(0, len(bg_candidates), step):
                        if len(n_vecs) >= explicit_neg_cnt + needed:
                            break
                        n_vecs.append(bg_candidates[idx][1])

            if (
                tag not in structural_only_pos_skip
                and len(p_vecs) >= min_samples_per_class
                and len(n_vecs) >= min_samples_per_class
            ):
                x_mat = np.concatenate([np.stack(p_vecs, axis=0), np.stack(n_vecs, axis=0)], axis=0)
                y_arr = np.array([1] * len(p_vecs) + [0] * len(n_vecs), dtype=np.int32)
                clf = LogisticRegression(C=3.0, class_weight="balanced", max_iter=500)
                clf.fit(x_mat, y_arr)
                trained_heads[tag] = clf
                stats[tag] = {
                    "status": "trained_hybrid",
                    "positives": len(p_vecs),
                    "explicit_negatives": explicit_neg_cnt,
                    "total_negatives": len(n_vecs),
                }
            else:
                stats[tag] = {
                    "status": "prototype_memory_active",
                    "positives": len(p_vecs),
                    "explicit_negatives": explicit_neg_cnt,
                }

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        bundle = {
            "model_id": model_id,
            "heads": trained_heads,
            "pos_protos": pos_protos,
            "pos_bg_p80": pos_bg_p80,
            "neg_protos": neg_protos,
            "learned_tags": all_tags,
            "total_overrides": valid_override_count,
            "updated_at": now_iso,
        }
        out_path = self._probe_path(model_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, out_path)
        self._cache[model_id] = (out_path.stat().st_mtime, bundle)

        base = self._format_status(model_id, bundle)
        return {
            **base,
            "trained_tags": list(trained_heads.keys()),
            "details": stats,
        }

    def predict_probs(self, model_id: str, image_vec: np.ndarray) -> dict[str, float]:
        bundle = self._load_bundle(model_id)
        if not bundle:
            return {}
        heads: dict[str, Any] = bundle.get("heads", {})
        pos_protos: dict[str, np.ndarray] = bundle.get("pos_protos", {})
        pos_bg_p80: dict[str, float] = bundle.get("pos_bg_p80", {})
        neg_protos: dict[str, np.ndarray] = bundle.get("neg_protos", {})
        tags = set(heads.keys()) | set(pos_protos.keys()) | set(neg_protos.keys())

        x_norm = _l2_norm(image_vec).reshape(-1)
        x_2d = x_norm.reshape(1, -1)
        out: dict[str, float] = {}

        for tag in tags:
            max_pos_sim = float(np.max(pos_protos[tag] @ x_norm)) if tag in pos_protos else -1.0
            max_neg_sim = float(np.max(neg_protos[tag] @ x_norm)) if tag in neg_protos else -1.0
            bg_ref = float(pos_bg_p80.get(tag, 0.45))

            # Strong explicit negative prototype match -> veto false positive
            if max_neg_sim >= 0.85 and max_neg_sim > (max_pos_sim + 0.04):
                out[tag] = 0.06
                continue

            lr_prob: float | None = None
            if tag in heads:
                lr_prob = float(heads[tag].predict_proba(x_2d)[0, 1])

            proto_prob: float | None = None
            if (
                max_pos_sim >= 0.77
                and (max_pos_sim - bg_ref) >= 0.08
                and max_pos_sim > (max_neg_sim + 0.06)
            ):
                # Map cosine similarity [0.77, 0.95] -> [0.83, 0.97]
                proto_prob = min(0.97, 0.83 + (max_pos_sim - 0.77) * 0.78)

            if lr_prob is not None and proto_prob is not None:
                out[tag] = round(max(proto_prob, 0.65 * lr_prob + 0.35 * proto_prob), 4)
            elif proto_prob is not None:
                out[tag] = round(proto_prob, 4)
            elif lr_prob is not None:
                out[tag] = round(lr_prob, 4)

        return out
