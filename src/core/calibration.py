"""Optional Personal Data Linear Probe Calibration Head on frozen embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np


class LinearProbeCalibrator:
    """
    Trains & evaluates lightweight per-tag LogisticRegression classifiers on frozen image embeddings
    using user positive/negative tag overrides (`state='active' | 'rejected'`).
    Requires zero backbone fine-tuning and trains in < 2 seconds on CPU.
    """

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir

    def _probe_path(self, model_id: str) -> Path:
        return self.models_dir / f"linear_probe_{model_id}.joblib"

    def is_available(self, model_id: str) -> bool:
        return self._probe_path(model_id).exists()

    def train_from_overrides(
        self,
        model_id: str,
        overrides: list[dict[str, Any]],
        embeddings_map: dict[str, np.ndarray],
        min_samples_per_class: int = 4,
    ) -> dict[str, Any]:
        from sklearn.linear_model import LogisticRegression

        by_tag: dict[str, tuple[list[np.ndarray], list[int]]] = {}
        for row in overrides:
            pid = row["photo_id"]
            if pid not in embeddings_map:
                continue
            tag = row["tag"]
            label = 1 if row["state"] == "active" else 0
            xs, ys = by_tag.setdefault(tag, ([], []))
            xs.append(embeddings_map[pid])
            ys.append(label)

        trained_heads: dict[str, Any] = {}
        stats: dict[str, Any] = {}
        for tag, (xs, ys) in by_tag.items():
            pos_cnt = sum(ys)
            neg_cnt = len(ys) - pos_cnt
            if pos_cnt < min_samples_per_class or neg_cnt < min_samples_per_class:
                stats[tag] = {
                    "status": "skipped_insufficient_samples",
                    "positives": pos_cnt,
                    "negatives": neg_cnt,
                }
                continue
            x_mat = np.stack(xs, axis=0)
            y_arr = np.array(ys, dtype=np.int32)
            clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500)
            clf.fit(x_mat, y_arr)
            trained_heads[tag] = clf
            stats[tag] = {"status": "trained", "positives": pos_cnt, "negatives": neg_cnt}

        if trained_heads:
            out_path = self._probe_path(model_id)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model_id": model_id, "heads": trained_heads}, out_path)

        return {"model_id": model_id, "trained_tags": list(trained_heads.keys()), "details": stats}

    def predict_probs(self, model_id: str, image_vec: np.ndarray) -> dict[str, float]:
        path = self._probe_path(model_id)
        if not path.exists():
            return {}
        bundle = joblib.load(path)
        heads: dict[str, Any] = bundle.get("heads", {})
        x = np.asarray(image_vec, dtype=np.float32).reshape(1, -1)
        out: dict[str, float] = {}
        for tag, clf in heads.items():
            prob = float(clf.predict_proba(x)[0, 1])
            out[tag] = round(prob, 4)
        return out
