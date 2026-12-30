"""Gate-2-Verified Real Human Face Identity Extraction & Incremental Person Clustering (SFace 128-D)."""

from __future__ import annotations

import math
import shutil
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.providers.trt_runner import UnifiedModelSession

# Standard 112x112 5-landmark reference coordinates (viewer-left eye, viewer-right eye, nose, left mouth, right mouth)
ARC_REF_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Official SFace cosine threshold is 0.363; 0.395 avoids false merges while grouping same person reliably
PERSON_MATCH_THRESHOLD = 0.395


class SFaceIdentityExtractor:
    """
    Extracts 128-D normalized identity embeddings and 160x160 circular-ready face avatars
    strictly for faces that have ALREADY passed SCRFD Gate 1 + SigLIP 2 Contrastive Gate 2.
    """

    def __init__(self, models_dir: Path, thumbs_dir: Path | None = None) -> None:
        self.models_dir = models_dir
        self.avatars_dir = (thumbs_dir / "avatars") if thumbs_dir is not None else (models_dir.parent / "thumbs" / "avatars")
        self.onnx_path = models_dir / "sface" / "face_recognition_sface_2021dec.onnx"
        self._lock = threading.Lock()
        self._cv2_rec: Any = None
        self._ort_sess: UnifiedModelSession | None = None
        self._initialized = False
        self._available = False

    def _ensure_loaded(self) -> bool:
        if self._initialized:
            return self._available
        with self._lock:
            if self._initialized:
                return self._available
            self._initialized = True

            # Auto-seed from sibling LFM3-Photo-Studio workspace if not yet downloaded
            if not self.onnx_path.is_file():
                sibling = Path("/home/nvidia/Desktop/LFM3-Photo-Studio/models/face_recognition_sface_2021dec.onnx")
                if sibling.is_file():
                    self.onnx_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sibling, self.onnx_path)

            if not self.onnx_path.is_file():
                self._available = False
                return False

            self.avatars_dir.mkdir(parents=True, exist_ok=True)
            if hasattr(cv2, "FaceRecognizerSF"):
                try:
                    self._cv2_rec = cv2.FaceRecognizerSF.create(str(self.onnx_path), "")
                    self._available = True
                    return True
                except Exception:
                    self._cv2_rec = None

            try:
                self._ort_sess = UnifiedModelSession(
                    onnx_path=self.onnx_path,
                    prefer_tensorrt=False,
                    fp16=False,
                    engine_tag="sface",
                )
                self._available = True
            except Exception:
                self._available = False
            return self._available

    @staticmethod
    def _order_landmarks(kps: list[list[float]]) -> np.ndarray:
        pts = np.asarray(kps, dtype=np.float32).reshape(5, 2).copy()
        if pts[0, 0] > pts[1, 0]:
            pts[[0, 1]] = pts[[1, 0]]
        if pts[3, 0] > pts[4, 0]:
            pts[[3, 4]] = pts[[4, 3]]
        return pts

    def _embed_single_face(self, bgr: np.ndarray, bbox_xyxy: list[float], kps_5: np.ndarray, score: float) -> list[float] | None:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)

        with self._lock:
            if self._cv2_rec is not None:
                face_row = np.array(
                    [
                        x1,
                        y1,
                        bw,
                        bh,
                        kps_5[0, 0],
                        kps_5[0, 1],
                        kps_5[1, 0],
                        kps_5[1, 1],
                        kps_5[2, 0],
                        kps_5[2, 1],
                        kps_5[3, 0],
                        kps_5[3, 1],
                        kps_5[4, 0],
                        kps_5[4, 1],
                        score,
                    ],
                    dtype=np.float32,
                ).reshape(1, 15)
                aligned = self._cv2_rec.alignCrop(bgr, face_row)
                feat = self._cv2_rec.feature(aligned).flatten().astype(np.float32)
            elif self._ort_sess is not None:
                mat, _ = cv2.estimateAffinePartial2D(kps_5, ARC_REF_112, method=cv2.LMEDS)
                if mat is None:
                    return None
                aligned = cv2.warpAffine(bgr, mat, (112, 112), borderValue=0.0)
                blob = np.transpose(aligned.astype(np.float32), (2, 0, 1))[None, ...]
                inp_name = self._ort_sess.input_names[0]
                outs = self._ort_sess.run({inp_name: np.ascontiguousarray(blob)})
                feat = next(iter(outs.values())).flatten().astype(np.float32)
            else:
                return None

        norm = float(np.linalg.norm(feat))
        if norm <= 1e-6 or not math.isfinite(norm):
            return None
        return np.round(feat / norm, 6).tolist()

    def extract_verified_faces(
        self,
        photo_id: str,
        work_img: Image.Image | np.ndarray,
        verified_candidates: list[dict[str, Any]],
        *,
        avatars_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        """
        Given Gate-2-verified real human face candidates on work_img (PIL Image or uint8 RGB ndarray),
        produce avatar crops and 128-D SFace embeddings.
        """
        if not verified_candidates or not self._ensure_loaded():
            return []

        from src.core.hw_accel import atomic_write_webp_array

        target_avatars_dir = avatars_dir or self.avatars_dir

        if isinstance(work_img, np.ndarray):
            rgb = np.ascontiguousarray(work_img, dtype=np.uint8)
        else:
            rgb = np.asarray(work_img.convert("RGB"), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        img_h, img_w = rgb.shape[:2]

        extracted: list[dict[str, Any]] = []
        for idx, cand in enumerate(verified_candidates[:20]):
            bbox = cand["bbox_xyxy"]
            kps_raw = cand.get("landmarks_5")
            if not kps_raw or len(kps_raw) != 5:
                continue
            score = float(cand.get("score", cand.get("detector_score", 0.8)))
            kps_5 = self._order_landmarks(kps_raw)
            emb = self._embed_single_face(bgr, bbox, kps_5, score)
            if not emb:
                continue

            x1, y1, x2, y2 = [float(v) for v in bbox]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            cx = x1 + bw * 0.5
            cy = y1 + bh * 0.46
            half = max(bw, bh) * 0.75
            ax1 = max(0, int(round(cx - half)))
            ay1 = max(0, int(round(cy - half)))
            ax2 = min(img_w, int(round(cx + half)))
            ay2 = min(img_h, int(round(cy + half)))
            if ax2 - ax1 < 16 or ay2 - ay1 < 16:
                continue

            avatar_sub = target_avatars_dir / photo_id[:2]
            avatar_sub.mkdir(parents=True, exist_ok=True)
            avatar_file = avatar_sub / f"face_{photo_id}_{idx}.webp"
            if not avatar_file.exists():
                crop_arr = cv2.resize(rgb[ay1:ay2, ax1:ax2], (160, 160), interpolation=cv2.INTER_AREA)
                atomic_write_webp_array(crop_arr, avatar_file, quality=84)

            extracted.append(
                {
                    "bbox_xyxy": [round(float(v), 2) for v in bbox],
                    "norm_bbox": [
                        round(x1 / max(1, img_w), 4),
                        round(y1 / max(1, img_h), 4),
                        round(bw / max(1, img_w), 4),
                        round(bh / max(1, img_h), 4),
                    ],
                    "score": round(score, 4),
                    "avatar_path": str(avatar_file),
                    "embedding": emb,
                }
            )
        return extracted
