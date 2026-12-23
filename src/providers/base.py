"""Abstract interfaces and standardized DTOs decoupling business logic from ML models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class EmbeddingOutput:
    model_id: str
    dim: int
    vector: np.ndarray  # L2-normalized float32 vector (D,)
    logit_scale: float = 1.0
    logit_bias: float = 0.0


@dataclass
class FaceCandidate:
    bbox_xyxy: list[float]          # [x1, y1, x2, y2] in working image pixel coords
    norm_bbox_xyxy: list[float]     # [x1/W, y1/H, x2/W, y2/H] in [0, 1]
    score: float
    landmarks_5: list[list[float]]  # [[lx,ly], [rx,ry], [nx,ny], [mlx,mly], [mrx,mry]]
    area_ratio: float
    short_edge_px: float
    passed_gate1: bool
    gate1_reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FaceDetectionSignal:
    model_id: str
    image_width: int
    image_height: int
    candidates: list[FaceCandidate] = field(default_factory=list)

    @property
    def gate1_passed_faces(self) -> list[FaceCandidate]:
        return [c for c in self.candidates if c.passed_gate1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass
class TextBoxItem:
    bbox_xyxy: list[float]
    score: float
    width: float
    height: float
    is_horizontal: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TextLayoutSignal:
    model_id: str
    box_count: int
    area_density: float
    horizontal_ratio: float
    median_aspect_ratio: float
    alignment_regularity: float
    boxes: list[TextBoxItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "box_count": self.box_count,
            "area_density": round(self.area_density, 5),
            "horizontal_ratio": round(self.horizontal_ratio, 4),
            "median_aspect_ratio": round(self.median_aspect_ratio, 4),
            "alignment_regularity": round(self.alignment_regularity, 4),
            "boxes": [b.to_dict() for b in self.boxes[:50]],  # cap stored boxes payload
        }


@dataclass
class VerifierResult:
    model_id: str
    is_real_human: bool
    entity_type: str
    confidence: float
    raw_json: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EmbeddingProvider(ABC):
    """Abstract interface for visual-semantic embedding & zero-shot prompt scoring."""

    model_id: str
    embedding_dim: int

    @abstractmethod
    def embed_images(self, images: list[Image.Image]) -> list[EmbeddingOutput]:
        """Encode a batch of PIL RGB images into L2-normalized vectors."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode text prompts into L2-normalized float32 matrix (N, D)."""

    @abstractmethod
    def score_image_against_prompts(
        self, image_vec: np.ndarray, prompts: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (calibrated_logits, sigmoid_probs) for given prompts."""

    @abstractmethod
    def ensure_prompt_cache(self, prompts: list[str], digest: str) -> None:
        """Precompute and cache static prompts, unloading text tower if configured."""

    def unload(self) -> None:
        """Release GPU/memory resources when idle."""


class FaceProvider(ABC):
    """Abstract interface for face + 5-landmark detection with Gate 1 geometry checks."""

    model_id: str

    @abstractmethod
    def detect(self, image: Image.Image, gate1_cfg: dict[str, Any]) -> FaceDetectionSignal:
        """Detect faces and evaluate Gate 1 geometric/keypoint constraints."""

    def unload(self) -> None:
        """Release GPU/memory resources when idle."""


class TextDetProvider(ABC):
    """Abstract interface for fast text line layout detection (no OCR recognition needed)."""

    model_id: str

    @abstractmethod
    def detect_layout(self, image: Image.Image) -> TextLayoutSignal:
        """Detect text boxes and compute layout density/regularity metrics."""

    def unload(self) -> None:
        """Release GPU/memory resources when idle."""


class VerifierProvider(ABC):
    """Abstract interface for lazy-loaded Gate 3 VLM verification on ambiguous crops."""

    model_id: str

    @abstractmethod
    def verify_face_crop(
        self, full_image: Image.Image, crop_image: Image.Image
    ) -> VerifierResult:
        """Adjudicate whether an ambiguous crop is a real living human."""

    def classify_photo_9cat(
        self, image: Image.Image, context_hints: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Optional full 9-category structured adjudication for untagged or borderline photos."""
        return None

    def unload(self) -> None:
        """Unload VLM immediately after review queue drains."""
