"""SCRFD-10G Face & 5-Landmark Detector with Gate 1 Geometric/Keypoint Anti-False-Positive Verification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.providers.base import FaceCandidate, FaceDetectionSignal, FaceProvider
from src.providers.trt_runner import UnifiedModelSession


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDProvider(FaceProvider):
    """InsightFace SCRFD-10G (det_10g.onnx) running on shared Orin TensorRT 10.3 FP16 context."""

    FEAT_STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, model_id: str, pcfg: dict[str, Any], models_dir: Path) -> None:
        self.model_id = model_id
        self.pcfg = pcfg
        self.onnx_path = models_dir / pcfg["local_subdir"] / pcfg["onnx_filename"]
        self.input_size = int(pcfg.get("input_size", 640))
        self.prefer_tensorrt = bool(pcfg.get("prefer_tensorrt", True))
        self.fp16 = bool(pcfg.get("fp16", True))
        self.primary_thresh = float(pcfg.get("primary_score_thresh", 0.70))
        self.secondary_thresh = float(pcfg.get("secondary_score_thresh", 0.58))
        self.nms_thresh = float(pcfg.get("nms_thresh", 0.40))
        self._session: UnifiedModelSession | None = None
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _get_session(self) -> UnifiedModelSession:
        if self._session is None:
            if not self.onnx_path.exists():
                raise FileNotFoundError(f"SCRFD ONNX not found: {self.onnx_path}")
            s = self.input_size
            # Inspect actual input tensor name with onnx
            import onnx

            m = onnx.load(str(self.onnx_path), load_external_data=False)
            inp_name = m.graph.input[0].name
            profiles = {inp_name: ((1, 3, s, s), (1, 3, s, s), (1, 3, s, s))}
            self._session = UnifiedModelSession(
                onnx_path=self.onnx_path,
                prefer_tensorrt=self.prefer_tensorrt,
                fp16=self.fp16,
                input_profiles=profiles,
                engine_tag=f"s{s}",
            )
        return self._session

    def _get_anchor_centers(self, feat_h: int, feat_w: int, stride: int) -> np.ndarray:
        key = (feat_h, feat_w, stride)
        if key not in self._anchor_cache:
            gy, gx = np.mgrid[:feat_h, :feat_w]
            centers = np.stack([gx, gy], axis=-1).astype(np.float32) * stride
            centers = centers.reshape(-1, 2)
            if self.NUM_ANCHORS > 1:
                centers = np.repeat(centers, self.NUM_ANCHORS, axis=0)
            self._anchor_cache[key] = centers
        return self._anchor_cache[key]

    @staticmethod
    def _evaluate_gate1(
        *,
        bbox: np.ndarray,
        score: float,
        kps: np.ndarray,
        img_w: int,
        img_h: int,
        min_req_score: float,
        gate1_cfg: dict[str, Any],
    ) -> tuple[bool, str]:
        """
        Gate 1 geometric & 5-keypoint topology check.
        Eliminates ~80% of pareidolia false positives (flowers, wheels, sockets, blurred background specks).
        """
        if score < min_req_score:
            return False, f"low_detector_score({score:.3f}<{min_req_score:.3f})"

        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 2.0 or bh <= 2.0:
            return False, "degenerate_bbox"

        # Normalize short edge to 1280px working image scale
        norm_scale = 1280.0 / max(1, max(img_w, img_h))
        short_norm = min(bw, bh) * norm_scale
        min_short = float(gate1_cfg.get("min_short_edge_px_at_1280", 24))
        if short_norm < min_short:
            return False, f"tiny_background_face({short_norm:.1f}px<{min_short}px)"

        aspect = bw / bh
        min_ar = float(gate1_cfg.get("min_aspect_ratio", 0.52))
        max_ar = float(gate1_cfg.get("max_aspect_ratio", 1.48))
        if not (min_ar <= aspect <= max_ar):
            return False, f"abnormal_aspect_ratio({aspect:.2f})"

        # 5-landmark topology: [left_eye, right_eye, nose, mouth_left, mouth_right]
        le, re, nose, ml, mr = kps[0], kps[1], kps[2], kps[3], kps[4]

        # Check all keypoints lie within expanded bbox margin
        pad_x = 0.20 * bw
        pad_y = 0.20 * bh
        for pt in (le, re, nose, ml, mr):
            if not (x1 - pad_x <= pt[0] <= x2 + pad_x and y1 - pad_y <= pt[1] <= y2 + pad_y):
                return False, "keypoint_outside_bbox"

        eye_dist = float(math.hypot(float(re[0] - le[0]), float(re[1] - le[1])))
        eye_dist_ratio = eye_dist / bw
        min_ed = float(gate1_cfg.get("min_eye_dist_ratio", 0.16))
        max_ed = float(gate1_cfg.get("max_eye_dist_ratio", 0.75))
        if not (min_ed <= eye_dist_ratio <= max_ed):
            return False, f"abnormal_eye_spacing({eye_dist_ratio:.2f})"

        # Vertical anatomical order along face axis (handles normal upright/tilted portraits)
        eye_mid_y = 0.5 * float(le[1] + re[1])
        mouth_mid_y = 0.5 * float(ml[1] + mr[1])
        nose_y = float(nose[1])
        eye_tilt = abs(float(re[1] - le[1])) / max(1.0, eye_dist)
        max_tilt = float(gate1_cfg.get("max_eye_tilt_ratio", 0.55))

        if eye_tilt <= max_tilt:
            if not (eye_mid_y < nose_y + 0.06 * bh and nose_y < mouth_mid_y + 0.06 * bh and eye_mid_y < mouth_mid_y):
                return False, "inverted_or_scrambled_facial_landmarks"

        return True, "ok"

    def detect(self, image: Image.Image, gate1_cfg: dict[str, Any]) -> FaceDetectionSignal:
        rgb = np.asarray(image.convert("RGB") if image.mode != "RGB" else image, dtype=np.uint8)
        return self.detect_rgb(rgb, gate1_cfg)

    def detect_rgb(
        self,
        rgb: np.ndarray,
        gate1_cfg: dict[str, Any],
        *,
        use_cuda_preprocess: bool = True,
    ) -> FaceDetectionSignal:
        sess = self._get_session()
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        img_h, img_w = rgb.shape[:2]
        s = self.input_size

        # Aspect-preserving letterbox resize
        im_ratio = float(img_h) / float(img_w)
        if im_ratio > 1.0:
            new_h = s
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = s
            new_h = max(1, int(round(new_w * im_ratio)))
        det_scale = float(new_h) / float(img_h)

        inp_name = sess.input_names[0]
        raw_outs: dict[str, np.ndarray] | None = None

        if use_cuda_preprocess and sess.is_tensorrt:
            from src.core.hw_accel import get_native_accel
            from src.providers.trt_runner import get_shared_cuda

            cuda = get_shared_cuda()
            native = get_native_accel()
            if cuda.stage_rgb_for_preprocess(rgb):
                crops = np.array([[0.0, 0.0, float(img_w), float(img_h)]], dtype=np.float32)
                rects = np.array([[0, 0, new_w, new_h]], dtype=np.int32)
                inv_128 = 1.0 / 128.0
                raw_outs = sess.run_device_populated(
                    inp_name,
                    (1, 3, s, s),
                    lambda d_ptr, is_fp16, stream_h: native.cuda_crop_resize_norm_to_device(
                        crops_xyxy=crops,
                        dst_rects_xywh=rects,
                        dst_w=s,
                        dst_h=s,
                        pad_u8=0,
                        swap_rb=False,
                        inv_scale=1.0,
                        mean=(127.5, 127.5, 127.5),
                        inv_std=(inv_128, inv_128, inv_128),
                        dst_device_ptr=d_ptr,
                        out_is_fp16=is_fp16,
                        stream_handle=stream_h,
                    ),
                )

        if raw_outs is None:
            resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            det_img = np.zeros((s, s, 3), dtype=np.uint8)
            det_img[:new_h, :new_w, :] = resized
            blob = (det_img.astype(np.float32) - 127.5) / 128.0
            blob = np.transpose(blob, (2, 0, 1))[None, ...]  # (1, 3, S, S)
            raw_outs = sess.run({inp_name: np.ascontiguousarray(blob)})

        # Group outputs by last dimension (1=score, 4=bbox, 10=landmarks) and sort by row count descending (80x80 -> 40x40 -> 20x20)
        score_map: dict[int, np.ndarray] = {}
        bbox_map: dict[int, np.ndarray] = {}
        kps_map: dict[int, np.ndarray] = {}

        for arr in raw_outs.values():
            flat = arr.reshape(-1, arr.shape[-1])
            n_rows, last_dim = flat.shape
            if last_dim == 1:
                score_map[n_rows] = flat[:, 0]
            elif last_dim == 4:
                bbox_map[n_rows] = flat
            elif last_dim == 10:
                kps_map[n_rows] = flat

        pre_thresh = min(self.primary_thresh, self.secondary_thresh) * 0.85
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []

        for stride in self.FEAT_STRIDES:
            fh = s // stride
            fw = s // stride
            n_anchors = fh * fw * self.NUM_ANCHORS
            if n_anchors not in score_map or n_anchors not in bbox_map:
                continue

            scores = score_map[n_anchors]
            # Handle models where raw logits might not have sigmoid applied
            if scores.min() < 0.0 or scores.max() > 1.001:
                scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))

            keep_mask = scores >= pre_thresh
            if not np.any(keep_mask):
                continue

            centers = self._get_anchor_centers(fh, fw, stride)[keep_mask]
            sel_scores = scores[keep_mask]
            sel_dist = bbox_map[n_anchors][keep_mask] * stride

            x1 = (centers[:, 0] - sel_dist[:, 0]) / det_scale
            y1 = (centers[:, 1] - sel_dist[:, 1]) / det_scale
            x2 = (centers[:, 0] + sel_dist[:, 2]) / det_scale
            y2 = (centers[:, 1] + sel_dist[:, 3]) / det_scale
            boxes = np.stack(
                [
                    np.clip(x1, 0.0, img_w),
                    np.clip(y1, 0.0, img_h),
                    np.clip(x2, 0.0, img_w),
                    np.clip(y2, 0.0, img_h),
                ],
                axis=-1,
            )

            if n_anchors in kps_map:
                sel_kps_raw = kps_map[n_anchors][keep_mask] * stride
                kps = np.zeros((len(sel_scores), 5, 2), dtype=np.float32)
                for k in range(5):
                    kps[:, k, 0] = np.clip((centers[:, 0] + sel_kps_raw[:, 2 * k]) / det_scale, 0.0, img_w)
                    kps[:, k, 1] = np.clip((centers[:, 1] + sel_kps_raw[:, 2 * k + 1]) / det_scale, 0.0, img_h)
            else:
                kps = np.zeros((len(sel_scores), 5, 2), dtype=np.float32)

            all_boxes.append(boxes)
            all_scores.append(sel_scores)
            all_kps.append(kps)

        if not all_boxes:
            return FaceDetectionSignal(
                model_id=self.model_id,
                image_width=img_w,
                image_height=img_h,
                candidates=[],
            )

        cat_boxes = np.concatenate(all_boxes, axis=0)
        cat_scores = np.concatenate(all_scores, axis=0)
        cat_kps = np.concatenate(all_kps, axis=0)

        keep_idx = _nms_xyxy(cat_boxes, cat_scores, self.nms_thresh)
        has_strong_primary = any(float(cat_scores[idx]) >= self.primary_thresh for idx in keep_idx)
        min_req_score = self.secondary_thresh if has_strong_primary else self.primary_thresh

        img_area = float(max(1, img_w * img_h))
        candidates: list[FaceCandidate] = []
        for idx in keep_idx:
            box = cat_boxes[idx]
            sc = float(cat_scores[idx])
            kp = cat_kps[idx]
            bw = max(0.0, float(box[2] - box[0]))
            bh = max(0.0, float(box[3] - box[1]))
            area_ratio = (bw * bh) / img_area
            short_px = min(bw, bh)

            passed, reason = self._evaluate_gate1(
                bbox=box,
                score=sc,
                kps=kp,
                img_w=img_w,
                img_h=img_h,
                min_req_score=min_req_score,
                gate1_cfg=gate1_cfg,
            )
            candidates.append(
                FaceCandidate(
                    bbox_xyxy=[round(float(v), 2) for v in box],
                    norm_bbox_xyxy=[
                        round(float(box[0]) / img_w, 5),
                        round(float(box[1]) / img_h, 5),
                        round(float(box[2]) / img_w, 5),
                        round(float(box[3]) / img_h, 5),
                    ],
                    score=round(sc, 4),
                    landmarks_5=[[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in kp],
                    area_ratio=round(area_ratio, 6),
                    short_edge_px=round(short_px, 2),
                    passed_gate1=passed,
                    gate1_reason=reason,
                )
            )

        # Sort by face area descending so primary foreground person comes first
        candidates.sort(key=lambda c: c.area_ratio, reverse=True)
        return FaceDetectionSignal(
            model_id=self.model_id,
            image_width=img_w,
            image_height=img_h,
            candidates=candidates,
        )

    @property
    def backend(self) -> str:
        return self._session.backend if self._session else "unloaded"

    def unload(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
