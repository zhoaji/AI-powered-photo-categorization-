"""PP-OCRv4 Lightweight Text Detection Provider (Layout & Density Signal without heavy OCR Rec)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.providers.base import TextBoxItem, TextDetProvider, TextLayoutSignal
from src.providers.trt_runner import UnifiedModelSession


class PPOCRDetProvider(TextDetProvider):
    """Runs DBNet text region detection on shared Orin TensorRT 10.3 FP16 context."""

    def __init__(self, model_id: str, pcfg: dict[str, Any], models_dir: Path) -> None:
        self.model_id = model_id
        self.pcfg = pcfg
        self.onnx_path = models_dir / pcfg["local_subdir"] / pcfg["onnx_filename"]
        self.input_size = int(pcfg.get("input_size", 640))
        self.prefer_tensorrt = bool(pcfg.get("prefer_tensorrt", True))
        self.fp16 = bool(pcfg.get("fp16", True))
        self.bin_thresh = float(pcfg.get("bin_thresh", 0.30))
        self.box_thresh = float(pcfg.get("box_thresh", 0.55))
        self.min_box_side = int(pcfg.get("min_box_side", 5))

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        self._session: UnifiedModelSession | None = None

    def _get_session(self) -> UnifiedModelSession:
        if self._session is None:
            if not self.onnx_path.exists():
                raise FileNotFoundError(f"PP-OCR det ONNX not found: {self.onnx_path}")
            import onnx

            m = onnx.load(str(self.onnx_path), load_external_data=False)
            inp_name = m.graph.input[0].name
            s = self.input_size
            profiles = {inp_name: ((1, 3, s, s), (1, 3, s, s), (1, 3, s, s))}
            self._session = UnifiedModelSession(
                onnx_path=self.onnx_path,
                prefer_tensorrt=self.prefer_tensorrt,
                fp16=self.fp16,
                input_profiles=profiles,
                engine_tag=f"s{s}",
            )
        return self._session

    def detect_layout(self, image: Image.Image) -> TextLayoutSignal:
        rgb = np.asarray(image.convert("RGB") if image.mode != "RGB" else image, dtype=np.uint8)
        return self.detect_layout_rgb(rgb)

    def detect_layout_rgb(
        self,
        rgb: np.ndarray,
        *,
        crop_xyxy: tuple[int, int, int, int] | None = None,
        use_cuda_preprocess: bool = True,
    ) -> TextLayoutSignal:
        sess = self._get_session()
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        full_h, full_w = rgb.shape[:2]
        if crop_xyxy is not None:
            cx1 = max(0, min(full_w - 1, int(crop_xyxy[0])))
            cy1 = max(0, min(full_h - 1, int(crop_xyxy[1])))
            cx2 = max(cx1 + 1, min(full_w, int(crop_xyxy[2])))
            cy2 = max(cy1 + 1, min(full_h, int(crop_xyxy[3])))
        else:
            cx1, cy1, cx2, cy2 = 0, 0, full_w, full_h

        img_w = cx2 - cx1
        img_h = cy2 - cy1
        s = self.input_size

        # Aspect-preserving letterbox into (s, s) padded with neutral 127 value
        scale = min(float(s) / max(1, img_w), float(s) / max(1, img_h))
        new_w = max(1, int(round(img_w * scale)))
        new_h = max(1, int(round(img_h * scale)))

        inp_name = sess.input_names[0]
        outs: dict[str, np.ndarray] | None = None

        if use_cuda_preprocess and sess.is_tensorrt:
            from src.core.hw_accel import get_native_accel
            from src.providers.trt_runner import get_shared_cuda

            cuda = get_shared_cuda()
            native = get_native_accel()
            if cuda.stage_rgb_for_preprocess(rgb):
                crops = np.array([[float(cx1), float(cy1), float(cx2), float(cy2)]], dtype=np.float32)
                rects = np.array([[0, 0, new_w, new_h]], dtype=np.int32)
                m_tup = (float(self.mean.flat[0]), float(self.mean.flat[1]), float(self.mean.flat[2]))
                inv_s = (
                    1.0 / float(self.std.flat[0]),
                    1.0 / float(self.std.flat[1]),
                    1.0 / float(self.std.flat[2]),
                )
                outs = sess.run_device_populated(
                    inp_name,
                    (1, 3, s, s),
                    lambda d_ptr, is_fp16, stream_h: native.cuda_crop_resize_norm_to_device(
                        crops_xyxy=crops,
                        dst_rects_xywh=rects,
                        dst_w=s,
                        dst_h=s,
                        pad_u8=127,
                        swap_rb=True,
                        inv_scale=1.0 / 255.0,
                        mean=m_tup,
                        inv_std=inv_s,
                        dst_device_ptr=d_ptr,
                        out_is_fp16=is_fp16,
                        stream_handle=stream_h,
                    ),
                )

        if outs is None:
            sub_rgb = rgb[cy1:cy2, cx1:cx2]
            resized = cv2.resize(sub_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((s, s, 3), 127, dtype=np.uint8)
            canvas[:new_h, :new_w, :] = resized
            bgr = canvas[:, :, ::-1].astype(np.float32) / 255.0
            blob = np.transpose(bgr, (2, 0, 1))[None, ...]
            blob = (blob - self.mean) / self.std
            outs = sess.run({inp_name: np.ascontiguousarray(blob, dtype=np.float32)})
        prob_map = next(iter(outs.values()))[0, 0, :new_h, :new_w]

        mask = (prob_map > self.bin_thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        boxes: list[TextBoxItem] = []
        total_box_area = 0.0
        horiz_count = 0
        aspects: list[float] = []
        left_x_norms: list[float] = []

        for cnt in contours[:200]:
            if len(cnt) < 4:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if min(w, h) < self.min_box_side:
                continue

            roi = prob_map[y : y + h, x : x + w]
            cnt_shifted = cnt - np.array([[[x, y]]], dtype=cnt.dtype)
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(roi_mask, [cnt_shifted], 1)
            score = float(cv2.mean(roi, mask=roi_mask)[0])
            if score < self.box_thresh:
                continue

            # Unclip DBNet shrunk text kernel slightly (~1.4x height) and map to working image coords
            pad = 0.25 * min(w, h)
            ox1 = max(0.0, (x - pad) / scale)
            oy1 = max(0.0, (y - pad) / scale)
            ox2 = min(float(img_w), (x + w + pad) / scale)
            oy2 = min(float(img_h), (y + h + pad) / scale)
            ow = max(1.0, ox2 - ox1)
            oh = max(1.0, oy2 - oy1)

            is_horiz = ow >= 1.25 * oh
            if is_horiz:
                horiz_count += 1
            aspects.append(ow / oh)
            left_x_norms.append(ox1 / max(1.0, float(img_w)))
            total_box_area += ow * oh

            boxes.append(
                TextBoxItem(
                    bbox_xyxy=[round(ox1, 1), round(oy1, 1), round(ox2, 1), round(oy2, 1)],
                    score=round(score, 4),
                    width=round(ow, 1),
                    height=round(oh, 1),
                    is_horizontal=is_horiz,
                )
            )

        n = len(boxes)
        img_area = float(max(1, img_w * img_h))
        density = min(1.0, total_box_area / img_area)
        horiz_ratio = (horiz_count / n) if n > 0 else 0.0
        med_aspect = float(np.median(aspects)) if aspects else 0.0

        # Alignment regularity: paragraphs/UI lists share clustered left x-margins
        regularity = 0.0
        if len(left_x_norms) >= 3:
            arr_x = np.array(left_x_norms)
            # Measure fraction of lines within +/- 4% width of the dominant left margin
            best_inliers = max(int(np.sum(np.abs(arr_x - ref) <= 0.045)) for ref in arr_x)
            regularity = best_inliers / len(arr_x)

        return TextLayoutSignal(
            model_id=self.model_id,
            box_count=n,
            area_density=density,
            horizontal_ratio=horiz_ratio,
            median_aspect_ratio=med_aspect,
            alignment_regularity=regularity,
            boxes=boxes,
        )

    @property
    def backend(self) -> str:
        return self._session.backend if self._session else "unloaded"

    def unload(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
