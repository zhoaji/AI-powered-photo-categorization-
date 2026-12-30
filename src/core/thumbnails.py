"""Hardware-accelerated (Jetson 2x NVJPG + VIC) & multi-core SIMD multi-format (JPEG/PNG/WebP/HEIC/RAW) decoder."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageOps

from src.core.hw_accel import (
    atomic_write_webp_array,
    get_native_accel,
    get_shared_governor_and_writer,
)

pillow_heif.register_heif_opener()

RAW_EXTENSIONS = {".dng", ".cr2", ".cr3", ".nef", ".arw"}

# Map libraw raw.sizes.flip values (0, 3, 5, 6) to standard EXIF orientation codes (1, 3, 8, 6)
_RAWPY_FLIP_TO_EXIF = {0: 1, 3: 3, 5: 8, 6: 6}


def _atomic_save_webp(img: Image.Image | np.ndarray, dest: Path, quality: int) -> None:
    if isinstance(img, np.ndarray):
        atomic_write_webp_array(img, dest, quality=quality)
        return
    rgb = np.asarray(img.convert("RGB") if img.mode != "RGB" else img, dtype=np.uint8)
    atomic_write_webp_array(rgb, dest, quality=quality)


@dataclass
class PreparedImages:
    orig_width: int
    orig_height: int
    mime_type: str
    is_long_image: bool
    work_img_path: str
    upper_img_path: str | None
    mid_img_path: str | None
    thumb_path: str
    work_rgb: np.ndarray | None = None
    upper_crop_xyxy: tuple[int, int, int, int] | None = None
    mid_crop_xyxy: tuple[int, int, int, int] | None = None
    hw_accelerated: bool = False


def compute_work_and_thumb_dims(
    orig_w: int,
    orig_h: int,
    *,
    work_max_edge: int = 1280,
    long_image_ratio_thresh: float = 2.2,
    long_image_min_short_edge: int = 720,
    thumb_max_edge: int = 384,
) -> tuple[bool, tuple[int, int], tuple[int, int]]:
    """Compute aspect-safe working dimensions (+ long-screenshot width protection) and thumbnail dimensions."""
    short_side = min(orig_w, orig_h)
    long_side = max(orig_w, orig_h)
    aspect = long_side / max(1, short_side)
    is_long = aspect > long_image_ratio_thresh

    if is_long:
        target_short = min(short_side, long_image_min_short_edge)
        scale = target_short / max(1, short_side)
        if long_side * scale > 4096:
            scale = 4096 / max(1, long_side)
        if scale < 1.0:
            work_w = max(1, int(round(orig_w * scale)))
            work_h = max(1, int(round(orig_h * scale)))
        else:
            work_w, work_h = orig_w, orig_h
    else:
        if long_side > work_max_edge:
            scale = work_max_edge / max(1, long_side)
            work_w = max(1, int(round(orig_w * scale)))
            work_h = max(1, int(round(orig_h * scale)))
        else:
            work_w, work_h = orig_w, orig_h

    work_long = max(work_w, work_h)
    if work_long > thumb_max_edge:
        t_scale = thumb_max_edge / max(1, work_long)
        thumb_w = max(1, int(round(work_w * t_scale)))
        thumb_h = max(1, int(round(work_h * t_scale)))
    else:
        thumb_w, thumb_h = work_w, work_h

    return is_long, (work_w, work_h), (thumb_w, thumb_h)


def compute_long_slice_boxes(work_w: int, work_h: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return (upper_crop_xyxy, mid_crop_xyxy) inside working image for extreme long screenshots/documents."""
    if work_h >= work_w:
        win = min(work_h, int(round(work_w * 1.25)))
        top_box = (0, 0, work_w, win)
        mid_y = max(0, (work_h - win) // 2)
        mid_box = (0, mid_y, work_w, min(work_h, mid_y + win))
    else:
        win = min(work_w, int(round(work_h * 1.25)))
        top_box = (0, 0, win, work_h)
        mid_x = max(0, (work_w - win) // 2)
        mid_box = (mid_x, 0, min(work_w, mid_x + win), work_h)
    return top_box, mid_box


def _peek_jpeg_exif_orientation(jpg_bytes: bytes, default_ori: int = 1) -> int:
    try:
        with Image.open(io.BytesIO(jpg_bytes)) as im:
            ori = int(im.getexif().get(0x0112, 0) or 0)
            if 1 <= ori <= 8:
                return ori
    except Exception:
        pass
    return default_ori if 1 <= default_ori <= 8 else 1


def _resize_rgb_simd(rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Fast GIL-releasing OpenCV SIMD area/bilinear resize (4-6x faster than single-core Pillow LANCZOS)."""
    h, w = rgb.shape[:2]
    if w == target_w and h == target_h:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    interp = cv2.INTER_AREA if (target_w < w or target_h < h) else cv2.INTER_LINEAR
    return cv2.resize(rgb, (target_w, target_h), interpolation=interp)


def _decode_cpu_rgb_array(
    file_path: Path,
    *,
    raw_bytes: bytes | None = None,
    target_max_edge: int | None = None,
) -> tuple[np.ndarray, int, int, str]:
    """
    Optimized GIL-releasing CPU fallback decoder (for Progressive JPEG, HEIC, PNG, WebP, or pure Bayer DNG).
    Returns (decoded_rgb_hwc, orig_w, orig_h, mime_type).
    """
    ext = file_path.suffix.lower()

    if ext in RAW_EXTENSIONS:
        import rawpy

        src_obj: Any = io.BytesIO(raw_bytes) if raw_bytes else str(file_path)
        mime_type = f"image/x-raw-{ext.lstrip('.')}"
        try:
            raw_ctx = rawpy.imread(src_obj)
        except Exception:
            raw_ctx = rawpy.imread(str(file_path))
        with raw_ctx as raw:
            raw_flip_ori = _RAWPY_FLIP_TO_EXIF.get(int(getattr(raw.sizes, "flip", 0)), 1)
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    with Image.open(io.BytesIO(thumb.data)) as tim:
                        raw_w, raw_h = tim.size
                        emb_ori = int(tim.getexif().get(0x0112, 0) or 0)
                        eff_ori = emb_ori if 1 <= emb_ori <= 8 else raw_flip_ori
                        orig_w, orig_h = (raw_h, raw_w) if eff_ori in (5, 6, 7, 8) else (raw_w, raw_h)
                        if target_max_edge and max(orig_w, orig_h) > target_max_edge * 2:
                            try:
                                tim.draft("RGB", (target_max_edge * 2, target_max_edge * 2))
                            except Exception:
                                pass
                        if emb_ori in (2, 3, 4, 5, 6, 7, 8):
                            upright = ImageOps.exif_transpose(tim).convert("RGB")
                        elif eff_ori != 1:
                            # Apply raw.sizes.flip when embedded JPEG lacked its own EXIF tag
                            exif = tim.getexif()
                            exif[0x0112] = eff_ori
                            tim.info["exif"] = exif.tobytes()
                            upright = ImageOps.exif_transpose(tim).convert("RGB")
                        else:
                            upright = tim.convert("RGB")
                        return np.asarray(upright, dtype=np.uint8), orig_w, orig_h, mime_type
                if thumb.format == rawpy.ThumbFormat.BITMAP:
                    arr = np.asarray(thumb.data, dtype=np.uint8)
                    return arr, int(arr.shape[1]), int(arr.shape[0]), mime_type
            except Exception:
                pass
            rgb = raw.postprocess(half_size=True, use_camera_wb=True)
            return np.asarray(rgb, dtype=np.uint8), int(rgb.shape[1]), int(rgb.shape[0]), mime_type

    src_stream: Any = io.BytesIO(raw_bytes) if raw_bytes else file_path
    with Image.open(src_stream) as src:
        fmt = (src.format or ext.lstrip(".")).lower()
        mime_type = f"image/{fmt}"
        raw_w, raw_h = src.size
        exif_ori = 1
        try:
            exif_ori = int(src.getexif().get(0x0112, 1) or 1)
        except Exception:
            exif_ori = 1
        orig_w, orig_h = (raw_h, raw_w) if exif_ori in (5, 6, 7, 8) else (raw_w, raw_h)

        # Use libjpeg-turbo in-decoder DCT block scaling (1/2, 1/4, 1/8) for Progressive/fallback JPEGs!
        if fmt in ("jpeg", "jpg") and target_max_edge and max(orig_w, orig_h) > target_max_edge * 2:
            try:
                src.draft("RGB", (target_max_edge * 2, target_max_edge * 2))
            except Exception:
                pass

        transposed = ImageOps.exif_transpose(src)
        if transposed.mode in ("RGBA", "LA") or (
            transposed.mode == "P" and "transparency" in transposed.info
        ):
            rgba = transposed.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(bg, rgba).convert("RGB")
            return np.asarray(composited, dtype=np.uint8), orig_w, orig_h, mime_type
        return np.asarray(transposed.convert("RGB"), dtype=np.uint8), orig_w, orig_h, mime_type


def load_rgb_image(file_path: str | Path) -> tuple[Image.Image, str]:
    """Decode any NAS image (including iPhone HEIC and camera RAW embedded preview) into upright sRGB."""
    path = Path(file_path)
    rgb_arr, _, _, mime_type = _decode_cpu_rgb_array(path)
    return Image.fromarray(rgb_arr), mime_type


def _try_hw_nvjpg_vic_decode(
    *,
    ext: str,
    file_path: Path,
    raw_bytes: bytes | None,
    exif_orientation: int | None,
    work_max_edge: int,
    long_image_ratio_thresh: float,
    long_image_min_short_edge: int,
    thumb_max_edge: int,
    need_work: bool,
    need_thumb: bool,
) -> tuple[int, int, str, bool, np.ndarray | None, np.ndarray | None] | None:
    """
    Attempt zero-CPU Jetson 2x NVJPG + VIC hardware decode, EXIF rotation & downscaling
    for both large .JPG/.JPEG files and embedded JPEG previews inside camera RAW (.ARW/.CR2/.CR3/.NEF/.DNG).
    """
    native = get_native_accel()
    if not native.nvjpg_vic_available():
        return None

    jpg_payload: bytes | None = None
    eff_ori = exif_orientation if (exif_orientation and 1 <= exif_orientation <= 8) else 1
    mime_type = "image/jpeg"

    if ext in (".jpg", ".jpeg"):
        jpg_payload = raw_bytes if raw_bytes is not None else file_path.read_bytes()
        if exif_orientation is None:
            eff_ori = _peek_jpeg_exif_orientation(jpg_payload, 1)
    elif ext in RAW_EXTENSIONS:
        import rawpy

        mime_type = f"image/x-raw-{ext.lstrip('.')}"
        src_obj: Any = io.BytesIO(raw_bytes) if raw_bytes else str(file_path)
        try:
            try:
                raw_ctx = rawpy.imread(src_obj)
            except Exception:
                raw_ctx = rawpy.imread(str(file_path))
            with raw_ctx as raw:
                raw_flip_ori = _RAWPY_FLIP_TO_EXIF.get(int(getattr(raw.sizes, "flip", 0)), 1)
                thumb = raw.extract_thumb()
                if thumb.format != rawpy.ThumbFormat.JPEG or not thumb.data:
                    return None
                jpg_payload = thumb.data
                emb_ori = _peek_jpeg_exif_orientation(jpg_payload, 0)
                eff_ori = emb_ori if (1 <= emb_ori <= 8) else (exif_orientation or raw_flip_ori)
        except Exception:
            return None
    else:
        return None

    if not jpg_payload:
        return None

    rc, raw_w, raw_h = native.parse_jpeg_header(jpg_payload)
    if rc != 0 or raw_w <= 0 or raw_h <= 0:
        return None

    orig_w, orig_h = (raw_h, raw_w) if eff_ori in (5, 6, 7, 8) else (raw_w, raw_h)
    is_long, work_wh, thumb_wh = compute_work_and_thumb_dims(
        orig_w,
        orig_h,
        work_max_edge=work_max_edge,
        long_image_ratio_thresh=long_image_ratio_thresh,
        long_image_min_short_edge=long_image_min_short_edge,
        thumb_max_edge=thumb_max_edge,
    )

    hw_out = native.decode_and_scale_jpeg(
        jpg_payload,
        exif_orientation=eff_ori,
        work_wh=work_wh if need_work else None,
        thumb_wh=thumb_wh if need_thumb else None,
    )
    if hw_out is None:
        return None
    work_rgb, thumb_rgb = hw_out
    return orig_w, orig_h, mime_type, is_long, work_rgb, thumb_rgb


def prepare_cached_images(
    *,
    photo_id: str,
    file_path: str | Path,
    work_cache_dir: Path,
    thumbs_dir: Path,
    work_max_edge: int = 1280,
    long_image_ratio_thresh: float = 2.2,
    long_image_min_short_edge: int = 720,
    thumb_max_edge: int = 384,
    webp_quality: int = 82,
    raw_bytes: bytes | None = None,
    exif_orientation: int | None = None,
    async_cache_write: bool = False,
    retain_work_rgb: bool = False,
    runtime_cfg: dict[str, Any] | None = None,
) -> PreparedImages:
    """
    Create 1280px fidelity working image (+ top/mid slices for extreme long screenshots) & 384px gallery thumb.
    Uses Jetson 2x NVJPG + VIC hardware acceleration when available, with multi-core GIL-releasing SIMD fallback.
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    sub = photo_id[:2]
    work_sub = work_cache_dir / sub
    thumb_sub = thumbs_dir / sub
    work_sub.mkdir(parents=True, exist_ok=True)
    thumb_sub.mkdir(parents=True, exist_ok=True)

    work_file = work_sub / f"{photo_id}_work.webp"
    upper_file = work_sub / f"{photo_id}_upper.webp"
    mid_file = work_sub / f"{photo_id}_mid.webp"
    thumb_file = thumb_sub / f"{photo_id}_thumb.webp"

    governor, cache_writer = get_shared_governor_and_writer(runtime_cfg)
    hw_used = False
    work_rgb: np.ndarray | None = None
    thumb_rgb: np.ndarray | None = None

    if governor.plan.nvjpg_vic_enabled:
        hw_res = _try_hw_nvjpg_vic_decode(
            ext=ext,
            file_path=path,
            raw_bytes=raw_bytes,
            exif_orientation=exif_orientation,
            work_max_edge=work_max_edge,
            long_image_ratio_thresh=long_image_ratio_thresh,
            long_image_min_short_edge=long_image_min_short_edge,
            thumb_max_edge=thumb_max_edge,
            need_work=True,
            need_thumb=True,
        )
        if hw_res is not None:
            orig_w, orig_h, mime_type, is_long, work_rgb, thumb_rgb = hw_res
            hw_used = True

    if work_rgb is None or thumb_rgb is None:
        get_native_accel().record_cpu_decode()
        with governor.cpu_compute_slot():
            decoded_rgb, orig_w, orig_h, mime_type = _decode_cpu_rgb_array(
                path,
                raw_bytes=raw_bytes,
                target_max_edge=work_max_edge,
            )
            is_long, (work_w, work_h), (thumb_w, thumb_h) = compute_work_and_thumb_dims(
                orig_w,
                orig_h,
                work_max_edge=work_max_edge,
                long_image_ratio_thresh=long_image_ratio_thresh,
                long_image_min_short_edge=long_image_min_short_edge,
                thumb_max_edge=thumb_max_edge,
            )
            # Re-decode full resolution if DCT draft ran on an unexpected extreme long image needing > work_max_edge*2
            if is_long and max(decoded_rgb.shape[1], decoded_rgb.shape[0]) < max(work_w, work_h):
                decoded_rgb, orig_w, orig_h, mime_type = _decode_cpu_rgb_array(
                    path,
                    raw_bytes=raw_bytes,
                    target_max_edge=None,
                )
            work_rgb = _resize_rgb_simd(decoded_rgb, work_w, work_h)
            thumb_rgb = _resize_rgb_simd(work_rgb, thumb_w, thumb_h)

    assert work_rgb is not None and thumb_rgb is not None

    upper_path_str: str | None = None
    mid_path_str: str | None = None
    upper_box: tuple[int, int, int, int] | None = None
    mid_box: tuple[int, int, int, int] | None = None
    top_crop_arr: np.ndarray | None = None
    mid_crop_arr: np.ndarray | None = None

    if is_long:
        wh, ww = work_rgb.shape[:2]
        upper_box, mid_box = compute_long_slice_boxes(ww, wh)
        ux1, uy1, ux2, uy2 = upper_box
        mx1, my1, mx2, my2 = mid_box
        top_crop_arr = np.ascontiguousarray(work_rgb[uy1:uy2, ux1:ux2])
        mid_crop_arr = np.ascontiguousarray(work_rgb[my1:my2, mx1:mx2])
        upper_path_str = str(upper_file)
        mid_path_str = str(mid_file)

    if async_cache_write:
        cache_writer.submit_webp(work_rgb, work_file, quality=webp_quality)
        cache_writer.submit_webp(thumb_rgb, thumb_file, quality=78)
        if top_crop_arr is not None and mid_crop_arr is not None:
            cache_writer.submit_webp(top_crop_arr, upper_file, quality=webp_quality)
            cache_writer.submit_webp(mid_crop_arr, mid_file, quality=webp_quality)
    else:
        with governor.cpu_compute_slot():
            atomic_write_webp_array(work_rgb, work_file, quality=webp_quality)
            atomic_write_webp_array(thumb_rgb, thumb_file, quality=78)
            if top_crop_arr is not None and mid_crop_arr is not None:
                atomic_write_webp_array(top_crop_arr, upper_file, quality=webp_quality)
                atomic_write_webp_array(mid_crop_arr, mid_file, quality=webp_quality)

    return PreparedImages(
        orig_width=orig_w,
        orig_height=orig_h,
        mime_type=mime_type,
        is_long_image=is_long,
        work_img_path=str(work_file),
        upper_img_path=upper_path_str,
        mid_img_path=mid_path_str,
        thumb_path=str(thumb_file),
        work_rgb=work_rgb if retain_work_rgb else None,
        upper_crop_xyxy=upper_box if retain_work_rgb else None,
        mid_crop_xyxy=mid_box if retain_work_rgb else None,
        hw_accelerated=hw_used,
    )


def ensure_quick_thumbnail(
    file_path: str | Path,
    thumb_file: Path,
    thumb_max_edge: int = 384,
) -> tuple[int, int, str]:
    """
    On-demand ultra-fast 384px WebP thumbnail generator for unscanned photos (accelerated by 2x NVJPG + VIC
    for both large JPEGs and camera RAW embedded previews!).
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    governor, _ = get_shared_governor_and_writer()

    if governor.plan.nvjpg_vic_enabled and ext in (".jpg", ".jpeg", *RAW_EXTENSIONS):
        hw_res = _try_hw_nvjpg_vic_decode(
            ext=ext,
            file_path=path,
            raw_bytes=None,
            exif_orientation=None,
            work_max_edge=1280,
            long_image_ratio_thresh=2.2,
            long_image_min_short_edge=720,
            thumb_max_edge=thumb_max_edge,
            need_work=False,
            need_thumb=True,
        )
        if hw_res is not None and hw_res[5] is not None:
            orig_w, orig_h, mime_type, _, _, thumb_rgb = hw_res
            with governor.cpu_compute_slot():
                atomic_write_webp_array(thumb_rgb, thumb_file, quality=78)
            return orig_w, orig_h, mime_type

    with governor.cpu_compute_slot():
        decoded_rgb, orig_w, orig_h, mime_type = _decode_cpu_rgb_array(
            path,
            target_max_edge=thumb_max_edge,
        )
        _, _, (tw, th) = compute_work_and_thumb_dims(
            orig_w,
            orig_h,
            work_max_edge=max(orig_w, orig_h, 1),
            thumb_max_edge=thumb_max_edge,
        )
        thumb_rgb = _resize_rgb_simd(decoded_rgb, tw, th)
        atomic_write_webp_array(thumb_rgb, thumb_file, quality=78)
        return orig_w, orig_h, mime_type


def ensure_quick_preview(
    file_path: str | Path,
    work_file: Path,
    work_max_edge: int = 1280,
    long_image_ratio_thresh: float = 2.2,
    long_image_min_short_edge: int = 720,
    webp_quality: int = 82,
) -> tuple[int, int, str]:
    """On-demand 1280px WebP preview generator for Lightbox viewing of unscanned photos (NVJPG+VIC accelerated)."""
    path = Path(file_path)
    ext = path.suffix.lower()
    governor, _ = get_shared_governor_and_writer()

    if governor.plan.nvjpg_vic_enabled and ext in (".jpg", ".jpeg", *RAW_EXTENSIONS):
        hw_res = _try_hw_nvjpg_vic_decode(
            ext=ext,
            file_path=path,
            raw_bytes=None,
            exif_orientation=None,
            work_max_edge=work_max_edge,
            long_image_ratio_thresh=long_image_ratio_thresh,
            long_image_min_short_edge=long_image_min_short_edge,
            thumb_max_edge=384,
            need_work=True,
            need_thumb=False,
        )
        if hw_res is not None and hw_res[4] is not None:
            orig_w, orig_h, mime_type, _, work_rgb, _ = hw_res
            with governor.cpu_compute_slot():
                atomic_write_webp_array(work_rgb, work_file, quality=webp_quality)
            return orig_w, orig_h, mime_type

    with governor.cpu_compute_slot():
        decoded_rgb, orig_w, orig_h, mime_type = _decode_cpu_rgb_array(
            path,
            target_max_edge=work_max_edge,
        )
        is_long, (ww, wh), _ = compute_work_and_thumb_dims(
            orig_w,
            orig_h,
            work_max_edge=work_max_edge,
            long_image_ratio_thresh=long_image_ratio_thresh,
            long_image_min_short_edge=long_image_min_short_edge,
        )
        if is_long and max(decoded_rgb.shape[1], decoded_rgb.shape[0]) < max(ww, wh):
            decoded_rgb, orig_w, orig_h, mime_type = _decode_cpu_rgb_array(path, target_max_edge=None)
        work_rgb = _resize_rgb_simd(decoded_rgb, ww, wh)
        atomic_write_webp_array(work_rgb, work_file, quality=webp_quality)
        return orig_w, orig_h, mime_type


def expand_face_bbox_xyxy(
    img_w: int,
    img_h: int,
    bbox_xyxy: list[float],
    expand_ratio: float = 1.85,
) -> tuple[int, int, int, int]:
    """Compute expanded integer face context box (nx1, ny1, nx2, ny2) inside (img_w, img_h)."""
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    side = max(bw, bh) * expand_ratio

    nx1 = max(0, int(round(cx - side * 0.5)))
    ny1 = max(0, int(round(cy - side * 0.5)))
    nx2 = min(img_w, int(round(cx + side * 0.5)))
    ny2 = min(img_h, int(round(cy + side * 0.5)))
    if nx2 <= nx1 or ny2 <= ny1:
        return (0, 0, img_w, img_h)
    return (nx1, ny1, nx2, ny2)


def upper_sky_bbox_xyxy(img_w: int, img_h: int, ratio: float = 0.65) -> tuple[int, int, int, int]:
    """Compute upper 2/3 sky verification box (0, 0, img_w, uh)."""
    uh = max(16, int(round(img_h * ratio)))
    return (0, 0, img_w, min(img_h, uh))


def expand_and_crop_face(
    image: Image.Image, bbox_xyxy: list[float], expand_ratio: float = 1.85
) -> Image.Image:
    """Expand candidate face bbox by 1.85x to include ears/hair/shoulders/petals/frame context for Gate 2."""
    img_w, img_h = image.size
    nx1, ny1, nx2, ny2 = expand_face_bbox_xyxy(img_w, img_h, bbox_xyxy, expand_ratio=expand_ratio)
    if (nx1, ny1, nx2, ny2) == (0, 0, img_w, img_h):
        return image.copy()
    return image.crop((nx1, ny1, nx2, ny2))


def crop_upper_sky_region(image: Image.Image, ratio: float = 0.65) -> Image.Image:
    """Extract upper 2/3 region for verifying whether sky is genuinely prominent."""
    w, h = image.size
    x1, y1, x2, y2 = upper_sky_bbox_xyxy(w, h, ratio=ratio)
    return image.crop((x1, y1, x2, y2))
