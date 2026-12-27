"""Multi-format (JPEG/PNG/WebP/HEIC/RAW) decoder and aspect-safe 1280px working image generator."""

from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

RAW_EXTENSIONS = {".dng", ".cr2", ".cr3", ".nef", ".arw"}


def _atomic_save_webp(img: Image.Image, dest: Path, quality: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        img.save(tmp, format="WEBP", quality=quality)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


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


def load_rgb_image(file_path: str | Path) -> tuple[Image.Image, str]:
    """Decode any NAS image (including iPhone HEIC and camera RAW embedded preview) into upright sRGB."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in RAW_EXTENSIONS:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    img = Image.open(io.BytesIO(thumb.data))
                    img = ImageOps.exif_transpose(img)
                    return img.convert("RGB"), f"image/x-raw-{ext.lstrip('.')}"
                if thumb.format == rawpy.ThumbFormat.BITMAP:
                    return Image.fromarray(thumb.data).convert("RGB"), f"image/x-raw-{ext.lstrip('.')}"
            except Exception:
                pass
            rgb = raw.postprocess(half_size=True, use_camera_wb=True)
            return Image.fromarray(rgb).convert("RGB"), f"image/x-raw-{ext.lstrip('.')}"

    with Image.open(path) as src:
        fmt = (src.format or ext.lstrip(".")).lower()
        mime_type = f"image/{fmt}"
        transposed = ImageOps.exif_transpose(src)
        # Composite transparent PNGs onto white background so UI screenshots don't turn black
        if transposed.mode in ("RGBA", "LA") or (
            transposed.mode == "P" and "transparency" in transposed.info
        ):
            rgba = transposed.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(bg, rgba).convert("RGB")
            return composited, mime_type
        return transposed.convert("RGB"), mime_type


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
) -> PreparedImages:
    """Create 1280px fidelity working image (+ top/mid slices for extreme long screenshots) & 384px gallery thumb."""
    sub = photo_id[:2]
    work_sub = work_cache_dir / sub
    thumb_sub = thumbs_dir / sub
    work_sub.mkdir(parents=True, exist_ok=True)
    thumb_sub.mkdir(parents=True, exist_ok=True)

    work_file = work_sub / f"{photo_id}_work.webp"
    upper_file = work_sub / f"{photo_id}_upper.webp"
    mid_file = work_sub / f"{photo_id}_mid.webp"
    thumb_file = thumb_sub / f"{photo_id}_thumb.webp"

    img, mime_type = load_rgb_image(file_path)
    orig_w, orig_h = img.size
    short_side = min(orig_w, orig_h)
    long_side = max(orig_w, orig_h)
    aspect = long_side / max(1, short_side)
    is_long = aspect > long_image_ratio_thresh

    # 1. Build fidelity working image
    if is_long:
        # Preserve readable text/status-bar width on extreme vertical screenshots!
        target_short = min(short_side, long_image_min_short_edge)
        scale = target_short / max(1, short_side)
        # Cap total long edge at 4096 to keep memory bounded
        if long_side * scale > 4096:
            scale = 4096 / long_side
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        work_img = img.resize((new_w, new_h), Image.Resampling.LANCZOS) if scale < 1.0 else img
    else:
        if long_side > work_max_edge:
            scale = work_max_edge / long_side
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            work_img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        else:
            work_img = img

    _atomic_save_webp(work_img, work_file, quality=webp_quality)

    # 2. For extreme long images, slice top window (captures phone status bar / header) + center window
    upper_path_str: str | None = None
    mid_path_str: str | None = None
    if is_long:
        ww, wh = work_img.size
        if wh >= ww:
            win = min(wh, int(round(ww * 1.25)))
            top_crop = work_img.crop((0, 0, ww, win))
            mid_y = max(0, (wh - win) // 2)
            mid_crop = work_img.crop((0, mid_y, ww, min(wh, mid_y + win)))
        else:
            win = min(ww, int(round(wh * 1.25)))
            top_crop = work_img.crop((0, 0, win, wh))
            mid_x = max(0, (ww - win) // 2)
            mid_crop = work_img.crop((mid_x, 0, min(ww, mid_x + win), wh))
        _atomic_save_webp(top_crop, upper_file, quality=webp_quality)
        _atomic_save_webp(mid_crop, mid_file, quality=webp_quality)
        upper_path_str = str(upper_file)
        mid_path_str = str(mid_file)

    # 3. Build 384px lightweight frontend display thumbnail
    thumb_img = work_img.copy()
    thumb_img.thumbnail((thumb_max_edge, thumb_max_edge), Image.Resampling.LANCZOS)
    _atomic_save_webp(thumb_img, thumb_file, quality=78)

    return PreparedImages(
        orig_width=orig_w,
        orig_height=orig_h,
        mime_type=mime_type,
        is_long_image=is_long,
        work_img_path=str(work_file),
        upper_img_path=upper_path_str,
        mid_img_path=mid_path_str,
        thumb_path=str(thumb_file),
    )


def ensure_quick_thumbnail(
    file_path: str | Path,
    thumb_file: Path,
    thumb_max_edge: int = 384,
) -> tuple[int, int, str]:
    """
    On-demand ultra-fast 384px WebP thumbnail generator for unscanned photos so users can
    browse newly mounted folders immediately without waiting for Pass-1/Pass-2 scanning.
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        with Image.open(path) as src:
            raw_w, raw_h = src.size
            exif_ori = 1
            try:
                exif_ori = int(src.getexif().get(0x0112, 1) or 1)
            except Exception:
                exif_ori = 1
            orig_w, orig_h = (raw_h, raw_w) if exif_ori in (5, 6, 7, 8) else (raw_w, raw_h)
            try:
                src.draft("RGB", (thumb_max_edge * 2, thumb_max_edge * 2))
            except Exception:
                pass
            transposed = ImageOps.exif_transpose(src).convert("RGB")
            transposed.thumbnail((thumb_max_edge, thumb_max_edge), Image.Resampling.BILINEAR)
            _atomic_save_webp(transposed, thumb_file, quality=78)
            return orig_w, orig_h, "image/jpeg"

    img, mime_type = load_rgb_image(path)
    orig_w, orig_h = img.size
    img.thumbnail((thumb_max_edge, thumb_max_edge), Image.Resampling.BILINEAR)
    _atomic_save_webp(img, thumb_file, quality=78)
    return orig_w, orig_h, mime_type


def ensure_quick_preview(
    file_path: str | Path,
    work_file: Path,
    work_max_edge: int = 1280,
    long_image_ratio_thresh: float = 2.2,
    long_image_min_short_edge: int = 720,
    webp_quality: int = 82,
) -> tuple[int, int, str]:
    """On-demand 1280px WebP preview generator for Lightbox viewing of unscanned photos (including HEIC & RAW)."""
    img, mime_type = load_rgb_image(file_path)
    orig_w, orig_h = img.size
    short_side = min(orig_w, orig_h)
    long_side = max(orig_w, orig_h)
    is_long = (long_side / max(1, short_side)) > long_image_ratio_thresh

    if is_long:
        target_short = min(short_side, long_image_min_short_edge)
        scale = target_short / max(1, short_side)
        if long_side * scale > 4096:
            scale = 4096 / long_side
        work_img = (
            img.resize((max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))), Image.Resampling.LANCZOS)
            if scale < 1.0
            else img
        )
    elif long_side > work_max_edge:
        scale = work_max_edge / long_side
        work_img = img.resize(
            (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
            Image.Resampling.LANCZOS,
        )
    else:
        work_img = img

    _atomic_save_webp(work_img, work_file, quality=webp_quality)
    return orig_w, orig_h, mime_type


def expand_and_crop_face(
    image: Image.Image, bbox_xyxy: list[float], expand_ratio: float = 1.85
) -> Image.Image:
    """Expand candidate face bbox by 1.85x to include ears/hair/shoulders/petals/frame context for Gate 2."""
    img_w, img_h = image.size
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
        return image.copy()
    return image.crop((nx1, ny1, nx2, ny2))


def crop_upper_sky_region(image: Image.Image, ratio: float = 0.65) -> Image.Image:
    """Extract upper 2/3 region for verifying whether sky is genuinely prominent."""
    w, h = image.size
    uh = max(16, int(round(h * ratio)))
    return image.crop((0, 0, w, uh))
