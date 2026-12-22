#!/usr/bin/env python3
"""Prepare a realistic Hard-Case Evaluation Suite covering all 9 categories and anti-false-positive traps."""

from __future__ import annotations

import io
import json
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _float_to_dms_rationals(deg_float: float) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    val = abs(deg_float)
    d = int(val)
    m_float = (val - d) * 60.0
    m = int(m_float)
    s = round((m_float - m) * 60.0, 4)
    frac = Fraction(str(s)).limit_denominator(10000)
    return ((d, 1), (m, 1), (frac.numerator, frac.denominator))


def save_jpeg_with_exif(
    img: Image.Image,
    dest: Path,
    *,
    make: str = "Sony",
    model: str = "ILCE-7M4",
    dt_str: str = "2026:05:02 14:20:00",
    lat: float | None = None,
    lon: float | None = None,
) -> None:
    """Save RGB PIL Image with genuine camera EXIF & optional GPS IFD readable by exifread."""
    from PIL.TiffImagePlugin import IFDRational

    exif = Image.Exif()
    exif[0x010F] = make           # Make
    exif[0x0110] = model          # Model
    exif[0x0132] = dt_str         # DateTime

    exif_ifd = exif.get_ifd(0x8769)
    exif_ifd[0x9003] = dt_str     # DateTimeOriginal
    exif_ifd[0x829A] = IFDRational(1, 250)  # ExposureTime
    exif_ifd[0x829D] = IFDRational(28, 10)  # FNumber f/2.8
    exif_ifd[0x8827] = 100                  # ISO

    if lat is not None and lon is not None:
        gps_ifd = exif.get_ifd(0x8825)
        gps_ifd[1] = "N" if lat >= 0 else "S"
        lat_dms = _float_to_dms_rationals(lat)
        gps_ifd[2] = tuple(IFDRational(n, d) for n, d in lat_dms)
        gps_ifd[3] = "E" if lon >= 0 else "W"
        lon_dms = _float_to_dms_rationals(lon)
        gps_ifd[4] = tuple(IFDRational(n, d) for n, d in lon_dms)

    dest.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(dest, format="JPEG", quality=92, exif=exif.tobytes())


def _fetch_image(urls: list[str]) -> Image.Image:
    headers = {"User-Agent": "Mozilla/5.0 (Linux; aarch64) NASPhotoClassifierEval/1.0"}
    last_err: Exception | None = None
    for u in urls:
        try:
            with httpx.Client(follow_redirects=True, timeout=30.0, headers=headers) as client:
                r = client.get(u)
                r.raise_for_status()
                return Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not fetch sample image from {urls}: {last_err}")


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_hard_cases(out_dir: Path) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Real Flower Close-up (Trap: must be 植物, MUST NOT be 人物/合照!)
    local_flower = Path("/usr/share/backgrounds/Blue_flower_by_Elena_Stravoravdi.jpg")
    flower_img = Image.open(local_flower).convert("RGB")
    save_jpeg_with_exif(
        flower_img,
        out_dir / "01_flower_closeup.jpg",
        dt_str="2026:01:10 10:00:00",
        lat=31.2304,
        lon=121.4737,  # Resident home Shanghai
    )

    # 2. Real Macaque Monkey Portrait & Daisy Flower Close-up (Classic Face-Detector Traps!)
    monkey_img = _fetch_image([
        "https://ghfast.top/https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n02487347_macaque.JPEG",
        "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n02487347_macaque.JPEG",
    ])
    save_jpeg_with_exif(
        monkey_img,
        out_dir / "02_macaque_monkey_trap.jpg",
        dt_str="2026:01:15 11:00:00",
        lat=31.2310,
        lon=121.4740,
    )

    sunflower_real = _fetch_image([
        "https://ghfast.top/https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n11939491_daisy.JPEG",
        "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n11939491_daisy.JPEG",
    ])
    save_jpeg_with_exif(
        sunflower_real,
        out_dir / "03_daisy_flower_trap.jpg",
        dt_str="2026:02:05 15:00:00",
        lat=31.2305,
        lon=121.4735,
    )

    # 3. Real Domestic Pet (Tabby Cat from local TensorRT data + Golden Retriever dog)
    cat_img = Image.open("/usr/src/tensorrt/data/resnet50/tabby_tiger_cat.jpg").convert("RGB")
    save_jpeg_with_exif(
        cat_img,
        out_dir / "04_pet_tabby_cat.jpg",
        dt_str="2026:02:14 16:00:00",
        lat=31.2302,
        lon=121.4739,
    )

    # 4. Real Single Human Portrait + Single Human with Tiny Background Passerby Trap
    person1_img = _fetch_image([
        "https://ghfast.top/https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama.jpg",
        "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama.jpg",
    ])
    person2_img = _fetch_image([
        "https://ghfast.top/https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/biden.jpg",
        "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/biden.jpg",
    ])
    save_jpeg_with_exif(
        person1_img,
        out_dir / "05_single_person_portrait.jpg",
        dt_str="2026:02:20 13:00:00",
        lat=31.2308,
        lon=121.4731,
    )

    # 5. Single Person Foreground + Tiny Background Passerby (Trap: MUST be 人物, MUST NOT be 合照!)
    scenic_bg = Image.open("/usr/share/backgrounds/Mirror_by_Uday_Nakade.jpg").convert("RGB").resize((1600, 1066))
    fg_p1 = person1_img.resize((460, 580))
    tiny_passerby = person2_img.resize((95, 120))  # Tiny distant tourist (~4% area of main person!)
    passerby_scene = scenic_bg.copy()
    passerby_scene.paste(fg_p1, (140, 486))
    passerby_scene.paste(tiny_passerby, (1320, 620))
    save_jpeg_with_exif(
        passerby_scene,
        out_dir / "06_person_with_tiny_passerby_trap.jpg",
        dt_str="2026:03:02 15:10:00",
        lat=31.2306,
        lon=121.4738,
    )

    # 6. Real Multi-Person Group Photo (Two equal foreground people -> MUST have BOTH 人物 AND 合照!)
    two_people_img = _fetch_image([
        "https://ghfast.top/https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/two_people.jpg",
        "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/two_people.jpg",
    ])
    save_jpeg_with_exif(
        two_people_img,
        out_dir / "07_two_friends_group_photo.jpg",
        dt_str="2026:03:10 17:30:00",
        lat=31.2301,
        lon=121.4732,
    )

    # 7. Real Mountain Lake & Blue Sky Landscape (Away-from-Home Vacation Trip in Sanya -> 风景 + 天空 + 旅游照片!)
    landscape_sky = Image.open("/usr/share/backgrounds/Mirror_by_Uday_Nakade.jpg").convert("RGB").resize((1920, 1280))
    save_jpeg_with_exif(
        landscape_sky,
        out_dir / "08_sanya_trip_landscape_sky.jpg",
        dt_str="2026:05:01 16:30:00",
        lat=18.2528,
        lon=109.5119,  # >1800 km from Shanghai Home -> Trip Session!
    )

    # 8. Mid-Trip Non-GPS Camera Photo (Group photo taken on Day 2 of Sanya trip without GPS -> inherits 旅游照片 + 合照 + 人物!)
    save_jpeg_with_exif(
        two_people_img,
        out_dir / "09_sanya_trip_day2_nogps_group.jpg",
        dt_str="2026:05:02 11:00:00",
        lat=None,
        lon=None,
    )
    # Anchor end of Sanya trip on May 3
    cherry_scenery = Image.open("/usr/share/backgrounds/Cherry_Tree_in_Lakones_by_elenastravoravdi.jpg").convert("RGB").resize((1600, 1066))
    save_jpeg_with_exif(
        cherry_scenery,
        out_dir / "10_sanya_trip_day3_gps.jpg",
        dt_str="2026:05:03 10:00:00",
        lat=18.2600,
        lon=109.5200,
    )

    # 9. Mobile App Screenshot containing BOTH a Real Human Face AND a Mountain Landscape!
    # (Trap: MUST be 是否手机截图, and MUST SUPPRESS 人物 / 合照 / 风景 / 旅游照片!)
    sc_w, sc_h = 1179, 2556
    sc_canvas = Image.new("RGB", (sc_w, sc_h), (246, 247, 251))
    draw = ImageDraw.Draw(sc_canvas)
    f_sm = _load_font(32)
    f_md = _load_font(42)
    f_lg = _load_font(50)
    # Top iOS/Android mobile status bar + app navigation bar
    draw.rectangle([0, 0, sc_w, 110], fill=(255, 255, 255))
    draw.text((48, 36), "09:41   5G", fill=(20, 20, 20), font=f_sm)
    draw.text((sc_w - 220, 36), "WiFi  98%", fill=(20, 20, 20), font=f_sm)
    draw.rectangle([0, 112, sc_w, 225], fill=(255, 255, 255))
    draw.text((48, 145), "< Back        Discover Feed        ...", fill=(30, 30, 30), font=f_md)
    # Embedded influencer face & scenic photo inside the social feed screenshot
    sc_canvas.paste(person1_img.resize((340, 420)), (60, 270))
    sc_canvas.paste(landscape_sky.resize((660, 420)), (440, 270))
    y_txt = 740
    feed_lines = [
        "Travel Guide & Daily Photography Notes",
        "1. Recommended camera settings for sunset lakes",
        "2. Best local coffee shops and walking routes",
        "3. Comments (128)   Likes (2.4k)   Bookmarks (890)",
        "User_Alice: Looks amazing! Saved for next weekend.",
        "User_Bob: Where was the second photo taken?",
        "Tap here to reply or share to Moments...",
    ]
    for line in feed_lines:
        draw.rectangle([48, y_txt - 10, sc_w - 48, y_txt + 66], fill=(255, 255, 255))
        draw.text((72, y_txt + 6), line, fill=(35, 35, 40), font=f_sm)
        y_txt += 105
    # Bottom mobile navigation dock
    draw.rectangle([0, sc_h - 170, sc_w, sc_h], fill=(255, 255, 255))
    draw.text((90, sc_h - 115), "Home        Search        +Post        Messages        Me", fill=(40, 40, 40), font=f_md)
    sc_canvas.save(out_dir / "Screenshot_20260502_feed_with_face.png", format="PNG")

    # 10. Physical Paper Document / Invoice photographed on a Wooden Desk -> 文档 (MUST NOT be 是否手机截图 or 风景!)
    desk = Image.new("RGB", (1600, 1200), (138, 102, 68))
    rng = np.random.default_rng(7)
    noise = rng.integers(-12, 13, size=(1200, 1600, 3), dtype=np.int16)
    desk_arr = np.clip(np.asarray(desk, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    desk = Image.fromarray(desk_arr)
    d_draw = ImageDraw.Draw(desk)
    # White physical A4 paper sheet with drop shadow on desk
    d_draw.rectangle([232, 92, 1385, 1125], fill=(80, 58, 38))
    d_draw.rectangle([220, 80, 1370, 1110], fill=(252, 251, 246), outline=(210, 205, 195), width=3)
    d_draw.text((460, 130), "OFFICIAL SERVICE INVOICE / CONTRACT", fill=(25, 25, 25), font=f_lg)
    d_draw.line([280, 210, 1310, 210], fill=(60, 60, 60), width=3)
    doc_lines = [
        "Invoice No: INV-2026-08942            Date: 2026-04-18",
        "Client: Local NAS Storage Systems Ltd.",
        "------------------------------------------------------------------",
        "Item 01   NVMe Enterprise Cache SSD 2TB            $189.00",
        "Item 02   Gigabit NAS Backup Array Maintenance      $95.00",
        "Item 03   Annual On-Premise Technical Support      $120.00",
        "------------------------------------------------------------------",
        "Subtotal: $404.00        Tax (6%): $24.24        Total: $428.24",
        "Terms: Please retain this physical paper receipt for accounting.",
        "Authorized Signature:  J. Chen",
    ]
    dy = 250
    for dl in doc_lines:
        d_draw.text((290, dy), dl, fill=(30, 30, 35), font=f_sm)
        dy += 74
    save_jpeg_with_exif(
        desk,
        out_dir / "11_paper_invoice_document.jpg",
        dt_str="2026:04:18 10:15:00",
        lat=31.2304,
        lon=121.4737,
    )

    manifest = {
        "cases": [
            {
                "filename": "01_flower_closeup.jpg",
                "description": "Real blue flower close-up (must be 植物, never 人物)",
                "must_have": ["植物"],
                "must_not_have": ["人物", "合照", "是否手机截图", "文档", "旅游照片"],
            },
            {
                "filename": "02_macaque_monkey_trap.jpg",
                "description": "Real macaque monkey portrait (HARD TRAP: never 人物/合照, never 家养宠物)",
                "must_have": [],
                "must_not_have": ["人物", "合照", "宠物", "是否手机截图", "文档"],
            },
            {
                "filename": "03_daisy_flower_trap.jpg",
                "description": "Real daisy flower close-up (HARD TRAP: circular petals never 人物)",
                "must_have": ["植物"],
                "must_not_have": ["人物", "合照", "是否手机截图", "文档"],
            },
            {
                "filename": "04_pet_tabby_cat.jpg",
                "description": "Real domestic tabby cat (宠物, never 人物)",
                "must_have": ["宠物"],
                "must_not_have": ["人物", "合照", "是否手机截图", "文档"],
            },
            {
                "filename": "05_single_person_portrait.jpg",
                "description": "Real single person portrait (人物, never 合照)",
                "must_have": ["人物"],
                "must_not_have": ["合照", "是否手机截图", "宠物", "植物"],
            },
            {
                "filename": "06_person_with_tiny_passerby_trap.jpg",
                "description": "Single foreground person + tiny distant passerby (人物, passerby filtered from 合照!)",
                "must_have": ["人物"],
                "must_not_have": ["合照", "是否手机截图"],
            },
            {
                "filename": "07_two_friends_group_photo.jpg",
                "description": "Two foreground people together at home city (人物 + 合照, not 旅游照片)",
                "must_have": ["人物", "合照"],
                "must_not_have": ["是否手机截图", "旅游照片", "宠物"],
            },
            {
                "filename": "08_sanya_trip_landscape_sky.jpg",
                "description": "Sanya vacation mountain lake & sky with GPS (风景 + 天空 + 旅游照片)",
                "must_have": ["风景", "天空", "旅游照片"],
                "must_not_have": ["人物", "合照", "是否手机截图", "文档"],
            },
            {
                "filename": "09_sanya_trip_day2_nogps_group.jpg",
                "description": "Sanya Day-2 DSLR group photo WITHOUT GPS (inherits 旅游照片 + 人物 + 合照!)",
                "must_have": ["人物", "合照", "旅游照片"],
                "must_not_have": ["是否手机截图", "文档"],
            },
            {
                "filename": "Screenshot_20260502_feed_with_face.png",
                "description": "Mobile app screenshot taken DURING Sanya trip containing a human face & landscape (MUST be 是否手机截图 ONLY, suppressing 人物/风景/旅游照片!)",
                "must_have": ["是否手机截图"],
                "must_not_have": ["人物", "合照", "风景", "天空", "旅游照片"],
            },
            {
                "filename": "11_paper_invoice_document.jpg",
                "description": "Physical paper invoice photographed on wooden desk with camera EXIF (文档, not 是否手机截图)",
                "must_have": ["文档"],
                "must_not_have": ["是否手机截图", "人物", "合照", "风景", "宠物"],
            },
        ]
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {len(manifest['cases'])} real hard-case evaluation images in {out_dir}")
    return manifest_path


if __name__ == "__main__":
    build_hard_cases(PROJECT_ROOT / "tests" / "fixtures" / "hard_cases")
