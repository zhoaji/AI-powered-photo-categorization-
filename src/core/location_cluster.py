"""Offline GPS Reverse Geocoding, Spatial Clustering, Trip Location Inheritance & Folder Place-Name Matcher."""

from __future__ import annotations

import json
import math
from typing import Any

from src.core.trip_cluster import haversine_km

# Built-in 100% offline gazetteer: (city_or_spot_name, province_or_country, lat, lon)
# Covers major Chinese municipalities, provincial capitals, prefecture cities, top scenic spots & global destinations.
OFFLINE_GAZETTEER: list[tuple[str, str, float, float]] = [
    # 直辖市与港澳台
    ("北京", "北京", 39.9042, 116.4074),
    ("上海", "上海", 31.2304, 121.4737),
    ("天津", "天津", 39.0842, 117.2010),
    ("重庆", "重庆", 29.5630, 106.5516),
    ("香港", "香港", 22.3193, 114.1694),
    ("澳门", "澳门", 22.1987, 113.5439),
    ("台北", "台湾", 25.0330, 121.5654),
    ("台中", "台湾", 24.1477, 120.6736),
    ("高雄", "台湾", 22.6273, 120.3014),
    ("花莲", "台湾", 23.9872, 121.6015),
    ("垦丁", "台湾", 21.9483, 120.7798),
    # 广东 / 海南 / 广西 / 福建
    ("广州", "广东", 23.1291, 113.2644),
    ("深圳", "广东", 22.5431, 114.0579),
    ("珠海", "广东", 22.2710, 113.5767),
    ("佛山", "广东", 23.0215, 113.1214),
    ("东莞", "广东", 23.0207, 113.7518),
    ("中山", "广东", 22.5176, 113.3928),
    ("惠州", "广东", 23.1115, 114.4152),
    ("江门", "广东", 22.5787, 113.0819),
    ("汕头", "广东", 23.3535, 116.6822),
    ("潮州", "广东", 23.6567, 116.6226),
    ("湛江", "广东", 21.2707, 110.3594),
    ("清远", "广东", 23.6820, 113.0560),
    ("韶关", "广东", 24.8104, 113.5972),
    ("阳江", "广东", 21.8579, 111.9822),
    ("三亚", "海南", 18.2528, 109.5119),
    ("海口", "海南", 20.0440, 110.1999),
    ("万宁", "海南", 18.7953, 110.3896),
    ("陵水", "海南", 18.5050, 110.0372),
    ("琼海", "海南", 19.2584, 110.4746),
    ("南宁", "广西", 22.8170, 108.3665),
    ("桂林", "广西", 25.2736, 110.2900),
    ("阳朔", "广西", 24.7784, 110.4966),
    ("北海", "广西", 21.4811, 109.1199),
    ("柳州", "广西", 24.3264, 109.4281),
    ("崇左", "广西", 22.3774, 107.3649),
    ("福州", "福建", 26.0745, 119.2965),
    ("厦门", "福建", 24.4798, 118.0894),
    ("泉州", "福建", 24.8741, 118.6757),
    ("漳州", "福建", 24.5130, 117.6471),
    ("武夷山", "福建", 27.7566, 118.0355),
    ("霞浦", "福建", 26.8857, 120.0051),
    # 浙江 / 江苏 / 安徽 / 江西
    ("杭州", "浙江", 30.2741, 120.1551),
    ("千岛湖", "浙江", 29.6048, 119.0419),
    ("宁波", "浙江", 29.8683, 121.5440),
    ("温州", "浙江", 27.9943, 120.6994),
    ("嘉兴", "浙江", 30.7461, 120.7555),
    ("乌镇", "浙江", 30.7450, 120.4965),
    ("湖州", "浙江", 30.8943, 120.0868),
    ("莫干山", "浙江", 30.6012, 119.8576),
    ("绍兴", "浙江", 30.0303, 120.5802),
    ("舟山", "浙江", 29.9853, 122.2072),
    ("金华", "浙江", 29.0791, 119.6474),
    ("台州", "浙江", 28.6564, 121.4208),
    ("丽水", "浙江", 28.4676, 119.9228),
    ("南京", "江苏", 32.0603, 118.7969),
    ("苏州", "江苏", 31.2989, 120.5853),
    ("无锡", "江苏", 31.4912, 120.3119),
    ("常州", "江苏", 31.8112, 119.9741),
    ("扬州", "江苏", 32.3942, 119.4129),
    ("南通", "江苏", 31.9802, 120.8943),
    ("镇江", "江苏", 32.1878, 119.4258),
    ("徐州", "江苏", 34.2058, 117.2841),
    ("连云港", "江苏", 34.5965, 119.2216),
    ("盐城", "江苏", 33.3474, 120.1636),
    ("合肥", "安徽", 31.8206, 117.2272),
    ("黄山", "安徽", 29.7147, 118.3375),
    ("芜湖", "安徽", 31.3529, 118.4331),
    ("南昌", "江西", 28.6820, 115.8579),
    ("九江", "江西", 29.7051, 116.0019),
    ("庐山", "江西", 29.5632, 115.9929),
    ("景德镇", "江西", 29.2688, 117.1784),
    ("婺源", "江西", 29.2484, 117.8611),
    ("上饶", "江西", 28.4549, 117.9434),
    ("赣州", "江西", 25.8318, 114.9350),
    # 四川 / 云南 / 贵州 / 西藏
    ("成都", "四川", 30.5728, 104.0668),
    ("乐山", "四川", 29.5521, 103.7656),
    ("峨眉山", "四川", 29.6012, 103.4844),
    ("九寨沟", "四川", 33.2600, 103.9186),
    ("稻城亚丁", "四川", 28.4578, 100.2981),
    ("康定", "四川", 30.0510, 101.9626),
    ("绵阳", "四川", 31.4675, 104.6791),
    ("西昌", "四川", 27.8952, 102.2635),
    ("昆明", "云南", 24.8801, 102.8329),
    ("大理", "云南", 25.6065, 100.2676),
    ("丽江", "云南", 26.8721, 100.2299),
    ("香格里拉", "云南", 27.8268, 99.7065),
    ("西双版纳", "云南", 22.0088, 100.7972),
    ("腾冲", "云南", 25.0205, 98.4907),
    ("泸沽湖", "云南", 27.6976, 100.7797),
    ("贵阳", "贵州", 26.6470, 106.6302),
    ("安顺", "贵州", 26.2531, 105.9476),
    ("遵义", "贵州", 27.7257, 106.9274),
    ("黔东南", "贵州", 26.5836, 107.9829),
    ("拉萨", "西藏", 29.6500, 91.1000),
    ("林芝", "西藏", 29.6491, 94.3615),
    ("日喀则", "西藏", 29.2675, 88.8811),
    # 湖北 / 湖南 / 河南 / 山东 / 山西 / 河北
    ("武汉", "湖北", 30.5928, 114.3055),
    ("宜昌", "湖北", 30.6920, 111.2865),
    ("恩施", "湖北", 30.2722, 109.4882),
    ("襄阳", "湖北", 32.0090, 112.1224),
    ("长沙", "湖南", 28.2282, 112.9388),
    ("张家界", "湖南", 29.1171, 110.4792),
    ("凤凰古城", "湖南", 27.9482, 109.5991),
    ("郴州", "湖南", 25.7705, 113.0147),
    ("郑州", "河南", 34.7466, 113.6253),
    ("洛阳", "河南", 34.6197, 112.4540),
    ("开封", "河南", 34.7971, 114.3076),
    ("济南", "山东", 36.6512, 117.1201),
    ("青岛", "山东", 36.0671, 120.3826),
    ("烟台", "山东", 37.4638, 121.4479),
    ("威海", "山东", 37.5131, 122.1204),
    ("日照", "山东", 35.4164, 119.5269),
    ("泰安", "山东", 36.2003, 117.0876),
    ("淄博", "山东", 36.8135, 118.0549),
    ("太原", "山西", 37.8706, 112.5489),
    ("大同", "山西", 40.0768, 113.3001),
    ("平遥", "山西", 37.1893, 112.1756),
    ("石家庄", "河北", 38.0428, 114.5149),
    ("秦皇岛", "河北", 39.9354, 119.6005),
    ("承德", "河北", 40.9515, 117.9634),
    ("保定", "河北", 38.8740, 115.4648),
    # 陕西 / 甘肃 / 青海 / 宁夏 / 新疆 / 内蒙古 / 东北
    ("西安", "陕西", 34.3416, 108.9398),
    ("延安", "陕西", 36.5854, 109.4898),
    ("兰州", "甘肃", 36.0611, 103.8343),
    ("敦煌", "甘肃", 40.1421, 94.6620),
    ("张掖", "甘肃", 38.9259, 100.4498),
    ("嘉峪关", "甘肃", 39.7731, 98.2892),
    ("西宁", "青海", 36.6171, 101.7782),
    ("青海湖", "青海", 36.8878, 100.2008),
    ("茶卡盐湖", "青海", 36.7924, 99.0807),
    ("格尔木", "青海", 36.4024, 94.9033),
    ("银川", "宁夏", 38.4872, 106.2309),
    ("中卫", "宁夏", 37.5003, 105.1968),
    ("乌鲁木齐", "新疆", 43.8256, 87.6168),
    ("阿勒泰", "新疆", 47.8449, 88.1413),
    ("喀纳斯", "新疆", 48.7056, 87.0147),
    ("伊宁", "新疆", 43.9169, 81.3242),
    ("赛里木湖", "新疆", 44.5973, 81.1778),
    ("那拉提", "新疆", 43.3144, 84.0172),
    ("喀什", "新疆", 39.4704, 75.9898),
    ("吐鲁番", "新疆", 42.9513, 89.1895),
    ("呼和浩特", "内蒙古", 40.8426, 111.7492),
    ("呼伦贝尔", "内蒙古", 49.2116, 119.7657),
    ("包头", "内蒙古", 40.6574, 109.8404),
    ("鄂尔多斯", "内蒙古", 39.6083, 109.7813),
    ("哈尔滨", "黑龙江", 45.8038, 126.5350),
    ("雪乡", "黑龙江", 44.4570, 128.2340),
    ("漠河", "黑龙江", 52.9720, 122.5392),
    ("长春", "吉林", 43.8171, 125.3235),
    ("长白山", "吉林", 42.0064, 128.0558),
    ("延吉", "吉林", 42.8913, 129.5089),
    ("沈阳", "辽宁", 41.8057, 123.4315),
    ("大连", "辽宁", 38.9140, 121.6147),
    ("丹东", "辽宁", 40.0005, 124.3547),
    # 热门海外旅行城市
    ("东京", "日本", 35.6762, 139.6503),
    ("横滨", "日本", 35.4437, 139.6380),
    ("富士山", "日本", 35.3606, 138.7274),
    ("大阪", "日本", 34.6937, 135.5023),
    ("京都", "日本", 35.0116, 135.7681),
    ("奈良", "日本", 34.6851, 135.8048),
    ("名古屋", "日本", 35.1815, 136.9066),
    ("福冈", "日本", 33.5902, 130.4017),
    ("札幌", "日本", 43.0618, 141.3545),
    ("冲绳", "日本", 26.2124, 127.6809),
    ("首尔", "韩国", 37.5665, 126.9780),
    ("釜山", "韩国", 35.1796, 129.0756),
    ("济州岛", "韩国", 33.4996, 126.5312),
    ("曼谷", "泰国", 13.7563, 100.5018),
    ("普吉岛", "泰国", 7.8804, 98.3923),
    ("清迈", "泰国", 18.7883, 98.9853),
    ("新加坡", "新加坡", 1.3521, 103.8198),
    ("吉隆坡", "马来西亚", 3.1390, 101.6869),
    ("亚庇", "马来西亚", 5.9804, 116.0735),
    ("巴厘岛", "印尼", -8.4095, 115.1889),
    ("河内", "越南", 21.0278, 105.8342),
    ("岘港", "越南", 16.0544, 108.2022),
    ("胡志明市", "越南", 10.8231, 106.6297),
    ("迪拜", "阿联酋", 25.2048, 55.2708),
    ("伊斯坦布尔", "土耳其", 41.0082, 28.9784),
    ("巴黎", "法国", 48.8566, 2.3522),
    ("伦敦", "英国", 51.5072, -0.1276),
    ("罗马", "意大利", 41.9028, 12.4964),
    ("米兰", "意大利", 45.4642, 9.1900),
    ("威尼斯", "意大利", 45.4408, 12.3155),
    ("巴塞罗那", "西班牙", 41.3874, 2.1686),
    ("马德里", "西班牙", 40.4168, -3.7038),
    ("苏黎世", "瑞士", 47.3769, 8.5417),
    ("慕尼黑", "德国", 48.1351, 11.5820),
    ("阿姆斯特丹", "荷兰", 52.3676, 4.9041),
    ("悉尼", "澳大利亚", -33.8688, 151.2093),
    ("墨尔本", "澳大利亚", -37.8136, 144.9631),
    ("奥克兰", "新西兰", -36.8485, 174.7633),
    ("皇后镇", "新西兰", -45.0312, 168.6626),
    ("纽约", "美国", 40.7128, -74.0060),
    ("洛杉矶", "美国", 34.0522, -118.2437),
    ("旧金山", "美国", 37.7749, -122.4194),
    ("西雅图", "美国", 47.6062, -122.3321),
    ("夏威夷", "美国", 21.3069, -157.8583),
    ("温哥华", "加拿大", 49.2827, -123.1207),
    ("多伦多", "加拿大", 43.6532, -79.3832),
]

# Pre-sorted keyword list (longest place name first) for folder-name fallback matching
_FOLDER_PLACE_KEYWORDS: list[tuple[str, str, float, float]] = sorted(
    [item for item in OFFLINE_GAZETTEER if len(item[0]) >= 2],
    key=lambda x: len(x[0]),
    reverse=True,
)

# Common English -> Chinese folder name aliases (e.g. "2026_Sanya" -> "三亚", "Tokyo_Trip" -> "东京")
ENGLISH_PLACE_ALIASES: dict[str, tuple[str, str, float, float]] = {
    "beijing": ("北京", "北京", 39.9042, 116.4074),
    "shanghai": ("上海", "上海", 31.2304, 121.4737),
    "guangzhou": ("广州", "广东", 23.1291, 113.2644),
    "shenzhen": ("深圳", "广东", 22.5431, 114.0579),
    "hangzhou": ("杭州", "浙江", 30.2741, 120.1551),
    "nanjing": ("南京", "江苏", 32.0603, 118.7969),
    "suzhou": ("苏州", "江苏", 31.2989, 120.5853),
    "chengdu": ("成都", "四川", 30.5728, 104.0668),
    "chongqing": ("重庆", "重庆", 29.5630, 106.5516),
    "wuhan": ("武汉", "湖北", 30.5928, 114.3055),
    "xian": ("西安", "陕西", 34.3416, 108.9398),
    "sanya": ("三亚", "海南", 18.2528, 109.5119),
    "xiamen": ("厦门", "福建", 24.4798, 118.0894),
    "qingdao": ("青岛", "山东", 36.0671, 120.3826),
    "dali": ("大理", "云南", 25.6065, 100.2676),
    "lijiang": ("丽江", "云南", 26.8721, 100.2299),
    "guilin": ("桂林", "广西", 25.2736, 110.2900),
    "lhasa": ("拉萨", "西藏", 29.6500, 91.1000),
    "harbin": ("哈尔滨", "黑龙江", 45.8038, 126.5350),
    "hongkong": ("香港", "香港", 22.3193, 114.1694),
    "macau": ("澳门", "澳门", 22.1987, 113.5439),
    "taipei": ("台北", "台湾", 25.0330, 121.5654),
    "tokyo": ("东京", "日本", 35.6762, 139.6503),
    "osaka": ("大阪", "日本", 34.6937, 135.5023),
    "kyoto": ("京都", "日本", 35.0116, 135.7681),
    "hokkaido": ("札幌", "日本", 43.0618, 141.3545),
    "okinawa": ("冲绳", "日本", 26.2124, 127.6809),
    "seoul": ("首尔", "韩国", 37.5665, 126.9780),
    "jeju": ("济州岛", "韩国", 33.4996, 126.5312),
    "bangkok": ("曼谷", "泰国", 13.7563, 100.5018),
    "phuket": ("普吉岛", "泰国", 7.8804, 98.3923),
    "singapore": ("新加坡", "新加坡", 1.3521, 103.8198),
    "bali": ("巴厘岛", "印尼", -8.4095, 115.1889),
    "paris": ("巴黎", "法国", 48.8566, 2.3522),
    "london": ("伦敦", "英国", 51.5072, -0.1276),
    "sydney": ("悉尼", "澳大利亚", -33.8688, 151.2093),
}


def resolve_gps_to_place(
    lat: float,
    lon: float,
    manual_homes: list[dict[str, Any]] | None = None,
    city_radius_km: float = 58.0,
    suburb_radius_km: float = 115.0,
) -> dict[str, Any]:
    """
    Map (lat, lon) offline to a canonical location key & human-readable Chinese place name.
    """
    if manual_homes:
        for mh in manual_homes:
            m_name = str(mh.get("name") or "").strip()
            if not m_name:
                continue
            d = haversine_km(lat, lon, float(mh["lat"]), float(mh["lon"]))
            if d <= float(mh.get("radius_km", 35.0)):
                return {
                    "loc_key": f"home:{m_name}",
                    "name": m_name,
                    "region": "常驻地",
                    "center_lat": round(float(mh["lat"]), 5),
                    "center_lon": round(float(mh["lon"]), 5),
                }

    best_name = ""
    best_region = ""
    best_lat = lat
    best_lon = lon
    best_dist = float("inf")

    for name, region, g_lat, g_lon in OFFLINE_GAZETTEER:
        # Fast bounding-box pre-filter (~2.5 degrees) before haversine
        if abs(lat - g_lat) > 2.5 or abs(lon - g_lon) > 3.0:
            continue
        d = haversine_km(lat, lon, g_lat, g_lon)
        if d < best_dist:
            best_dist = d
            best_name = name
            best_region = region
            best_lat = g_lat
            best_lon = g_lon

    if best_name and best_dist <= city_radius_km:
        return {
            "loc_key": f"city:{best_name}",
            "name": best_name,
            "region": best_region,
            "center_lat": round(lat, 5),
            "center_lon": round(lon, 5),
        }

    # ~22 km spatial grid cell so nearby unknown/suburban spots group cleanly together
    grid_lat = int(round(lat / 0.20))
    grid_lon = int(round(lon / 0.24))
    if best_name and best_dist <= suburb_radius_km:
        return {
            "loc_key": f"near:{best_name}:{grid_lat}_{grid_lon}",
            "name": f"{best_name}周边",
            "region": best_region,
            "center_lat": round(lat, 5),
            "center_lon": round(lon, 5),
        }

    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    coord_label = f"地点 ({abs(lat):.2f}°{ns}, {abs(lon):.2f}°{ew})"
    return {
        "loc_key": f"grid:{grid_lat}_{grid_lon}",
        "name": coord_label,
        "region": best_region or "未知区域",
        "center_lat": round(lat, 5),
        "center_lon": round(lon, 5),
    }


def match_folder_or_filename_place(folder_hints: str, filenames: str = "") -> dict[str, Any] | None:
    """
    Detect explicit place names in NAS folder names (e.g. '2025_三亚旅行', '杭州西湖', '2026_Sanya')
    for non-GPS photos.
    """
    text = f"{folder_hints} {filenames}".strip()
    if not text:
        return None

    for name, region, g_lat, g_lon in _FOLDER_PLACE_KEYWORDS:
        if name in text:
            return {
                "loc_key": f"city:{name}",
                "name": name,
                "region": region,
                "center_lat": g_lat,
                "center_lon": g_lon,
            }

    lower_text = text.lower()
    for alias, (name, region, g_lat, g_lon) in ENGLISH_PLACE_ALIASES.items():
        if alias in lower_text:
            return {
                "loc_key": f"city:{name}",
                "name": name,
                "region": region,
                "center_lat": g_lat,
                "center_lon": g_lon,
            }
    return None


def compute_library_locations(
    photos_meta: list[dict[str, Any]],
    trips: list[dict[str, Any]],
    homes: list[dict[str, Any]],
    active_tags_by_pid: dict[str, set[str]],
    travel_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute location clusters and photo->location assignments across the library:
    1. Real EXIF GPS -> offline reverse-geocoded city/spot cluster.
    2. Non-GPS camera photos inside a Trip Session -> inherit trip's destination location.
    3. Non-GPS non-screenshot/non-document photos in a place-named folder -> match place album.
    """
    t_cfg = travel_cfg or {}
    manual_homes = t_cfg.get("manual_home_locations", [])
    use_folder_hints = bool(t_cfg.get("use_folder_name_hints", True))

    trip_map = {t["trip_id"]: t for t in trips if t.get("trip_id")}

    # Map loc_key -> aggregated cluster dict
    clusters: dict[str, dict[str, Any]] = {}
    # Map photo_id -> (loc_key, source)
    photo_assignments: dict[str, tuple[str, str]] = {}

    def _register_hit(pid: str, place: dict[str, Any], source: str, weight_coords: bool) -> None:
        lkey = place["loc_key"]
        if lkey not in clusters:
            clusters[lkey] = {
                "loc_key": lkey,
                "name": place["name"],
                "region": place.get("region") or "",
                "lats": [],
                "lons": [],
                "fallback_lat": place.get("center_lat"),
                "fallback_lon": place.get("center_lon"),
                "cover_photo_id": pid,
                "is_home": 0,
            }
        if weight_coords and place.get("center_lat") is not None and place.get("center_lon") is not None:
            clusters[lkey]["lats"].append(float(place["center_lat"]))
            clusters[lkey]["lons"].append(float(place["center_lon"]))
        photo_assignments[pid] = (lkey, source)

    for p in photos_meta:
        if p.get("is_trashed") or p.get("status") == "error":
            continue
        pid = p["photo_id"]
        p_tags = active_tags_by_pid.get(pid, set())
        is_screenshot = "是否手机截图" in p_tags
        is_document = "文档" in p_tags

        lat = p.get("gps_lat")
        lon = p.get("gps_lon")

        # Tier 1: Direct EXIF GPS
        if lat is not None and lon is not None and not is_screenshot:
            place = resolve_gps_to_place(float(lat), float(lon), manual_homes=manual_homes)
            _register_hit(pid, place, "gps", weight_coords=True)
            continue

        if is_screenshot or is_document:
            continue

        # Tier 2: Same-Trip inheritance for non-GPS camera photos (e.g. DSLR during vacation)
        tid = p.get("trip_id")
        if tid and tid in trip_map:
            tr = trip_map[tid]
            if tr.get("center_lat") is not None and tr.get("center_lon") is not None:
                place = resolve_gps_to_place(
                    float(tr["center_lat"]),
                    float(tr["center_lon"]),
                    manual_homes=manual_homes,
                )
                _register_hit(pid, place, "trip_inherit", weight_coords=False)
                continue

        # Tier 3: Folder / Filename place-name match (e.g., NAS folder "2025_三亚旅行")
        if use_folder_hints:
            f_hints = str(p.get("folder_hints") or "")
            f_names = str(p.get("filenames") or "")
            matched = match_folder_or_filename_place(f_hints, f_names)
            if matched is not None:
                _register_hit(pid, matched, "folder_hint", weight_coords=False)

    # Finalize centroids and detect which locations correspond to Resident Locations (homes)
    location_list: list[dict[str, Any]] = []
    for lkey, c in clusters.items():
        if c["lats"]:
            c_lat = round(sum(c["lats"]) / len(c["lats"]), 5)
            c_lon = round(sum(c["lons"]) / len(c["lons"]), 5)
        else:
            c_lat = c["fallback_lat"]
            c_lon = c["fallback_lon"]

        is_home = 1 if lkey.startswith("home:") else 0
        if not is_home and c_lat is not None and c_lon is not None and homes:
            for h in homes:
                if haversine_km(c_lat, c_lon, float(h["lat"]), float(h["lon"])) <= float(
                    h.get("radius_km", 45.0)
                ):
                    is_home = 1
                    break

        location_list.append(
            {
                "loc_key": lkey,
                "name": c["name"],
                "region": c["region"],
                "center_lat": c_lat,
                "center_lon": c_lon,
                "is_home": is_home,
                "cover_photo_id": c["cover_photo_id"],
            }
        )

    return {
        "locations": location_list,
        "photo_assignments": photo_assignments,
    }
