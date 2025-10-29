# -*- coding: utf-8 -*-
"""
批处理 1980–2020 年：按月/季/年计算阈值(支持 daily / monthly_sum) → 逐日比较 → 新疆裁剪 → 仅输出汇总次数图
依赖：numpy, rasterio, geopandas, shapely
pip install numpy rasterio geopandas shapely
"""

import os
import glob
import numpy as np
import geopandas as gpd
import rasterio
from shapely.geometry import mapping
from rasterio.mask import mask
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile

# ===================== 可配置参数 =====================
ROOT_DIR    = r"E:\Pythondatadorenew\1980-2020R"       # 年份根目录（其下有 1980, 1981, ...）
XJ_SHP      = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"

YEAR_START  = 1981
YEAR_END    = 2020

PERCENTILE  = 90                 # 0~100，改成 50 就是 P50
THRESH_MODE = "daily"            # "daily"(推荐) 或 "monthly_sum"
HIST_BINS   = 4096               # daily 模式下直方图精度
SAVE_MONTHLY_THRESHOLD_TXT = True
# =====================================================

SEASONS = {
    "Spring": [3, 4, 5],         # 春
    "Summer": [6, 7, 8],         # 夏
    "Autumn": [9, 10, 11],       # 秋
    "Winter": [12, 1, 2],        # 冬（同一年内的12/1/2）
}

# ------------------ 通用工具 ------------------
def _validate_percentile(p):
    if not (0 <= p <= 100):
        raise ValueError(f"PERCENTILE 必须在0~100之间，你给的是 {p}")
    return float(p)

def write_with_stats(out_path, arr, crs, transform, dtype, nodata):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width":  arr.shape[1],
        "count":  1,
        "dtype":  dtype,
        "crs":    crs,
        "transform": transform,
        "compress": "lzw",
        "tiled": True,
        "nodata": nodata
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr, 1)
        mask_valid = (arr != nodata) if nodata is not None else np.ones_like(arr, dtype=bool)
        v = arr[mask_valid]
        if v.size:
            dst.update_tags(1,
                STATISTICS_MINIMUM=str(float(v.min())),
                STATISTICS_MAXIMUM=str(float(v.max())),
                STATISTICS_MEAN=str(float(v.mean())),
                STATISTICS_STDDEV=str(float(v.std()))
            )

def list_month_tifs(after_dir, month_num):
    mdir = os.path.join(after_dir, f"Month{month_num:02d}")
    return sorted(glob.glob(os.path.join(mdir, "*.tif")) + glob.glob(os.path.join(mdir, "*.tiff")))

def find_any_tif(after_dir):
    for m in range(1, 13):
        tifs = list_month_tifs(after_dir, m)
        if tifs:
            return tifs[0]
    return None

def build_inside_mask_and_geoms(any_tif_path, shp_path):
    with rasterio.open(any_tif_path) as src:
        h, w = src.height, src.width
        transform = src.transform
        crs = src.crs
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        raise ValueError("新疆 shp 缺少 CRS 定义。")
    if gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    geoms = [mapping(geom) for geom in gdf.geometry if geom is not None]
    if not geoms:
        raise ValueError("新疆 shp 未读取到有效几何。")
    inside_mask = geometry_mask(geoms, out_shape=(h, w), transform=transform, invert=True)
    return inside_mask, geoms, crs, transform

# ------------------ 阈值计算 ------------------
def compute_threshold_daily(tif_paths, inside_mask, percentile):
    vmin, vmax = None, None
    for fp in tif_paths:
        with rasterio.open(fp) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a = np.where(a == src.nodata, np.nan, a)
            a = np.where(inside_mask, a, np.nan)
            if np.any(~np.isnan(a)):
                vmin = np.nanmin(a) if vmin is None else min(vmin, np.nanmin(a))
                vmax = np.nanmax(a) if vmax is None else max(vmax, np.nanmax(a))
    if vmin is None or vmax is None:
        raise ValueError("没有有效的每日像元值，无法计算 daily 阈值。")
    if vmin == vmax:
        return float(vmin)

    bins = HIST_BINS
    hist = np.zeros(bins, dtype=np.int64)
    edges = np.linspace(vmin, vmax, bins + 1)
    for fp in tif_paths:
        with rasterio.open(fp) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a = np.where(a == src.nodata, np.nan, a)
            a = np.where(inside_mask, a, np.nan)
            vals = a[~np.isnan(a)]
            if vals.size:
                h, _ = np.histogram(vals, bins=edges)
                hist += h
    total = hist.sum()
    if total == 0:
        raise ValueError("每日值直方图为空，无法计算 daily 阈值。")
    target = total * (percentile / 100.0)
    idx = int(np.searchsorted(np.cumsum(hist), target))
    idx = np.clip(idx, 0, bins - 1)
    return float(edges[idx])

def compute_threshold_period_sum(tif_paths, inside_mask, percentile):
    with rasterio.open(tif_paths[0]) as src0:
        h, w = src0.height, src0.width
    s = np.zeros((h, w), dtype=np.float64)
    c = np.zeros((h, w), dtype=np.uint16)
    for fp in tif_paths:
        with rasterio.open(fp) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a = np.where(a == src.nodata, np.nan, a)
            a = np.where(inside_mask, a, np.nan)
            ok = ~np.isnan(a)
            if np.any(ok):
                s[ok] += a[ok]; c[ok] += 1
    s[c == 0] = np.nan
    vals = s[inside_mask & ~np.isnan(s)]
    if vals.size == 0:
        raise ValueError("期内累计为空，无法计算 monthly_sum 阈值。")
    return float(np.nanpercentile(vals, percentile))

def compute_threshold(tif_paths, inside_mask, percentile, mode):
    return compute_threshold_daily(tif_paths, inside_mask, percentile) if mode == "daily" \
        else compute_threshold_period_sum(tif_paths, inside_mask, percentile) if mode == "monthly_sum" \
        else (_ for _ in ()).throw(ValueError("THRESH_MODE 只能为 'daily' 或 'monthly_sum'"))

# ------------------ 汇总（按阈值计数，不保存逐日） ------------------
def accumulate_count(tif_paths, geoms, threshold, nodata_uint16):
    monthly_sum = None
    out_transform = None
    out_crs = None
    valid_mask_clip = None

    for fp in tif_paths:
        with rasterio.open(fp) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a = np.where(a == src.nodata, np.nan, a)

            bin_full = np.where(np.isnan(a), 0, (a > threshold).astype(np.uint8))

            profile_bin = src.profile.copy()
            profile_bin.update(dtype="uint8", count=1, nodata=255)
            with MemoryFile() as memfile:
                with memfile.open(**profile_bin) as mem:
                    mem.write(bin_full, 1)
                    clipped, out_transform_tmp = mask(mem, geoms, crop=True, filled=True, nodata=255)

            bin_clip = clipped[0].astype(np.uint8)
            if monthly_sum is None:
                monthly_sum = np.zeros_like(bin_clip, dtype=np.uint16)
                out_transform = out_transform_tmp
                out_crs = src.crs
                valid_mask_clip = (bin_clip != 255)

            monthly_sum += np.where(bin_clip == 255, 0, bin_clip).astype(np.uint16)

    if monthly_sum is None:
        raise ValueError("给定时段内没有可用影像。")
    monthly_sum[~valid_mask_clip] = nodata_uint16
    return monthly_sum, out_crs, out_transform

# ------------------ 单年处理 ------------------
def process_single_year(year_dir, shp_path, percentile=90, mode="daily"):
    percentile = _validate_percentile(percentile)
    after_dir = os.path.join(year_dir, "After")
    out_dir   = os.path.join(year_dir, "ending")
    os.makedirs(out_dir, exist_ok=True)

    any_tif = find_any_tif(after_dir)
    if not any_tif:
        print(f"[{os.path.basename(year_dir)}] 未找到任何tif，跳过。")
        return
    inside_mask, geoms, _, _ = build_inside_mask_and_geoms(any_tif, shp_path)

    nodata_u16 = np.uint16(65535)

    # —— 每月 ——
    for m in range(1, 13):
        tif_list = list_month_tifs(after_dir, m)
        if not tif_list:
            print(f"[{os.path.basename(year_dir)}] Month{m:02d} 无数据，跳过。")
            continue
        thr = compute_threshold(tif_list, inside_mask, percentile, mode)
        if SAVE_MONTHLY_THRESHOLD_TXT:
            with open(os.path.join(out_dir, f"Month{m:02d}_threshold_{mode}_P{int(percentile)}.txt"),
                      "w", encoding="utf-8") as fw:
                fw.write(f"Mode={mode}\nP{int(percentile)} threshold = {thr}\n")
        sum_arr, out_crs, out_transform = accumulate_count(tif_list, geoms, thr, nodata_u16)
        out_month = os.path.join(out_dir, f"Month{m:02d}_count_gtP{int(percentile)}_{mode}_clip.tif")
        write_with_stats(out_month, sum_arr.astype(np.uint16), out_crs, out_transform,
                         dtype="uint16", nodata=nodata_u16)
        print(f"[{os.path.basename(year_dir)}] 完成 Month{m:02d} → {out_month}")

    # —— 全年 ——
    all_tifs = []
    for m in range(1, 13):
        all_tifs += list_month_tifs(after_dir, m)
    if all_tifs:
        thr_y = compute_threshold(all_tifs, inside_mask, percentile, mode)
        with open(os.path.join(out_dir, f"Year_threshold_{mode}_P{int(percentile)}.txt"),
                  "w", encoding="utf-8") as fw:
            fw.write(f"Mode={mode}\nP{int(percentile)} threshold = {thr_y}\n")
        sum_y, out_crs, out_transform = accumulate_count(all_tifs, geoms, thr_y, nodata_u16)
        out_year = os.path.join(out_dir, f"Year_count_gtP{int(percentile)}_{mode}_clip.tif")
        write_with_stats(out_year, sum_y.astype(np.uint16), out_crs, out_transform,
                         dtype="uint16", nodata=nodata_u16)
        print(f"[{os.path.basename(year_dir)}] 完成 Year → {out_year}")

    # —— 四季 ——
    for sname, months in SEASONS.items():
        tif_list = []
        for m in months:
            tif_list += list_month_tifs(after_dir, m)
        if not tif_list:
            print(f"[{os.path.basename(year_dir)}] 季节 {sname} 无数据，跳过。")
            continue
        thr_s = compute_threshold(tif_list, inside_mask, percentile, mode)
        with open(os.path.join(out_dir, f"Season_{sname}_threshold_{mode}_P{int(percentile)}.txt"),
                  "w", encoding="utf-8") as fw:
            fw.write(f"Mode={mode}\nP{int(percentile)} threshold = {thr_s}\n")
        sum_s, out_crs, out_transform = accumulate_count(tif_list, geoms, thr_s, nodata_u16)
        out_season = os.path.join(out_dir, f"Season_{sname}_count_gtP{int(percentile)}_{mode}_clip.tif")
        write_with_stats(out_season, sum_s.astype(np.uint16), out_crs, out_transform,
                         dtype="uint16", nodata=nodata_u16)
        print(f"[{os.path.basename(year_dir)}] 完成 Season {sname} → {out_season}")

# ------------------ 批量多年 ------------------
def process_years(root_dir, year_start, year_end, shp_path, percentile=90, mode="daily"):
    for y in range(year_start, year_end + 1):
        year_dir = os.path.join(root_dir, str(y))
        if not os.path.isdir(year_dir):
            print(f"[{y}] 目录不存在，跳过：{year_dir}")
            continue
        print(f"===== 处理 {y} 年 =====")
        try:
            process_single_year(year_dir, shp_path, percentile=percentile, mode=mode)
        except Exception as e:
            print(f"[{y}] 出错：{e}")

if __name__ == "__main__":
    process_years(ROOT_DIR, YEAR_START, YEAR_END, XJ_SHP,
                  percentile=PERCENTILE, mode=THRESH_MODE)
