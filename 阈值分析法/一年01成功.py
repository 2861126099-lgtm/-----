# -*- coding: utf-8 -*-
"""
整年批处理：按月/季/年计算阈值(支持 daily / monthly_sum) → 逐日比较 → 新疆裁剪 → 仅输出汇总次数图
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
BASE_DIR    = r"E:\Pythondatadorenew\EveryTrying\1981T"
AFTER_DIR   = os.path.join(BASE_DIR, "After")     # Month01..Month12 在这里
OUTPUT_DIR  = os.path.join(BASE_DIR, "ending")    # 统一输出到这里
XJ_SHP      = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"

PERCENTILE  = 90                 # 0~100，改成50就是 P50
THRESH_MODE = "daily"            # "daily"(推荐) 或 "monthly_sum"
HIST_BINS   = 4096               # daily 模式下直方图精度
SAVE_MONTHLY_THRESHOLD_TXT = True
# =====================================================

SEASONS = {
    "Spring": [3, 4, 5],         # 春
    "Summer": [6, 7, 8],         # 夏
    "Autumn": [9, 10, 11],       # 秋
    "Winter": [12, 1, 2],        # 冬（跨年；此处用当前年1-2月+当前年12月）
}


# --------- 公共工具 ---------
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
        m = (arr != nodata) if nodata is not None else np.ones_like(arr, dtype=bool)
        v = arr[m]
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

# --------- 阈值计算（两种模式）---------
def compute_threshold_daily(tif_paths, inside_mask, percentile):
    vmin, vmax = None, None
    for fp in tif_paths:
        with rasterio.open(fp) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a = np.where(a == src.nodata, np.nan, a)
            a = np.where(inside_mask, a, np.nan)
            if np.any(~np.isnan(a)):
                amin = np.nanmin(a); amax = np.nanmax(a)
                vmin = amin if vmin is None else min(vmin, amin)
                vmax = amax if vmax is None else max(vmax, amax)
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
    # 对选定时段（若为月则是当月）逐像元求和，再在新疆范围内对“和”的集合取分位数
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
    if mode == "daily":
        return compute_threshold_daily(tif_paths, inside_mask, percentile)
    elif mode == "monthly_sum":
        return compute_threshold_period_sum(tif_paths, inside_mask, percentile)
    else:
        raise ValueError("THRESH_MODE 只能为 'daily' 或 'monthly_sum'")

# --------- 根据阈值累计次数（不保存逐日）---------
def accumulate_count(tif_paths, geoms, nodata_uint16):
    monthly_sum = None
    out_transform = None
    out_crs = None
    valid_mask_clip = None

    for i, fp in enumerate(tif_paths):
        with rasterio.open(fp) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a = np.where(a == src.nodata, np.nan, a)
            # 先不裁剪，直接二值化（阈值由外层调用者在闭包里设置）
            bin_full = current_bin_func(a)  # 由外层定义：np.where(np.isnan(a),0,(a>thr).astype(np.uint8))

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

    # 区域外设为 nodata_uint16
    if monthly_sum is None:
        raise ValueError("给定时段内没有可用影像。")
    monthly_sum[~valid_mask_clip] = nodata_uint16
    return monthly_sum, out_crs, out_transform

# ===================== 主流程 =====================
def process_year(after_dir, output_dir, shp_path, percentile=90, mode="daily"):
    os.makedirs(output_dir, exist_ok=True)
    percentile = _validate_percentile(percentile)

    any_tif = find_any_tif(after_dir)
    if not any_tif:
        raise FileNotFoundError(f"在 {after_dir} 未找到任何 .tif")
    inside_mask, geoms, crs0, _ = build_inside_mask_and_geoms(any_tif, shp_path)

    # ---------- 每月 ----------
    nodata_u16 = np.uint16(65535)
    for m in range(1, 13):
        tif_list = list_month_tifs(after_dir, m)
        if not tif_list:
            print(f"[跳过] Month{m:02d} 没有tif")
            continue

        # 阈值（针对该月）
        thr = compute_threshold(tif_list, inside_mask, percentile, mode)
        if SAVE_MONTHLY_THRESHOLD_TXT:
            with open(os.path.join(output_dir, f"Month{m:02d}_threshold_{mode}_P{int(percentile)}.txt"), "w", encoding="utf-8") as fw:
                fw.write(f"Mode={mode}\nP{int(percentile)} threshold = {thr}\n")

        # 计数函数闭包
        global current_bin_func
        current_bin_func = lambda a, t=thr: np.where(np.isnan(a), 0, (a > t).astype(np.uint8))

        # 累计次数并保存
        sum_arr, out_crs, out_transform = accumulate_count(tif_list, geoms, nodata_u16)
        out_month = os.path.join(output_dir, f"Month{m:02d}_count_gtP{int(percentile)}_{mode}_clip.tif")
        write_with_stats(out_month, sum_arr.astype(np.uint16), out_crs, out_transform,
                         dtype="uint16", nodata=nodata_u16)
        print(f"[完成] 月份 M{m:02d} → {out_month}")

    # ---------- 全年 ----------
    all_tifs = []
    for m in range(1, 13):
        all_tifs += list_month_tifs(after_dir, m)
    if all_tifs:
        thr_y = compute_threshold(all_tifs, inside_mask, percentile, mode)
        with open(os.path.join(output_dir, f"Year_threshold_{mode}_P{int(percentile)}.txt"), "w", encoding="utf-8") as fw:
            fw.write(f"Mode={mode}\nP{int(percentile)} threshold = {thr_y}\n")
        current_bin_func = lambda a, t=thr_y: np.where(np.isnan(a), 0, (a > t).astype(np.uint8))
        sum_y, out_crs, out_transform = accumulate_count(all_tifs, geoms, nodata_u16)
        out_year = os.path.join(output_dir, f"Year_count_gtP{int(percentile)}_{mode}_clip.tif")
        write_with_stats(out_year, sum_y.astype(np.uint16), out_crs, out_transform,
                         dtype="uint16", nodata=nodata_u16)
        print(f"[完成] 全年 → {out_year}")

    # ---------- 四季 ----------
    for sname, months in SEASONS.items():
        tif_list = []
        for m in months:
            tif_list += list_month_tifs(after_dir, m)
        if not tif_list:
            print(f"[跳过] 季节 {sname} 没有tif")
            continue

        thr_s = compute_threshold(tif_list, inside_mask, percentile, mode)
        with open(os.path.join(output_dir, f"Season_{sname}_threshold_{mode}_P{int(percentile)}.txt"),
                  "w", encoding="utf-8") as fw:
            fw.write(f"Mode={mode}\nP{int(percentile)} threshold = {thr_s}\n")

        current_bin_func = lambda a, t=thr_s: np.where(np.isnan(a), 0, (a > t).astype(np.uint8))
        sum_s, out_crs, out_transform = accumulate_count(tif_list, geoms, nodata_u16)
        out_season = os.path.join(output_dir, f"Season_{sname}_count_gtP{int(percentile)}_{mode}_clip.tif")
        write_with_stats(out_season, sum_s.astype(np.uint16), out_crs, out_transform,
                         dtype="uint16", nodata=nodata_u16)
        print(f"[完成] 季节 {sname} → {out_season}")


if __name__ == "__main__":
    process_year(AFTER_DIR, OUTPUT_DIR, XJ_SHP,
                 percentile=PERCENTILE, mode=THRESH_MODE)
