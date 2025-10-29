# -*- coding: utf-8 -*-
"""
复合事件（暖湿：温度条件 ∧ 降雨条件）
1981–2020 年批处理：
  1) 各自按月/季/年计算阈值（温度与降雨分别使用各自的 inside_mask）
  2) 复合判断时将降雨重采样到温度参考网格，再与温度进行 AND 组合
  3) 仅输出汇总次数图（月/季/年），并在 AllYears 输出多年汇总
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
from rasterio.warp import reproject, Resampling

# =============== 配置区（便于后续修改） ===============
TEMP_ROOT   = r"E:\Pythondatadorenew\1980-2020T"
RAIN_ROOT   = r"E:\Pythondatadorenew\1980-2020R"
OUTPUT_ROOT = r"E:\Pythondatadorenew\EndingForWD"  # 注意路径中不要有空格；若有，修正为正确路径
OUTPUT_ROOT = r"E:\Pythondatadorenew\EndingForWD"   # ← 上一行若误，请以此行为准
XJ_SHP      = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"

YEAR_START  = 1981
YEAR_END    = 2020

# 百分位 & 模式（可以分别设置）
PERCENTILE_TEMP = 90           # 0~100
PERCENTILE_RAIN = 10           # 0~100
THRESH_MODE_TEMP = "daily"     # "daily" 或 "monthly_sum"
THRESH_MODE_RAIN = "daily"     # "daily" 或 "monthly_sum"

# 比较符：">", ">=", "<", "<="
TEMP_OPERATOR = ">"
RAIN_OPERATOR = "<"

# 重采样方法（复合判断时把降雨对齐到温度网格）：'nearest' / 'bilinear' / 'cubic'
RESAMPLE_METHOD = "bilinear"

HIST_BINS   = 4096             # daily 模式直方图精度
SAVE_MONTHLY_THRESHOLD_TXT = True
# =====================================================

SEASONS = {
    "Spring": [3, 4, 5],
    "Summer": [6, 7, 8],
    "Autumn": [9, 10, 11],
    "Winter": [12, 1, 2],  # 同一年内 12/1/2
}

# ------------------ 小工具 ------------------
def _validate_percentile(p):
    if not (0 <= p <= 100):
        raise ValueError(f"百分位必须在 0~100，你给的是 {p}")
    return float(p)

def _op_to_tag(op):
    return {">":"gt", ">=":"ge", "<":"lt", "<=":"le"}[op]

def _make_comparator(op):
    if op == ">":  return lambda a, t: a >  t
    if op == ">=": return lambda a, t: a >= t
    if op == "<":  return lambda a, t: a <  t
    if op == "<=": return lambda a, t: a <= t
    raise ValueError("比较符只能是 '>', '>=', '<', '<='")

def _rs_method(name):
    return {"nearest": Resampling.nearest,
            "bilinear": Resampling.bilinear,
            "cubic": Resampling.cubic}[name]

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

def list_month_tifs(year_dir, month_num):
    mdir = os.path.join(year_dir, "After", f"Month{month_num:02d}")
    return sorted(glob.glob(os.path.join(mdir, "*.tif")) + glob.glob(os.path.join(mdir, "*.tiff")))

def find_any_tif(year_dir):
    for m in range(1, 13):
        tifs = list_month_tifs(year_dir, m)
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

# ------------------ 阈值计算（各自用各自的 mask） ------------------
def compute_threshold_daily(tif_paths, inside_mask, percentile):
    vmin, vmax = None, None
    for fp in tif_paths:
        with rasterio.open(fp) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a = np.where(a == src.nodata, np.nan, a)
            a = np.where(inside_mask, a, np.nan)
            if np.any(~np.isnan(a)):
                amin, amax = np.nanmin(a), np.nanmax(a)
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
    percentile = _validate_percentile(percentile)
    if mode == "daily":
        return compute_threshold_daily(tif_paths, inside_mask, percentile)
    elif mode == "monthly_sum":
        return compute_threshold_period_sum(tif_paths, inside_mask, percentile)
    else:
        raise ValueError("THRESH_MODE 只能为 'daily' 或 'monthly_sum'")

# ------------------ 复合（对齐到温度参考网格） ------------------
def reproject_to_ref(src_arr, src_transform, src_crs, dst_shape, dst_transform, dst_crs, resampling):
    """将 src_arr 重投影/重采样到参考网格，保留 NaN"""
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=src_arr,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=resampling
    )
    return dst

def accumulate_month_compound_aligned(tif_temp_list, tif_rain_list, geoms_T,
                                      ref_transform_T, ref_crs_T, ref_shape_T,
                                      thr_T, thr_R, comp_T, comp_R, resampling):
    """将降雨重采样到温度参考网格；必要时温度也重采样到参考网格；做 AND 并裁剪"""
    n = min(len(tif_temp_list), len(tif_rain_list))
    if len(tif_temp_list) != len(tif_rain_list):
        print(f"[警告] 温度与降雨天数不一致：T={len(tif_temp_list)}, R={len(tif_rain_list)}，按最小 {n} 对齐。")

    monthly_sum = None
    out_transform = ref_transform_T
    out_crs = ref_crs_T
    valid_mask_clip = None
    nodata_u8 = np.uint8(255)
    nodata_u16 = np.uint16(65535)

    H, W = ref_shape_T

    for i in range(n):
        t_fp = tif_temp_list[i]
        r_fp = tif_rain_list[i]
        with rasterio.open(t_fp) as tsrc, rasterio.open(r_fp) as rsrc:
            # 读取并转 float32 + NaN 处理
            at = tsrc.read(1).astype(np.float32)
            if tsrc.nodata is not None:
                at = np.where(at == tsrc.nodata, np.nan, at)
            ar = rsrc.read(1).astype(np.float32)
            if rsrc.nodata is not None:
                ar = np.where(ar == rsrc.nodata, np.nan, ar)

            # 将温度/降雨都对齐到参考温度网格（温度若本就是参考网格，则相当于拷贝）
            at_ref = reproject_to_ref(
                at, tsrc.transform, tsrc.crs,
                (H, W), ref_transform_T, ref_crs_T,
                _rs_method(RESAMPLE_METHOD)
            )
            ar_ref = reproject_to_ref(
                ar, rsrc.transform, rsrc.crs,
                (H, W), ref_transform_T, ref_crs_T,
                _rs_method(RESAMPLE_METHOD)
            )

            bt = np.where(np.isnan(at_ref), 0, comp_T(at_ref, thr_T)).astype(np.uint8)
            br = np.where(np.isnan(ar_ref), 0, comp_R(ar_ref, thr_R)).astype(np.uint8)
            bfull = (bt & br).astype(np.uint8)

            # 写入内存 Dataset 后按新疆裁剪（参考温度网格）
            profile_bin = tsrc.profile.copy()
            profile_bin.update(dtype="uint8", count=1, nodata=nodata_u8,
                               height=H, width=W, transform=ref_transform_T, crs=ref_crs_T)
            with MemoryFile() as memfile:
                with memfile.open(**profile_bin) as mem:
                    mem.write(bfull, 1)
                    clipped, _ = mask(mem, geoms_T, crop=True, filled=True, nodata=int(nodata_u8))
            bclip = clipped[0].astype(np.uint8)

            if monthly_sum is None:
                monthly_sum = np.zeros_like(bclip, dtype=np.uint16)
                valid_mask_clip = (bclip != nodata_u8)

            monthly_sum += np.where(bclip == nodata_u8, 0, bclip).astype(np.uint16)

    monthly_sum[~valid_mask_clip] = nodata_u16
    return monthly_sum, out_crs, out_transform

# ------------------ 主流程 ------------------
def process_compound_years():
    comp_T = _make_comparator(TEMP_OPERATOR)
    comp_R = _make_comparator(RAIN_OPERATOR)
    tag = f"T{_op_to_tag(TEMP_OPERATOR)}P{int(PERCENTILE_TEMP)}_" \
          f"R{_op_to_tag(RAIN_OPERATOR)}P{int(PERCENTILE_RAIN)}_" \
          f"{THRESH_MODE_TEMP[:1]}{THRESH_MODE_RAIN[:1]}"

    # 多年累计
    agg_month = {m: None for m in range(1, 13)}
    agg_season = {sn: None for sn in SEASONS.keys()}
    agg_year_total = None
    agg_crs = None
    agg_transform = None
    nodata_u16 = np.uint16(65535)

    for y in range(YEAR_START, YEAR_END + 1):
        t_year = os.path.join(TEMP_ROOT, str(y))
        r_year = os.path.join(RAIN_ROOT, str(y))
        if not (os.path.isdir(t_year) and os.path.isdir(r_year)):
            print(f"[{y}] 温度或降雨年份目录不存在，跳过。")
            continue

        # 各自 inside_mask（关键修复点）
        t_any = find_any_tif(t_year)
        r_any = find_any_tif(r_year)
        if not t_any or not r_any:
            print(f"[{y}] 当年无温度或降雨tif，跳过。")
            continue
        inside_T, geoms_T, crs_T, transform_T = build_inside_mask_and_geoms(t_any, XJ_SHP)
        inside_R, _,     _,     _           = build_inside_mask_and_geoms(r_any, XJ_SHP)

        # 温度参考网格（用于最终复合的对齐）
        with rasterio.open(t_any) as ref:
            ref_H, ref_W = ref.height, ref.width
            ref_transform = ref.transform
            ref_crs = ref.crs
        ref_shape = (ref_H, ref_W)

        out_year_dir = os.path.join(OUTPUT_ROOT, str(y))
        os.makedirs(out_year_dir, exist_ok=True)

        # —— 每月 ——
        month_counts = {}
        for m in range(1, 13):
            t_list = list_month_tifs(t_year, m)
            r_list = list_month_tifs(r_year, m)
            if not t_list or not r_list:
                print(f"[{y}] Month{m:02d} 无温度或降雨数据，跳过。")
                continue

            thr_T = compute_threshold(t_list, inside_T, PERCENTILE_TEMP, THRESH_MODE_TEMP)
            thr_R = compute_threshold(r_list, inside_R, PERCENTILE_RAIN, THRESH_MODE_RAIN)
            if SAVE_MONTHLY_THRESHOLD_TXT:
                with open(os.path.join(out_year_dir, f"Month{m:02d}_thresholds_{tag}.txt"),
                          "w", encoding="utf-8") as fw:
                    fw.write(f"Temp: mode={THRESH_MODE_TEMP}, P{int(PERCENTILE_TEMP)}={thr_T}, op={TEMP_OPERATOR}\n")
                    fw.write(f"Rain: mode={THRESH_MODE_RAIN}, P{int(PERCENTILE_RAIN)}={thr_R}, op={RAIN_OPERATOR}\n")

            sum_m, out_crs, out_transform = accumulate_month_compound_aligned(
                t_list, r_list, geoms_T,
                ref_transform, ref_crs, ref_shape,
                thr_T, thr_R, comp_T, comp_R, RESAMPLE_METHOD
            )
            out_month = os.path.join(out_year_dir, f"Month{m:02d}_compound_{tag}_clip.tif")
            write_with_stats(out_month, sum_m.astype(np.uint16), out_crs, out_transform,
                             dtype="uint16", nodata=nodata_u16)
            month_counts[m] = (sum_m, out_crs, out_transform)
            print(f"[{y}] 完成 Month{m:02d} → {out_month}")

            # 多年月累计
            if agg_month[m] is None:
                agg_month[m] = sum_m.copy()
            else:
                if agg_month[m].shape != sum_m.shape:
                    raise ValueError(f"AllYears 月 {m:02d} 栅格尺寸不一致。")
                agg_month[m] = np.where(sum_m == nodata_u16, agg_month[m],
                                        np.where(agg_month[m]==nodata_u16, 0, agg_month[m]) + sum_m)

            if agg_crs is None:
                agg_crs, agg_transform = out_crs, out_transform

        # —— 全年 ——（12个月相加）
        if month_counts:
            months_sorted = sorted(month_counts.keys())
            year_sum = None
            for m in months_sorted:
                arr = month_counts[m][0]
                if year_sum is None:
                    year_sum = np.where(arr == nodata_u16, 0, arr).astype(np.uint32)
                else:
                    year_sum += np.where(arr == nodata_u16, 0, arr).astype(np.uint32)
            year_sum = year_sum.astype(np.uint16)
            mask_valid = (months_sorted and (month_counts[months_sorted[0]][0] != nodata_u16))
            if mask_valid is not None:
                year_sum[~mask_valid] = nodata_u16

            out_year = os.path.join(out_year_dir, f"Year_compound_{tag}_clip.tif")
            write_with_stats(out_year, year_sum.astype(np.uint16), agg_crs, agg_transform,
                             dtype="uint16", nodata=nodata_u16)
            print(f"[{y}] 完成年汇总 → {out_year}")

            if agg_year_total is None:
                agg_year_total = year_sum.astype(np.uint32)
            else:
                agg_year_total += np.where(year_sum == nodata_u16, 0, year_sum).astype(np.uint32)

        # —— 四季 ——（当年 3-5 / 6-8 / 9-11 / 12,1,2）
        for sname, months in SEASONS.items():
            t_files, r_files = [], []
            for m in months:
                t_files += list_month_tifs(t_year, m)
                r_files += list_month_tifs(r_year, m)
            if not t_files or not r_files:
                print(f"[{y}] Season {sname} 无温度或降雨数据，跳过。")
                continue

            thr_Ts = compute_threshold(t_files, inside_T, PERCENTILE_TEMP, THRESH_MODE_TEMP)
            thr_Rs = compute_threshold(r_files, inside_R, PERCENTILE_RAIN, THRESH_MODE_RAIN)

            sum_s, out_crs, out_transform = accumulate_month_compound_aligned(
                t_files, r_files, geoms_T,
                ref_transform, ref_crs, ref_shape,
                thr_Ts, thr_Rs, comp_T, comp_R, RESAMPLE_METHOD
            )
            out_season = os.path.join(out_year_dir, f"Season_{sname}_compound_{tag}_clip.tif")
            write_with_stats(out_season, sum_s.astype(np.uint16), out_crs, out_transform,
                             dtype="uint16", nodata=nodata_u16)
            print(f"[{y}] 完成季节 {sname} → {out_season}")

            if agg_season[sname] is None:
                agg_season[sname] = sum_s.copy()
            else:
                agg_season[sname] += np.where(sum_s == nodata_u16, 0, sum_s).astype(np.uint16)

    # ============ AllYears 汇总 ============
    all_dir = os.path.join(OUTPUT_ROOT, "AllYears")
    os.makedirs(all_dir, exist_ok=True)

    for m, arr in agg_month.items():
        if arr is None:
            continue
        outp = os.path.join(all_dir, f"AllYears_Month{m:02d}_compound_{tag}_clip.tif")
        write_with_stats(outp, arr.astype(np.uint16), agg_crs, agg_transform,
                         dtype="uint16", nodata=np.uint16(65535))
        print(f"[AllYears] 月 {m:02d} → {outp}")

    for sname, arr in agg_season.items():
        if arr is None:
            continue
        outp = os.path.join(all_dir, f"AllYears_Season_{sname}_compound_{tag}_clip.tif")
        write_with_stats(outp, arr.astype(np.uint16), agg_crs, agg_transform,
                         dtype="uint16", nodata=np.uint16(65535))
        print(f"[AllYears] 季 {sname} → {outp}")

    if agg_year_total is not None:
        outp = os.path.join(all_dir, f"AllYears_Year_compound_{tag}_clip.tif")
        write_with_stats(outp, agg_year_total.astype(np.uint16), agg_crs, agg_transform,
                         dtype="uint16", nodata=np.uint16(65535))
        print(f"[AllYears] 全年 → {outp}")


if __name__ == "__main__":
    process_compound_years()
