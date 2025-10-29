# -*- coding: utf-8 -*-
"""
按月计算阈值(支持 daily / monthly_sum 两种模式) → 逐日0/1 → 按新疆边界裁剪 → 输出每日与月次数图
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

# ===================== 用户可改参数 =====================
INPUT_DIR   = r"E:\Pythondatadorenew\EveryTrying\TMonth01"
OUTPUT_DIR  = os.path.join(INPUT_DIR, "After")
XJ_SHP      = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"

PERCENTILE  = 90             # ← 在这里改（0~100），改成50就是P50
THRESH_MODE = "daily"        # "daily"（推荐）或 "monthly_sum"
HIST_BINS   = 4096           # daily 模式下分位数直方图精度
# =======================================================


def _validate_percentile(p):
    if not (0 <= p <= 100):
        raise ValueError(f"PERCENTILE 必须在0~100之间，你给的是 {p}")
    return float(p)


def write_with_stats(out_path, arr, crs, transform, dtype, nodata):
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
        # 写统计（排除 nodata）
        if nodata is not None:
            m = arr != nodata
        else:
            m = np.ones_like(arr, dtype=bool)
        v = arr[m]
        if v.size:
            dst.update_tags(1,
                STATISTICS_MINIMUM=str(float(v.min())),
                STATISTICS_MAXIMUM=str(float(v.max())),
                STATISTICS_MEAN=str(float(v.mean())),
                STATISTICS_STDDEV=str(float(v.std()))
            )


def compute_threshold_daily(tif_paths, inside_mask, percentile):
    """按‘每日值’的全月全区分布求 P 分位数（两遍扫描：范围→直方图）"""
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
    cumsum = np.cumsum(hist)
    idx = int(np.searchsorted(cumsum, target))
    idx = np.clip(idx, 0, bins - 1)
    thr = float(edges[idx])
    return thr


def compute_threshold_monthly_sum(tif_paths, inside_mask, percentile):
    """对‘逐像元月累计’在新疆范围内的分布取 P 分位数"""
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
                s[ok] += a[ok]
                c[ok] += 1

    s[c == 0] = np.nan
    vals = s[inside_mask & ~np.isnan(s)]
    if vals.size == 0:
        raise ValueError("月累计为空，无法计算 monthly_sum 阈值。")
    return float(np.nanpercentile(vals, percentile))


def process_month(input_dir, output_dir, shp_path,
                  percentile=90, mode="daily"):
    os.makedirs(output_dir, exist_ok=True)
    percentile = _validate_percentile(percentile)

    # 收集当月 tif
    tifs = sorted(glob.glob(os.path.join(input_dir, "*.tif")) +
                  glob.glob(os.path.join(input_dir, "*.tiff")))
    if not tifs:
        raise FileNotFoundError(f"在 {input_dir} 未找到 .tif 文件")

    # 参考栅格
    with rasterio.open(tifs[0]) as src0:
        height, width = src0.height, src0.width
        transform0 = src0.transform
        crs0 = src0.crs

    # 新疆边界（重投影到栅格坐标系）
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        raise ValueError("新疆 shp 缺少 CRS 定义，请设置与栅格一致。")
    if gdf.crs != crs0:
        gdf = gdf.to_crs(crs0)
    geoms = [mapping(geom) for geom in gdf.geometry if geom is not None]
    if not geoms:
        raise ValueError("新疆 shp 未读取到有效几何")

    # 在参考栅格上做“新疆内”掩膜（True=在新疆内）
    inside_mask = geometry_mask(
        geoms, out_shape=(height, width), transform=transform0, invert=True
    )

    # ---------- 求阈值 ----------
    if mode == "daily":
        threshold = compute_threshold_daily(tifs, inside_mask, percentile)
    elif mode == "monthly_sum":
        threshold = compute_threshold_monthly_sum(tifs, inside_mask, percentile)
    else:
        raise ValueError("THRESH_MODE 只能为 'daily' 或 'monthly_sum'")

    month_name = os.path.basename(os.path.normpath(input_dir))
    thr_txt = os.path.join(output_dir, f"{month_name}_threshold_{mode}_P{int(percentile)}.txt")
    with open(thr_txt, "w", encoding="utf-8") as fw:
        fw.write(f"Mode={mode}\nP{int(percentile)} threshold = {threshold}\n")
    print(f"[{mode}] P{int(percentile)} 阈值 = {threshold}")

    # ---------- 逐日二值 → 裁剪 → 保存；并做月叠加 ----------
    monthly_sum = None
    out_transform = None
    out_crs = crs0
    nodata_daily = np.uint8(255)     # 每日二值 NoData（避免与0/1冲突）
    nodata_month = np.uint16(65535)  # 月次数 NoData（避免与0..天数冲突）
    valid_mask_clip = None

    for fp in tifs:
        base = os.path.splitext(os.path.basename(fp))[0]
        with rasterio.open(fp) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a = np.where(a == src.nodata, np.nan, a)

            # 与阈值比较（NaN 当作 0）
            bin_full = np.where(np.isnan(a), 0, (a > threshold).astype(np.uint8))

            # 裁剪（裁剪外填 nodata_daily）
            profile_bin = src.profile.copy()
            profile_bin.update(dtype="uint8", count=1, nodata=nodata_daily)
            with MemoryFile() as memfile:
                with memfile.open(**profile_bin) as mem:
                    mem.write(bin_full, 1)
                    clipped, out_transform_tmp = mask(
                        mem, geoms, crop=True, filled=True, nodata=int(nodata_daily)
                    )
            bin_clip = clipped[0].astype(np.uint8)

            if monthly_sum is None:
                monthly_sum = np.zeros_like(bin_clip, dtype=np.uint16)
                out_transform = out_transform_tmp
                valid_mask_clip = (bin_clip != nodata_daily)

            # 叠加次数（nodata 不计）
            monthly_sum += np.where(bin_clip == nodata_daily, 0, bin_clip).astype(np.uint16)

            # 保存每日
            out_daily = os.path.join(
                output_dir, f"{base}_gtP{int(percentile)}_{mode}_bin_clip.tif"
            )
            write_with_stats(out_daily, bin_clip, out_crs, out_transform,
                             dtype="uint8", nodata=nodata_daily)

    # 月次数：区域外设 nodata
    monthly_sum = monthly_sum.astype(np.uint16)
    if valid_mask_clip is not None:
        monthly_sum[~valid_mask_clip] = nodata_month

    out_month = os.path.join(
        output_dir, f"{month_name}_count_gtP{int(percentile)}_{mode}_clip.tif"
    )
    write_with_stats(out_month, monthly_sum, out_crs, out_transform,
                     dtype="uint16", nodata=nodata_month)

    print("完成：")
    print(f"  阈值记录 → {thr_txt}")
    print(f"  每日二值 → {output_dir}\\*_gtP{int(percentile)}_{mode}_bin_clip.tif")
    print(f"  月次数图 → {out_month}")
    print("提示：在 GIS 里将渲染重采样设为“最近邻”，更容易看到像元块状。")


if __name__ == "__main__":
    process_month(INPUT_DIR, OUTPUT_DIR, XJ_SHP,
                  percentile=PERCENTILE, mode=THRESH_MODE)
