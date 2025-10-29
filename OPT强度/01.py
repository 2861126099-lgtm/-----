# -*- coding: utf-8 -*-
"""
复合事件（T 条件 ∧ R 条件）— 在原 OPT 判别基础上，增加“统一尾部概率稀有性/严重度等级”
=================================================================================
本脚本在你现有流程（每日判别→按月/季/年计数）不变的前提下，新增：
  1) 严重度（稀有性）等级：采用 3 档概率阈值（默认上尾：98%、99%、99.5%；下尾：2%、1%、0.5%）
  2) 每月/季/年/多年：输出 SeverityMax（该期达到的最高等级 0/1/2/3）
  3) 等级覆盖度 Coverage（≥1 / ≥2 / ≥3 级面积占有效区的比例），可选按自然区划分区汇总
  4) 同时保持原有“compound 次数图（TotDur 同义）”输出
  5) 附带：从 Coverage CSV 直接画柱状图的函数（matplotlib）

说明：
  - 为保持计算经济，本脚本的严重度分位阈值使用“当年当月 新疆域内 的全域分布”的统一阈值，
    即满足“统一尾部概率”的可比要求；（像元自适应分位会非常重，此处采用统一域阈值）
  - 复合事件的等级合成采用“保守合成”：level_comp = min(level_T, level_R)
  - 若希望改为“任一因子拉高”（max 合成），将 COMBINE_MODE 改为 "max" 即可。

依赖：numpy, rasterio, geopandas, shapely, matplotlib
pip install numpy rasterio geopandas shapely matplotlib

你可以像原脚本一样按事件类型逐次运行（EVENT_MODE = "WW" / "WD" / "CW" / "CD"）。
"""

import os
import glob
import csv
import numpy as np
import geopandas as gpd
import rasterio
from shapely.geometry import mapping
from rasterio.mask import mask
from rasterio.features import geometry_mask, rasterize
from rasterio.io import MemoryFile
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt

# ========================= 配置区 =========================
TEMP_ROOT   = r"E:\Pythondatadorenew\1980-2020T"
RAIN_ROOT   = r"E:\Pythondatadorenew\1980-2020R"
OUTPUT_ROOT_BASE = r"E:\Pythondatadorenew\OPT\SEVERITY-WW"
XJ_SHP      = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"

# 可选：自然区划分区矢量（若提供，将输出分区 Coverage；为空则只做全域）
ZONES_SHP   = r""  # 例：r"E:\...\公路自然区划_二级区划.shp"；不填则只算全域
ZONES_ID_FIELD = None  # 若 shp 有区划字段名（如 "ZoneID"/"Level2"），填写以使用；否则自动 1..N 编号

YEAR_START  = 1981
YEAR_END    = 2020

# 事件模式："WW"/"WD"/"CW"/"CD"；若设为 None 则使用手动比较符 TEMP_OPERATOR/RAIN_OPERATOR
EVENT_MODE  = "WW"
TEMP_OPERATOR = ">"   # 仅当 EVENT_MODE 为 None 时生效
RAIN_OPERATOR = ">"   # 仅当 EVENT_MODE 为 None 时生效

# OPT 目标发生率（用于月/季阈值搜索；事件 0/1 判别仍基于 OPT）
OPT_P_TARGET = 0.01  # 1%
OPT_PERC_HIGH = 100.0
OPT_PERC_LOW  = 80.0
OPT_PERC_STEP = 1.0
OPT_LOWTAIL_MAX = 20.0
OPT_BINS_T = 512
OPT_BINS_R = 512

# 严重度等级的“统一尾部概率”（上尾/下尾分别取反）
SEVERITY_UPPER_P = [98.0, 99.0, 99.5]   # 较强/强/极强（暖/湿用）
SEVERITY_LOWER_P = [2.0, 1.0, 0.5]      # 较强/强/极强（冷/干用）

# 复合等级的合成方式："min" 保守（推荐）；或 "max" 更激进
COMBINE_MODE = "min"

# 重采样方法（把降雨重采样到温度参考网格）
RESAMPLE_METHOD = "bilinear"

# 季节定义
SEASONS = {
    "Spring": [3, 4, 5],
    "Summer": [6, 7, 8],
    "Autumn": [9, 10, 11],
    "Winter": [12, 1, 2],
}

# ====================== 小工具函数 =======================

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

def _make_percentile_grid(op, high=OPT_PERC_HIGH, low=OPT_PERC_LOW, step=OPT_PERC_STEP, lowtail_max=OPT_LOWTAIL_MAX):
    if op in (">", ">="):
        return np.arange(high, low - 1e-9, -step, dtype=np.float64)
    else:
        return np.arange(0.0, lowtail_max + 1e-9, step, dtype=np.float64)

def list_month_tifs(year_dir, month_num):
    mdir = os.path.join(year_dir, "After", f"Month{month_num:02d}")
    return sorted(glob.glob(os.path.join(mdir, "*.tif")) + glob.glob(os.path.join(mdir, "*.tiff")))

def find_any_tif(year_dir):
    for m in range(1, 13):
        tifs = list_month_tifs(year_dir, m)
        if tifs:
            return tifs[0]
    return None

def write_with_stats(out_path, arr, crs, transform, dtype="uint16", nodata=None):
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
        if nodata is not None:
            m = (arr != nodata)
        else:
            m = np.isfinite(arr)
        v = arr[m]
        if v.size:
            dst.update_tags(1,
                STATISTICS_MINIMUM=str(float(np.nanmin(v))),
                STATISTICS_MAXIMUM=str(float(np.nanmax(v))),
                STATISTICS_MEAN=str(float(np.nanmean(v))),
                STATISTICS_STDDEV=str(float(np.nanstd(v)))
            )

def build_inside_mask_and_geoms(any_tif_path, shp_path):
    with rasterio.open(any_tif_path) as src:
        h, w = src.height, src.width
        transform = src.transform
        crs = src.crs
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        raise ValueError("新疆 shp 缺少 CRS 定义。")
    if crs and gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    geoms = [mapping(geom) for geom in gdf.geometry if geom is not None]
    if not geoms:
        raise ValueError("新疆 shp 未读取到有效几何。")
    inside_mask = geometry_mask(geoms, out_shape=(h, w), transform=transform, invert=True)
    return inside_mask, geoms, crs, transform

def reproject_to_ref(src_arr, src_transform, src_crs, dst_shape, dst_transform, dst_crs, resampling):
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

# =================== OPT：两轮遍历 + 动态规划 ===================

def _first_pass_minmax(t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape):
    H, W = ref_shape
    tmin = tmax = None
    rmin = rmax = None
    n = min(len(t_list), len(r_list))
    for i in range(n):
        with rasterio.open(t_list[i]) as tsrc, rasterio.open(r_list[i]) as rsrc:
            at = tsrc.read(1).astype(np.float32)
            if tsrc.nodata is not None:
                at = np.where(at == tsrc.nodata, np.nan, at)
            ar = rsrc.read(1).astype(np.float32)
            if rsrc.nodata is not None:
                ar = np.where(ar == rsrc.nodata, np.nan, ar)

            at_ref = reproject_to_ref(at, tsrc.transform, tsrc.crs, (H, W), ref_transform, ref_crs, _rs_method(RESAMPLE_METHOD))
            ar_ref = reproject_to_ref(ar, rsrc.transform, rsrc.crs, (H, W), ref_transform, ref_crs, _rs_method(RESAMPLE_METHOD))

            ok = inside_T & ~np.isnan(at_ref) & ~np.isnan(ar_ref)
            if not np.any(ok):
                continue
            tv = at_ref[ok]; rv = ar_ref[ok]
            tmin_i, tmax_i = float(np.min(tv)), float(np.max(tv))
            rmin_i, rmax_i = float(np.min(rv)), float(np.max(rv))
            tmin = tmin_i if tmin is None else min(tmin, tmin_i)
            tmax = tmax_i if tmax is None else max(tmax, tmax_i)
            rmin = rmin_i if rmin is None else min(rmin, rmin_i)
            rmax = rmax_i if rmax is None else max(rmax, rmax_i)
    if (tmin is None) or (rmin is None):
        raise ValueError("没有有效的 T/R 数据用于 OPT 阈值搜索。")
    if tmin == tmax: tmax = tmin + 1e-6
    if rmin == rmax: rmax = rmin + 1e-6
    return (tmin, tmax), (rmin, rmax)

def _build_hist2d(t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape, t_edges, r_edges):
    H, W = ref_shape
    hist2d = np.zeros((len(t_edges)-1, len(r_edges)-1), dtype=np.int64)
    n = min(len(t_list), len(r_list))
    total = 0
    for i in range(n):
        with rasterio.open(t_list[i]) as tsrc, rasterio.open(r_list[i]) as rsrc:
            at = tsrc.read(1).astype(np.float32)
            if tsrc.nodata is not None:
                at = np.where(at == tsrc.nodata, np.nan, at)
            ar = rsrc.read(1).astype(np.float32)
            if rsrc.nodata is not None:
                ar = np.where(ar == rsrc.nodata, np.nan, ar)

            at_ref = reproject_to_ref(at, tsrc.transform, tsrc.crs, (H, W), ref_transform, ref_crs, _rs_method(RESAMPLE_METHOD))
            ar_ref = reproject_to_ref(ar, rsrc.transform, rsrc.crs, (H, W), ref_transform, ref_crs, _rs_method(RESAMPLE_METHOD))

            ok = inside_T & ~np.isnan(at_ref) & ~np.isnan(ar_ref)
            if not np.any(ok):
                continue
            tv = at_ref[ok]; rv = ar_ref[ok]
            H2, _, _ = np.histogram2d(tv, rv, bins=[t_edges, r_edges])
            hist2d += H2.astype(np.int64)
            total   += tv.size
    if total == 0:
        raise ValueError("OPT 阈值搜索构建 2D 直方图失败：有效样本为 0。")
    return hist2d, total

def _percentile_indices_from_hist1d(hist_counts, total_count, perc_list):
    csum = np.cumsum(hist_counts)
    idxs = []
    for p in perc_list:
        target = total_count * (p / 100.0)
        idx = int(np.searchsorted(csum, target, side="left"))
        if idx >= len(hist_counts):
            idx = len(hist_counts) - 1
        idxs.append(idx)
    return np.array(idxs, dtype=np.int64)

def _cum2d_by_ops(hist2d, opT, opR):
    A = hist2d.astype(np.int64)
    A = (A[::-1, :].cumsum(0)[::-1, :] if opT in (">", ">=") else A.cumsum(0))
    A = (A[:, ::-1].cumsum(1)[:, ::-1] if opR in (">", ">=") else A.cumsum(1))
    return A

def _build_P_matrix_from_hist2d(hist2d, idx_T, idx_R, op_T, op_R):
    total = hist2d.sum()
    cum2d = _cum2d_by_ops(hist2d, op_T, op_R)
    P = cum2d[idx_T[:, None], idx_R[None, :]] / float(total)
    return P

def _dp_optimal_path(P):
    h, w = P.shape
    dp = np.zeros_like(P, dtype=np.float64)
    prev = np.full((h, w, 2), -1, dtype=np.int32)
    dp[0,0] = P[0,0]
    for i in range(1, h):
        dp[i,0] = dp[i-1,0] + P[i,0]
        prev[i,0] = [i-1, 0]
    for j in range(1, w):
        dp[0,j] = dp[0,j-1] + P[0,j]
        prev[0,j] = [0, j-1]
    for i in range(1, h):
        for j in range(1, w):
            if dp[i-1,j] >= dp[i,j-1]:
                dp[i,j] = dp[i-1,j] + P[i,j]
                prev[i,j] = [i-1, j]
            else:
                dp[i,j] = dp[i,j-1] + P[i,j]
                prev[i,j] = [i, j-1]
    path = []
    i, j = h-1, w-1
    while i >= 0 and j >= 0:
        path.append((i, j))
        pi, pj = prev[i,j]
        if pi < 0 or pj < 0:
            break
        i, j = int(pi), int(pj)
    path.reverse()
    return path

# 新增：从 1D 直方图提取“统一尾部概率”的绝对阈值（上尾或下尾）

def _thresholds_from_hist(hist_counts, edges, total, perc_list, tail="upper"):
    # edges: len = bins+1；我们取所在分箱的左边界作为阈值近似
    idxs = _percentile_indices_from_hist1d(hist_counts, total, perc_list if tail=="lower" else [100-p for p in perc_list])
    # 注意：上尾 p% 相当于 100-p 的下分位
    thr = {}
    for k, idx in enumerate(idxs):
        # 防越界保护
        idx = max(0, min(idx, len(edges)-2))
        key = perc_list[k]
        thr[key] = float(edges[idx])
    return thr  # dict: {p: value}


def compute_opt_thresholds_for_period(
    t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape,
    bins_T=OPT_BINS_T, bins_R=OPT_BINS_R,
    perc_high=OPT_PERC_HIGH, perc_low=OPT_PERC_LOW, perc_step=OPT_PERC_STEP,
    p_target=OPT_P_TARGET,
    op_T=">", op_R=">"
):
    (tmin, tmax), (rmin, rmax) = _first_pass_minmax(t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape)
    t_edges = np.linspace(tmin, tmax, bins_T + 1, dtype=np.float64)
    r_edges = np.linspace(rmin, rmax, bins_R + 1, dtype=np.float64)
    hist2d, total = _build_hist2d(t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape, t_edges, r_edges)

    # 1D 计数
    hist_T = hist2d.sum(axis=1)  # 升序
    hist_R = hist2d.sum(axis=0)

    perc_T = _make_percentile_grid(op_T, perc_high, perc_low, perc_step)
    perc_R = _make_percentile_grid(op_R, perc_high, perc_low, perc_step)

    idx_T = _percentile_indices_from_hist1d(hist_T, total, perc_T)
    idx_R = _percentile_indices_from_hist1d(hist_R, total, perc_R)

    Pmat = _build_P_matrix_from_hist2d(hist2d, idx_T, idx_R, op_T, op_R)
    path = _dp_optimal_path(Pmat)
    P_path = np.array([Pmat[i, j] for (i, j) in path], dtype=np.float64)
    k = int(np.argmin(np.abs(P_path - p_target)))
    i_sel, j_sel = path[k]
    p_sel = float(Pmat[i_sel, j_sel])
    thr_T_abs = float(t_edges[idx_T[i_sel]])
    thr_R_abs = float(r_edges[idx_R[j_sel]])

    # === 新增：严重度（统一尾部概率）的阈值 ===
    # 对 T：高尾 or 低尾取决于温度比较符；R 同理
    if op_T in (">", ">="):
        sevT = _thresholds_from_hist(hist_T, t_edges, total, SEVERITY_UPPER_P, tail="upper")
    else:
        sevT = _thresholds_from_hist(hist_T, t_edges, total, SEVERITY_LOWER_P, tail="lower")
    if op_R in (">", ">="):
        sevR = _thresholds_from_hist(hist_R, r_edges, total, SEVERITY_UPPER_P, tail="upper")
    else:
        sevR = _thresholds_from_hist(hist_R, r_edges, total, SEVERITY_LOWER_P, tail="lower")

    info = {
        "perc_T": float(perc_T[i_sel]),
        "perc_R": float(perc_R[j_sel]),
        "p_sel":  p_sel,
        "t_edges": (float(tmin), float(tmax), int(bins_T)),
        "r_edges": (float(rmin), float(rmax), int(bins_R)),
        "sevT": sevT,   # {98/99/99.5 或 2/1/0.5 : 阈值}
        "sevR": sevR,
        "op_T": op_T,
        "op_R": op_R,
    }
    return thr_T_abs, thr_R_abs, info

# =============== 事件模式 → 比较符 & 输出目录 ===============

def _ops_from_event_mode(mode):
    mode = (mode or '').upper()
    if mode == "WW":   return ">", ">"
    if mode == "WD":   return ">", "<="
    if mode == "CW":   return "<=", ">"
    if mode == "CD":   return "<=", "<="
    raise ValueError("EVENT_MODE 必须是 'WW'/'WD'/'CW'/'CD' 之一，或设为 None 改用手动比较符。")

def _output_root_for_mode(base, mode):
    sub = {"WW": "EndingForWW", "WD": "EndingForWD", "CW": "EndingForCW", "CD": "EndingForCD"}[mode]
    return os.path.join(base, sub)

# ==================== 严重度等级判别（逐日） ====================

def _severity_level_upper(x, p98, p99, p995):
    # 上尾：>=98 → 1；>=99 → 2；>=99.5 → 3
    s = np.zeros_like(x, dtype=np.uint8)
    s[x >= p98]  = 1
    s[x >= p99]  = 2
    s[x >= p995] = 3
    return s

def _severity_level_lower(x, p2, p1, p05):
    # 下尾：<=2 → 1；<=1 → 2；<=0.5 → 3
    s = np.zeros_like(x, dtype=np.uint8)
    s[x <= p2]  = 1
    s[x <= p1]  = 2
    s[x <= p05] = 3
    return s

def _combine_levels(a, b, mode="min"):
    if mode == "min":
        return np.minimum(a, b).astype(np.uint8)
    else:
        return np.maximum(a, b).astype(np.uint8)

# ============ 按月累计：事件次数 + 严重度成果（最大等级 & 覆盖度） ============

def process_month_with_severity(tif_temp_list, tif_rain_list, geoms_T,
                                ref_transform_T, ref_crs_T, ref_shape_T,
                                thr_T, thr_R, comp_T, comp_R, resampling,
                                sev_info_T, sev_info_R, opT, opR):
    """
    返回：
      - sum_m: 当月 compound 次数（uint16）
      - maxlvl_m: 当月 SeverityMax（0/1/2/3，uint8）
      - cover_m: dict {1:bool2D, 2:bool2D, 3:bool2D}，是否曾达到 ≥k
      - valid_mask_clip, out_crs, out_transform
    """
    n = min(len(tif_temp_list), len(tif_rain_list))
    nodata_u8 = np.uint8(255)
    nodata_u16 = np.uint16(65535)
    H, W = ref_shape_T

    sum_m = None
    maxlvl_m = None
    cover1 = cover2 = cover3 = None
    valid_mask_clip = None
    out_transform = ref_transform_T
    out_crs = ref_crs_T

    # 取严重度阈值（统一尾部概率）
    # 上尾 keys: 98/99/99.5；下尾 keys: 2/1/0.5
    if opT in (">", ">="):
        p98_T, p99_T, p995_T = sev_info_T[98.0], sev_info_T[99.0], sev_info_T[99.5]
    else:
        p2_T, p1_T, p05_T = sev_info_T[2.0], sev_info_T[1.0], sev_info_T[0.5]
    if opR in (">", ">="):
        p98_R, p99_R, p995_R = sev_info_R[98.0], sev_info_R[99.0], sev_info_R[99.5]
    else:
        p2_R, p1_R, p05_R = sev_info_R[2.0], sev_info_R[1.0], sev_info_R[0.5]

    for i in range(n):
        with rasterio.open(tif_temp_list[i]) as tsrc, rasterio.open(tif_rain_list[i]) as rsrc:
            at = tsrc.read(1).astype(np.float32)
            if tsrc.nodata is not None:
                at = np.where(at == tsrc.nodata, np.nan, at)
            ar = rsrc.read(1).astype(np.float32)
            if rsrc.nodata is not None:
                ar = np.where(ar == rsrc.nodata, np.nan, ar)

            at_ref = reproject_to_ref(at, tsrc.transform, tsrc.crs, (H, W), ref_transform_T, ref_crs_T, _rs_method(RESAMPLE_METHOD))
            ar_ref = reproject_to_ref(ar, rsrc.transform, rsrc.crs, (H, W), ref_transform_T, ref_crs_T, _rs_method(RESAMPLE_METHOD))

            bt = np.where(np.isnan(at_ref), 0, comp_T(at_ref, thr_T)).astype(np.uint8)
            br = np.where(np.isnan(ar_ref), 0, comp_R(ar_ref, thr_R)).astype(np.uint8)
            bfull = (bt & br).astype(np.uint8)

            # 裁剪到新疆
            profile_bin = tsrc.profile.copy()
            profile_bin.update(dtype="uint8", count=1, nodata=nodata_u8,
                               height=H, width=W, transform=ref_transform_T, crs=ref_crs_T)
            with MemoryFile() as memfile:
                with memfile.open(**profile_bin) as mem:
                    mem.write(bfull, 1)
                    clipped, _ = mask(mem, geoms_T, crop=True, filled=True, nodata=int(nodata_u8))
            bclip = clipped[0].astype(np.uint8)

            # 初始化
            if sum_m is None:
                sum_m = np.zeros_like(bclip, dtype=np.uint16)
                maxlvl_m = np.zeros_like(bclip, dtype=np.uint8)  # 0..3
                cover1 = np.zeros_like(bclip, dtype=bool)
                cover2 = np.zeros_like(bclip, dtype=bool)
                cover3 = np.zeros_like(bclip, dtype=bool)
                valid_mask_clip = (bclip != nodata_u8)

            # 事件次数累计
            sum_m += np.where(bclip == nodata_u8, 0, bclip).astype(np.uint16)

            # 严重度等级（仅在事件像元内判）
            evt = (bclip == 1)
            # 取原值的同样裁剪（为严重点级使用）；若为节约，可只在 evt 区域计算
            with MemoryFile() as memT:
                profile_T = tsrc.profile.copy(); profile_T.update(dtype="float32", count=1, height=H, width=W, transform=ref_transform_T, crs=ref_crs_T, nodata=np.nan)
                with memT.open(**profile_T) as m:
                    m.write(at_ref, 1)
                    Tclip, _ = mask(m, geoms_T, crop=True, filled=True, nodata=np.nan)
            with MemoryFile() as memR:
                profile_R = rsrc.profile.copy(); profile_R.update(dtype="float32", count=1, height=H, width=W, transform=ref_transform_T, crs=ref_crs_T, nodata=np.nan)
                with memR.open(**profile_R) as m:
                    m.write(ar_ref, 1)
                    Rclip, _ = mask(m, geoms_T, crop=True, filled=True, nodata=np.nan)
            Tclip = Tclip[0]; Rclip = Rclip[0]

            if opT in (">", ">="):
                sT = _severity_level_upper(Tclip, p98_T, p99_T, p995_T)
            else:
                sT = _severity_level_lower(Tclip, p2_T, p1_T, p05_T)
            if opR in (">", ">="):
                sR = _severity_level_upper(Rclip, p98_R, p99_R, p995_R)
            else:
                sR = _severity_level_lower(Rclip, p2_R, p1_R, p05_R)

            sC = _combine_levels(sT, sR, COMBINE_MODE)

            # 非事件像元置 0
            sC[~evt] = 0

            # 月内最大等级
            maxlvl_m = np.maximum(maxlvl_m, sC)

            # 覆盖度（是否曾达到 ≥1/2/3）
            cover1 |= (sC >= 1)
            cover2 |= (sC >= 2)
            cover3 |= (sC >= 3)

    # nodata 处理
    nodata_u16 = np.uint16(65535)
    sum_m[~valid_mask_clip] = nodata_u16
    maxlvl_m[~valid_mask_clip] = 0  # 等级图用 0 表示无效/未发生

    cover = {1: cover1 & valid_mask_clip,
             2: cover2 & valid_mask_clip,
             3: cover3 & valid_mask_clip}

    return sum_m, maxlvl_m, cover, valid_mask_clip, out_crs, out_transform

# ==================== Coverage 汇总与绘图 ====================

def _rasterize_zones(template_path, zones_shp, id_field=None):
    if not zones_shp or not os.path.exists(zones_shp):
        return None, None, None  # 仅做全域
    with rasterio.open(template_path) as ref:
        H, W = ref.height, ref.width
        transform, crs = ref.transform, ref.crs
    gdf = gpd.read_file(zones_shp)
    if gdf.crs is None:
        raise ValueError("分区 shp 缺少 CRS 定义。")
    if crs and gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    if id_field and (id_field in gdf.columns):
        ids = gdf[id_field].tolist()
    else:
        ids = list(range(1, len(gdf)+1))
    shapes = [(geom, val) for geom, val in zip(gdf.geometry, ids) if geom is not None]
    zone_ras = rasterize(shapes=shapes, out_shape=(H, W), transform=transform, fill=0, dtype=np.int32)
    return zone_ras, ids, transform


def _coverage_to_csv(csv_path, cover_dict, valid_mask, zone_ras=None):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    rows = []
    # 全域一行
    vm = valid_mask
    total = int(vm.sum())
    cov1 = int((cover_dict[1] & vm).sum()) / total if total else 0.0
    cov2 = int((cover_dict[2] & vm).sum()) / total if total else 0.0
    cov3 = int((cover_dict[3] & vm).sum()) / total if total else 0.0
    rows.append(["ALL", total, cov1, cov2, cov3])

    # 分区
    if zone_ras is not None:
        zone_ids = np.unique(zone_ras[vm])
        zone_ids = [int(z) for z in zone_ids if z > 0]
        for zid in zone_ids:
            zmask = vm & (zone_ras == zid)
            n = int(zmask.sum())
            if n == 0:
                continue
            c1 = int((cover_dict[1] & zmask).sum()) / n
            c2 = int((cover_dict[2] & zmask).sum()) / n
            c3 = int((cover_dict[3] & zmask).sum()) / n
            rows.append([zid, n, c1, c2, c3])

    with open(csv_path, "w", newline='', encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["zone", "n_valid", "cov_ge1", "cov_ge2", "cov_ge3"])
        w.writerows(rows)


def plot_coverage_bar(csv_path, out_png=None, title=None):
    """从 _coverage_to_csv 生成的 CSV 画柱状图（全域行 ALL）。"""
    import pandas as pd
    df = pd.read_csv(csv_path)
    row = df[df['zone'] == 'ALL']
    if row.empty:
        print(f"[WARN] {csv_path} 无 ALL 行，跳过绘图。")
        return
    cov1 = float(row['cov_ge1'].values[0])
    cov2 = float(row['cov_ge2'].values[0])
    cov3 = float(row['cov_ge3'].values[0])
    x = ["≥Level1", "≥Level2", "≥Level3"]
    y = [cov1, cov2, cov3]
    plt.figure(figsize=(4.5, 3.2), dpi=180)
    plt.bar(x, y)
    plt.ylim(0, 1)
    plt.ylabel("Coverage (area fraction)")
    plt.title(title or os.path.basename(csv_path))
    plt.tight_layout()
    if out_png is None:
        out_png = os.path.splitext(csv_path)[0] + ".png"
    plt.savefig(out_png)
    plt.close()
    print(f"[BAR] {out_png}")

# ============================== 主流程 ===============================

def process_compound_years_with_severity():
    # 事件比较符 & 输出目录
    if EVENT_MODE is not None:
        opT, opR = _ops_from_event_mode(EVENT_MODE)
        output_root = _output_root_for_mode(OUTPUT_ROOT_BASE, EVENT_MODE)
    else:
        opT, opR = TEMP_OPERATOR, RAIN_OPERATOR
        output_root = os.path.join(OUTPUT_ROOT_BASE, "EndingForCustom")

    comp_T = _make_comparator(opT)
    comp_R = _make_comparator(opR)

    tag = f"OPT_P{int(round(OPT_P_TARGET*10000)):04d}_T{_op_to_tag(opT)}_R{_op_to_tag(opR)}"

    # AllYears 聚合容器
    agg_month_counts = {m: None for m in range(1, 13)}      # compound 次数（月累计）
    agg_month_maxlvl = {m: None for m in range(1, 13)}      # SeverityMax（月最大等级）多年的 max
    agg_month_cover  = {m: {1: None, 2: None, 3: None} for m in range(1, 13)}  # 多年 OR

    agg_season_counts = {sn: None for sn in SEASONS.keys()}
    agg_season_maxlvl = {sn: None for sn in SEASONS.keys()}
    agg_season_cover  = {sn: {1: None, 2: None, 3: None} for sn in SEASONS.keys()}

    agg_year_counts = None
    agg_year_maxlvl = None
    agg_year_cover  = {1: None, 2: None, 3: None}

    agg_crs = None
    agg_transform = None

    os.makedirs(output_root, exist_ok=True)

    # 用任一年作为 zone 栅格化参考
    t_any0 = find_any_tif(os.path.join(TEMP_ROOT, str(YEAR_START)))
    if t_any0 is None:
        # fallback: 找后续年份
        for y0 in range(YEAR_START, YEAR_END+1):
            t_any0 = find_any_tif(os.path.join(TEMP_ROOT, str(y0)))
            if t_any0:
                break
    zone_ras = None
    if t_any0 and ZONES_SHP and os.path.exists(ZONES_SHP):
        try:
            zone_ras, _, _ = _rasterize_zones(t_any0, ZONES_SHP, ZONES_ID_FIELD)
        except Exception as e:
            print(f"[WARN] 分区栅格化失败：{e}；将仅输出全域覆盖度。")

    for y in range(YEAR_START, YEAR_END + 1):
        t_year = os.path.join(TEMP_ROOT, str(y))
        r_year = os.path.join(RAIN_ROOT, str(y))
        if not (os.path.isdir(t_year) and os.path.isdir(r_year)):
            print(f"[{y}] 温度或降雨年份目录不存在，跳过。")
            continue

        t_any = find_any_tif(t_year)
        r_any = find_any_tif(r_year)
        if not t_any or not r_any:
            print(f"[{y}] 当年无温度或降雨tif，跳过。")
            continue
        inside_T, geoms_T, ref_crs, ref_transform = build_inside_mask_and_geoms(t_any, XJ_SHP)
        with rasterio.open(t_any) as ref:
            ref_H, ref_W = ref.height, ref.width
        ref_shape = (ref_H, ref_W)

        out_year_dir = os.path.join(output_root, str(y))
        os.makedirs(out_year_dir, exist_ok=True)

        # ===================== 月尺度 =====================
        month_counts = {}
        month_maxlvl = {}
        month_cover  = {}

        for m in range(1, 13):
            t_list = list_month_tifs(t_year, m)
            r_list = list_month_tifs(r_year, m)
            if not t_list or not r_list:
                print(f"[{y}] Month{m:02d} 无温度或降雨数据，跳过。")
                continue

            # 先用 OPT 计算本月阈值（也返回严重度分位阈值）
            thr_T, thr_R, info = compute_opt_thresholds_for_period(
                t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape,
                bins_T=OPT_BINS_T, bins_R=OPT_BINS_R,
                perc_high=OPT_PERC_HIGH, perc_low=OPT_PERC_LOW, perc_step=OPT_PERC_STEP,
                p_target=OPT_P_TARGET,
                op_T=opT, op_R=opR
            )

            # 保存阈值说明
            with open(os.path.join(out_year_dir, f"Month{m:02d}_OPT_thresholds_{tag}.txt"),
                      "w", encoding="utf-8") as fw:
                fw.write(f"[OPT 设置] p_target={OPT_P_TARGET}, opT={opT}, opR={opR}\n")
                fw.write(f"[选中节点] p_sel={info['p_sel']:.6f}, T_perc={info['perc_T']}%, R_perc={info['perc_R']}%\n")
                fw.write(f"[阈值(绝对值)] T_thr={thr_T}, R_thr={thr_R}\n")
                fw.write(f"[严重度分位阈值] T:{info['sevT']} R:{info['sevR']}\n")

            # 跑当月：事件次数 + 严重度成果
            sum_m, maxlvl_m, cover_m, valid_mask_clip, out_crs, out_transform = process_month_with_severity(
                t_list, r_list, geoms_T,
                ref_transform, ref_crs, ref_shape,
                thr_T, thr_R, _make_comparator(opT), _make_comparator(opR), RESAMPLE_METHOD,
                info['sevT'], info['sevR'], opT, opR
            )

            # 写出 compound 次数（与你原有一致）
            out_month_cnt = os.path.join(out_year_dir, f"Month{m:02d}_compound_{tag}_clip.tif")
            write_with_stats(out_month_cnt, sum_m.astype(np.uint16), out_crs, out_transform, dtype="uint16", nodata=np.uint16(65535))

            # 写出 SeverityMax 等级图（0/1/2/3）
            out_month_lvl = os.path.join(out_year_dir, f"Month{m:02d}_SeverityMax_{tag}_clip.tif")
            write_with_stats(out_month_lvl, maxlvl_m.astype(np.uint8), out_crs, out_transform, dtype="uint8", nodata=0)

            # 覆盖度 CSV + 柱状图
            cov_csv = os.path.join(out_year_dir, f"Month{m:02d}_Coverage_{tag}.csv")
            # 若有分区栅格，需与本月尺寸一致；此处假设参考网格不变
            _coverage_to_csv(cov_csv, cover_m, valid_mask_clip, zone_ras)
            plot_coverage_bar(cov_csv, title=f"{y}-M{m:02d} {EVENT_MODE} Coverage")

            # 年内缓存
            month_counts[m] = sum_m
            month_maxlvl[m] = maxlvl_m
            month_cover[m]  = cover_m

            # 多年聚合：月
            if agg_month_counts[m] is None:
                agg_month_counts[m] = sum_m.astype(np.uint32)
            else:
                agg_month_counts[m] += np.where(sum_m==np.uint16(65535), 0, sum_m).astype(np.uint32)

            if agg_month_maxlvl[m] is None:
                agg_month_maxlvl[m] = maxlvl_m.astype(np.uint8)
            else:
                agg_month_maxlvl[m] = np.maximum(agg_month_maxlvl[m], maxlvl_m)

            for k in (1,2,3):
                if agg_month_cover[m][k] is None:
                    agg_month_cover[m][k] = cover_m[k].copy()
                else:
                    agg_month_cover[m][k] |= cover_m[k]

            if agg_crs is None:
                agg_crs, agg_transform = out_crs, out_transform

            print(f"[{y}] 完成 Month{m:02d} → 次数:{out_month_cnt} 等级:{out_month_lvl}")

        # ===================== 年度 =====================
        if month_counts:
            months_sorted = sorted(month_counts.keys())
            year_cnt = None
            year_lvl = None
            year_cov = {1: None, 2: None, 3: None}
            for m in months_sorted:
                arr = month_counts[m]
                lvl = month_maxlvl[m]
                cov = month_cover[m]
                if year_cnt is None:
                    year_cnt = np.where(arr==np.uint16(65535), 0, arr).astype(np.uint32)
                    year_lvl = lvl.astype(np.uint8)
                    for k in (1,2,3):
                        year_cov[k] = cov[k].copy()
                else:
                    year_cnt += np.where(arr==np.uint16(65535), 0, arr).astype(np.uint32)
                    year_lvl = np.maximum(year_lvl, lvl)
                    for k in (1,2,3):
                        year_cov[k] |= cov[k]
            year_cnt = year_cnt.astype(np.uint16)

            out_year_cnt = os.path.join(out_year_dir, f"Year_compound_{tag}_clip.tif")
            write_with_stats(out_year_cnt, year_cnt.astype(np.uint16), agg_crs, agg_transform, dtype="uint16", nodata=np.uint16(65535))

            out_year_lvl = os.path.join(out_year_dir, f"Year_SeverityMax_{tag}_clip.tif")
            write_with_stats(out_year_lvl, year_lvl.astype(np.uint8), agg_crs, agg_transform, dtype="uint8", nodata=0)

            cov_csv = os.path.join(out_year_dir, f"Year_Coverage_{tag}.csv")
            valid_mask_year = (year_cnt != np.uint16(65535))  # 近似：沿用有效像元
            _coverage_to_csv(cov_csv, year_cov, valid_mask_year, zone_ras)
            plot_coverage_bar(cov_csv, title=f"{y} {EVENT_MODE} Coverage")

            print(f"[{y}] 年汇总 → {out_year_cnt} / {out_year_lvl}")

            # 多年聚合：年
            if agg_year_counts is None:
                agg_year_counts = year_cnt.astype(np.uint32)
                agg_year_maxlvl = year_lvl.astype(np.uint8)
                for k in (1,2,3):
                    agg_year_cover[k] = year_cov[k].copy()
            else:
                agg_year_counts += np.where(year_cnt==np.uint16(65535), 0, year_cnt).astype(np.uint32)
                agg_year_maxlvl = np.maximum(agg_year_maxlvl, year_lvl)
                for k in (1,2,3):
                    agg_year_cover[k] |= year_cov[k]

        # ===================== 季节（可选：此处仍按“季节整体的 OPT 阈值”重判） =====================
        for sname, months in SEASONS.items():
            t_files, r_files = [], []
            for m in months:
                t_files += list_month_tifs(t_year, m)
                r_files += list_month_tifs(r_year, m)
            if not t_files or not r_files:
                print(f"[{y}] Season {sname} 无温度或降雨数据，跳过。")
                continue

            thr_Ts, thr_Rs, infoS = compute_opt_thresholds_for_period(
                t_files, r_files, inside_T, ref_transform, ref_crs, ref_shape,
                bins_T=OPT_BINS_T, bins_R=OPT_BINS_R,
                perc_high=OPT_PERC_HIGH, perc_low=OPT_PERC_LOW, perc_step=OPT_PERC_STEP,
                p_target=OPT_P_TARGET,
                op_T=opT, op_R=opR
            )

            # 为了避免再次逐日两次 IO，复用“月内成果”做季节：取月相加/最大/并集
            # 次数：各月相加
            s_cnt = None
            s_lvl = None
            s_cov = {1: None, 2: None, 3: None}
            for m in months:
                if m not in month_counts:
                    continue
                arr = month_counts[m]
                lvl = month_maxlvl[m]
                cov = month_cover[m]
                if s_cnt is None:
                    s_cnt = np.where(arr==np.uint16(65535), 0, arr).astype(np.uint32)
                    s_lvl = lvl.astype(np.uint8)
                    for k in (1,2,3):
                        s_cov[k] = cov[k].copy()
                else:
                    s_cnt += np.where(arr==np.uint16(65535), 0, arr).astype(np.uint32)
                    s_lvl = np.maximum(s_lvl, lvl)
                    for k in (1,2,3):
                        s_cov[k] |= cov[k]
            if s_cnt is None:
                continue
            s_cnt = s_cnt.astype(np.uint16)

            out_season_cnt = os.path.join(out_year_dir, f"Season_{sname}_compound_{tag}_clip.tif")
            write_with_stats(out_season_cnt, s_cnt.astype(np.uint16), ref_crs, ref_transform, dtype="uint16", nodata=np.uint16(65535))
            out_season_lvl = os.path.join(out_year_dir, f"Season_{sname}_SeverityMax_{tag}_clip.tif")
            write_with_stats(out_season_lvl, s_lvl.astype(np.uint8), ref_crs, ref_transform, dtype="uint8", nodata=0)
            cov_csv = os.path.join(out_year_dir, f"Season_{sname}_Coverage_{tag}.csv")
            valid_mask_s = (s_cnt != np.uint16(65535))
            _coverage_to_csv(cov_csv, s_cov, valid_mask_s, zone_ras)
            plot_coverage_bar(cov_csv, title=f"{y}-{sname} {EVENT_MODE} Coverage")

            # 多年聚合：季节
            if agg_season_counts[sname] is None:
                agg_season_counts[sname] = s_cnt.astype(np.uint32)
                agg_season_maxlvl[sname] = s_lvl.astype(np.uint8)
                for k in (1,2,3):
                    agg_season_cover[sname][k] = s_cov[k].copy()
            else:
                agg_season_counts[sname] += np.where(s_cnt==np.uint16(65535), 0, s_cnt).astype(np.uint32)
                agg_season_maxlvl[sname] = np.maximum(agg_season_maxlvl[sname], s_lvl)
                for k in (1,2,3):
                    agg_season_cover[sname][k] |= s_cov[k]

    # ===================== AllYears 输出 =====================
    all_dir = os.path.join(output_root, "AllYears")
    os.makedirs(all_dir, exist_ok=True)

    # 月
    for m in range(1, 13):
        if agg_month_counts[m] is None:
            continue
        out_cnt = os.path.join(all_dir, f"AllYears_Month{m:02d}_compound_{tag}_clip.tif")
        write_with_stats(out_cnt, agg_month_counts[m].astype(np.uint16), agg_crs, agg_transform, dtype="uint16", nodata=np.uint16(65535))
        out_lvl = os.path.join(all_dir, f"AllYears_Month{m:02d}_SeverityMax_{tag}_clip.tif")
        write_with_stats(out_lvl, agg_month_maxlvl[m].astype(np.uint8), agg_crs, agg_transform, dtype="uint8", nodata=0)
        # 覆盖度（40 年曾达过 ≥k）
        # 这里没有单独保存 valid_mask；用等级图>0 近似有效区
        valid_mask_m = (agg_month_maxlvl[m] >= 0)  # 任意像元
        cov = {1: agg_month_cover[m][1], 2: agg_month_cover[m][2], 3: agg_month_cover[m][3]}
        cov_csv = os.path.join(all_dir, f"AllYears_Month{m:02d}_Coverage_{tag}.csv")
        _coverage_to_csv(cov_csv, cov, valid_mask_m, zone_ras)
        plot_coverage_bar(cov_csv, title=f"AllYears M{m:02d} {EVENT_MODE} Coverage")

    # 季
    for sname in SEASONS.keys():
        if agg_season_counts[sname] is None:
            continue
        out_cnt = os.path.join(all_dir, f"AllYears_Season_{sname}_compound_{tag}_clip.tif")
        write_with_stats(out_cnt, agg_season_counts[sname].astype(np.uint16), agg_crs, agg_transform, dtype="uint16", nodata=np.uint16(65535))
        out_lvl = os.path.join(all_dir, f"AllYears_Season_{sname}_SeverityMax_{tag}_clip.tif")
        write_with_stats(out_lvl, agg_season_maxlvl[sname].astype(np.uint8), agg_crs, agg_transform, dtype="uint8", nodata=0)
        valid_mask_s = (agg_season_maxlvl[sname] >= 0)
        cov = {1: agg_season_cover[sname][1], 2: agg_season_cover[sname][2], 3: agg_season_cover[sname][3]}
        cov_csv = os.path.join(all_dir, f"AllYears_Season_{sname}_Coverage_{tag}.csv")
        _coverage_to_csv(cov_csv, cov, valid_mask_s, zone_ras)
        plot_coverage_bar(cov_csv, title=f"AllYears {sname} {EVENT_MODE} Coverage")

    # 年
    if agg_year_counts is not None:
        out_cnt = os.path.join(all_dir, f"AllYears_Year_compound_{tag}_clip.tif")
        write_with_stats(out_cnt, agg_year_counts.astype(np.uint16), agg_crs, agg_transform, dtype="uint16", nodata=np.uint16(65535))
        out_lvl = os.path.join(all_dir, f"AllYears_Year_SeverityMax_{tag}_clip.tif")
        write_with_stats(out_lvl, agg_year_maxlvl.astype(np.uint8), agg_crs, agg_transform, dtype="uint8", nodata=0)
        valid_mask_y = (agg_year_maxlvl >= 0)
        cov = agg_year_cover
        cov_csv = os.path.join(all_dir, f"AllYears_Year_Coverage_{tag}.csv")
        _coverage_to_csv(cov_csv, cov, valid_mask_y, zone_ras)
        plot_coverage_bar(cov_csv, title=f"AllYears Year {EVENT_MODE} Coverage")

    print("[DONE] AllYears outputs with Severity levels and Coverage.")


if __name__ == "__main__":
    process_compound_years_with_severity()
