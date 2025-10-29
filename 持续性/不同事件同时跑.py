# -*- coding: utf-8 -*-
"""
复合事件持续性分析（1981–2020）
专注于输出持续性结果：最大持续时间、总持续时间和事件次数
按月度、季度、年度和40年累计统计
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
TEMP_ROOT = r"E:\Pythondatadorenew\1980-2020T"
RAIN_ROOT = r"E:\Pythondatadorenew\1980-2020R"
OUTPUT_ROOT_BASE = r"E:\Pythondatadorenew\OPTNEW\CD"
XJ_SHP = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"

YEAR_START = 1981
YEAR_END = 2020
OPT_P_TARGET = 0.01
OPT_PERC_HIGH = 100.0
OPT_PERC_LOW = 80.0
OPT_PERC_STEP = 1.0
OPT_LOWTAIL_MAX = 20.0
OPT_BINS_T = 512
OPT_BINS_R = 512

# 事件模式（四选一）
EVENT_MODE = "CD"  # "WW"/"WD"/"CW"/"CD"

# 重采样方法
RESAMPLE_METHOD = "bilinear"

# =====================================================

SEASONS = {
    "Spring": [3, 4, 5],
    "Summer": [6, 7, 8],
    "Autumn": [9, 10, 11],
    "Winter": [12, 1, 2],
}


# ------------------ 小工具 ------------------
def _op_to_tag(op):
    return {">": "gt", ">=": "ge", "<": "lt", "<=": "le"}[op]


def _make_comparator(op):
    if op == ">":  return lambda a, t: a > t
    if op == ">=": return lambda a, t: a >= t
    if op == "<":  return lambda a, t: a < t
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


def write_with_stats(out_path, arr, crs, transform, dtype, nodata):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width": arr.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": crs,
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


# ------------------ 连续事件识别与统计 ------------------
def identify_continuous_events(daily_events):
    """
    识别连续事件并计算持续时间
    daily_events: 3D数组 (天数, 高度, 宽度)，值为1表示事件发生，0表示未发生，NaN表示无效

    返回:
    - max_duration: 2D数组，每个像元的最大持续时间
    - total_duration: 2D数组，每个像元的总持续时间
    - event_counts: 2D数组，每个像元的事件发生次数
    """
    days, height, width = daily_events.shape
    max_duration = np.zeros((height, width), dtype=np.uint16)
    total_duration = np.zeros((height, width), dtype=np.uint16)
    event_counts = np.zeros((height, width), dtype=np.uint16)
    current_streak = np.zeros((height, width), dtype=np.uint16)

    # 标记无效像元
    valid_mask = ~np.isnan(daily_events[0])

    for day in range(days):
        # 获取当天事件发生情况（0/1）
        day_events = np.nan_to_num(daily_events[day], nan=0).astype(np.uint8)

        # 更新连续事件计数
        current_streak = np.where(day_events == 1, current_streak + 1, 0)

        # 更新最大持续时间
        max_duration = np.maximum(max_duration, current_streak)

        # 累计总持续时间（修复类型转换）
        total_duration += day_events.astype(np.uint16)

        # 统计事件次数（事件结束时计数）
        if day < days - 1:
            next_day = np.nan_to_num(daily_events[day + 1], nan=0).astype(np.uint8)
            # 修复类型转换
            event_counts += np.where((day_events == 1) & (next_day == 0), 1, 0).astype(np.uint16)
        else:
            # 最后一天如果有事件，计数加1（修复类型转换）
            event_counts += day_events.astype(np.uint16)

    # 处理无效像元
    max_duration[~valid_mask] = np.uint16(65535)
    total_duration[~valid_mask] = np.uint16(65535)
    event_counts[~valid_mask] = np.uint16(65535)

    return max_duration, total_duration, event_counts


# ------------------ OPT：构建联合直方图 & 最优路径选阈值 ------------------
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

            at_ref = reproject_to_ref(
                at, tsrc.transform, tsrc.crs,
                (H, W), ref_transform, ref_crs, _rs_method(RESAMPLE_METHOD)
            )
            ar_ref = reproject_to_ref(
                ar, rsrc.transform, rsrc.crs,
                (H, W), ref_transform, ref_crs, _rs_method(RESAMPLE_METHOD)
            )

            ok = inside_T & ~np.isnan(at_ref) & ~np.isnan(ar_ref)
            if not np.any(ok):
                continue
            tv = at_ref[ok];
            rv = ar_ref[ok]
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
    hist2d = np.zeros((len(t_edges) - 1, len(r_edges) - 1), dtype=np.int64)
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

            at_ref = reproject_to_ref(
                at, tsrc.transform, tsrc.crs,
                (H, W), ref_transform, ref_crs, _rs_method(RESAMPLE_METHOD)
            )
            ar_ref = reproject_to_ref(
                ar, rsrc.transform, rsrc.crs,
                (H, W), ref_transform, ref_crs, _rs_method(RESAMPLE_METHOD)
            )

            ok = inside_T & ~np.isnan(at_ref) & ~np.isnan(ar_ref)
            if not np.any(ok):
                continue
            tv = at_ref[ok];
            rv = ar_ref[ok]
            H2, _, _ = np.histogram2d(tv, rv, bins=[t_edges, r_edges])
            hist2d += H2.astype(np.int64)
            total += tv.size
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

    dp[0, 0] = P[0, 0]
    for i in range(1, h):
        dp[i, 0] = dp[i - 1, 0] + P[i, 0]
        prev[i, 0] = [i - 1, 0]
    for j in range(1, w):
        dp[0, j] = dp[0, j - 1] + P[0, j]
        prev[0, j] = [0, j - 1]

    for i in range(1, h):
        for j in range(1, w):
            if dp[i - 1, j] >= dp[i, j - 1]:
                dp[i, j] = dp[i - 1, j] + P[i, j]
                prev[i, j] = [i - 1, j]
            else:
                dp[i, j] = dp[i, j - 1] + P[i, j]
                prev[i, j] = [i, j - 1]

    path = []
    i, j = h - 1, w - 1
    while i >= 0 and j >= 0:
        path.append((i, j))
        pi, pj = prev[i, j]
        if pi < 0 or pj < 0:
            break
        i, j = int(pi), int(pj)
    path.reverse()
    return path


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

    hist_T = hist2d.sum(axis=1)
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

    info = {
        "perc_T": float(perc_T[i_sel]),
        "perc_R": float(perc_R[j_sel]),
        "p_sel": p_sel,
        "perc_grid_T": perc_T,
        "perc_grid_R": perc_R,
        "t_edges": (float(tmin), float(tmax), int(bins_T)),
        "r_edges": (float(rmin), float(rmax), int(bins_R))
    }
    return thr_T_abs, thr_R_abs, info


# ------------------ 复合事件处理（存储逐日数据用于连续性分析） ------------------
def process_daily_compound_aligned(tif_temp_list, tif_rain_list, geoms_T,
                                   ref_transform_T, ref_crs_T, ref_shape_T,
                                   thr_T, thr_R, comp_T, comp_R, resampling):
    """处理逐日复合事件并返回3D数组(天数, 高度, 宽度)"""
    n = min(len(tif_temp_list), len(tif_rain_list))
    if len(tif_temp_list) != len(tif_rain_list):
        print(f"[警告] 温度与降雨天数不一致：T={len(tif_temp_list)}, R={len(tif_rain_list)}，按最小 {n} 对齐。")

    H, W = ref_shape_T
    daily_events = np.full((n, H, W), np.nan, dtype=np.float32)  # 3D数组存储逐日事件
    nodata_u8 = np.uint8(255)

    for i in range(n):
        t_fp = tif_temp_list[i]
        r_fp = tif_rain_list[i]
        with rasterio.open(t_fp) as tsrc, rasterio.open(r_fp) as rsrc:
            at = tsrc.read(1).astype(np.float32)
            if tsrc.nodata is not None:
                at = np.where(at == tsrc.nodata, np.nan, at)
            ar = rsrc.read(1).astype(np.float32)
            if rsrc.nodata is not None:
                ar = np.where(ar == rsrc.nodata, np.nan, ar)

            at_ref = reproject_to_ref(
                at, tsrc.transform, tsrc.crs,
                (H, W), ref_transform_T, ref_crs_T, _rs_method(RESAMPLE_METHOD)
            )
            ar_ref = reproject_to_ref(
                ar, rsrc.transform, rsrc.crs,
                (H, W), ref_transform_T, ref_crs_T, _rs_method(RESAMPLE_METHOD)
            )

            # 计算当日事件（修复位与操作错误）
            bt = comp_T(at_ref, thr_T).astype(np.bool_)
            br = comp_R(ar_ref, thr_R).astype(np.bool_)
            bfull = np.logical_and(bt, br).astype(np.float32)
            bfull[np.isnan(at_ref) | np.isnan(ar_ref)] = np.nan  # 标记无效像元

            # 裁剪到研究区
            profile_bin = tsrc.profile.copy()
            profile_bin.update(dtype="float32", count=1, nodata=np.nan,
                               height=H, width=W, transform=ref_transform_T, crs=ref_crs_T)
            with MemoryFile() as memfile:
                with memfile.open(**profile_bin) as mem:
                    mem.write(bfull, 1)
                    clipped, _ = mask(mem, geoms_T, crop=True, filled=True, nodata=np.nan)

            daily_events[i] = clipped[0]  # 存储裁剪后的当日事件

    return daily_events, ref_crs_T, ref_transform_T


# ------------------ 事件模式 → 比较符 & 输出目录 ------------------
def _ops_from_event_mode(mode):
    mode = (mode or "").upper()
    if mode == "WW":  # 暖湿
        return ">", ">"
    if mode == "WD":  # 暖干
        return ">", "<="
    if mode == "CW":  # 冷湿
        return "<=", ">"
    if mode == "CD":  # 冷干
        return "<=", "<="
    raise ValueError("EVENT_MODE 必须是 'WW'/'WD'/'CW'/'CD' 之一，或设为 None 改用手动比较符。")


def _output_root_for_mode(base, mode):
    sub = {"WW": "EndingForWW", "WD": "EndingForWD", "CW": "EndingForCW", "CD": "EndingForCD"}[mode]
    return os.path.join(base, sub)


# ------------------ 主流程 ------------------
def process_compound_years():
    # 解析比较符
    if EVENT_MODE is not None:
        opT, opR = _ops_from_event_mode(EVENT_MODE)
        output_root = _output_root_for_mode(OUTPUT_ROOT_BASE, EVENT_MODE)
    else:
        opT = globals().get("TEMP_OPERATOR", ">")
        opR = globals().get("RAIN_OPERATOR", ">")
        output_root = os.path.join(OUTPUT_ROOT_BASE, "EndingForCustom")

    comp_T = _make_comparator(opT)
    comp_R = _make_comparator(opR)

    tag = f"OPT_P{int(round(OPT_P_TARGET * 10000)):04d}_" \
          f"T{_op_to_tag(opT)}_R{_op_to_tag(opR)}_duration"

    # 初始化多年累计统计变量
    agg_month = {m: {"max": None, "total": None, "count": None} for m in range(1, 13)}
    agg_season = {sn: {"max": None, "total": None, "count": None} for sn in SEASONS.keys()}
    agg_year_total = {"max": None, "total": None, "count": None}
    agg_crs = None
    agg_transform = None
    nodata_u16 = np.uint16(65535)

    os.makedirs(output_root, exist_ok=True)

    for y in range(YEAR_START, YEAR_END + 1):
        t_year = os.path.join(TEMP_ROOT, str(y))
        r_year = os.path.join(RAIN_ROOT, str(y))
        if not (os.path.isdir(t_year) and os.path.isdir(r_year)):
            print(f"[{y}] 温度或降雨年份目录不存在，跳过。")
            continue

        # 参考网格 & 掩膜
        t_any = find_any_tif(t_year)
        r_any = find_any_tif(r_year)
        if not t_any or not r_any:
            print(f"[{y}] 当年无温度或降雨tif，跳过。")
            continue
        inside_T, geoms_T, crs_T, transform_T = build_inside_mask_and_geoms(t_any, XJ_SHP)

        with rasterio.open(t_any) as ref:
            ref_H, ref_W = ref.height, ref.width
            ref_transform = ref.transform
            ref_crs = ref.crs
        ref_shape = (ref_H, ref_W)

        out_year_dir = os.path.join(output_root, str(y))
        os.makedirs(out_year_dir, exist_ok=True)

        # —— 每月处理 ——
        month_stats = {}  # 存储每月统计结果
        for m in range(1, 13):
            t_list = list_month_tifs(t_year, m)
            r_list = list_month_tifs(r_year, m)
            if not t_list or not r_list:
                print(f"[{y}] Month{m:02d} 无温度或降雨数据，跳过。")
                continue

            # 计算当月阈值
            thr_T, thr_R, info = compute_opt_thresholds_for_period(
                t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape,
                bins_T=OPT_BINS_T, bins_R=OPT_BINS_R,
                perc_high=OPT_PERC_HIGH, perc_low=OPT_PERC_LOW, perc_step=OPT_PERC_STEP,
                p_target=OPT_P_TARGET,
                op_T=opT, op_R=opR
            )

            # 保存该月阈值说明
            with open(os.path.join(out_year_dir, f"Month{m:02d}_OPT_thresholds_{tag}.txt"),
                      "w", encoding="utf-8") as fw:
                fw.write(f"[OPT 设置] p_target={OPT_P_TARGET}, "
                         f"T_search={'high-tail' if opT in ('>', '>=') else 'low-tail'}, "
                         f"R_search={'high-tail' if opR in ('>', '>=') else 'low-tail'}\n")
                fw.write(f"[选中节点] p_sel={info['p_sel']:.6f}, "
                         f"T_perc={info['perc_T']}%, R_perc={info['perc_R']}%\n")
                fw.write(f"[阈值(绝对值)] T_thr={thr_T}, R_thr={thr_R}\n")
                fw.write(f"[直方图分箱] T_bins={info['t_edges']}, R_bins={info['r_edges']}\n")

            # 处理逐日事件并计算持续时间
            daily_events, out_crs, out_transform = process_daily_compound_aligned(
                t_list, r_list, geoms_T,
                ref_transform, ref_crs, ref_shape,
                thr_T, thr_R, comp_T, comp_R, RESAMPLE_METHOD
            )

            # 计算持续性统计
            max_dur, total_dur, event_cnt = identify_continuous_events(daily_events)

            # 保存月度统计结果
            stats = {
                "max": max_dur,
                "total": total_dur,
                "count": event_cnt
            }
            month_stats[m] = (stats, out_crs, out_transform)

            # 输出月度结果
            for stat_name, arr in stats.items():
                out_month = os.path.join(out_year_dir,
                                         f"Month{m:02d}_{stat_name}Duration_{tag}_clip.tif")
                write_with_stats(out_month, arr.astype(np.uint16), out_crs, out_transform,
                                 dtype="uint16", nodata=nodata_u16)
            print(f"[{y}] 完成 Month{m:02d} 持续性统计")

            # 更新多年月度累计
            for stat_name in ["max", "total", "count"]:
                current_arr = stats[stat_name]
                if agg_month[m][stat_name] is None:
                    agg_month[m][stat_name] = current_arr.copy()
                else:
                    # 对于最大持续时间取最大值，其他取总和
                    if stat_name == "max":
                        agg_month[m][stat_name] = np.maximum(
                            agg_month[m][stat_name],
                            np.where(current_arr == nodata_u16, 0, current_arr)
                        )
                    else:
                        agg_month[m][stat_name] += np.where(
                            current_arr == nodata_u16, 0, current_arr
                        )

            if agg_crs is None:
                agg_crs, agg_transform = out_crs, out_transform

        # —— 全年统计 ——
        if month_stats:
            months_sorted = sorted(month_stats.keys())
            year_stats = {
                "max": None,
                "total": None,
                "count": None
            }

            # 合并月度数据计算年度统计
            all_daily_events = []
            for m in months_sorted:
                t_list = list_month_tifs(t_year, m)
                r_list = list_month_tifs(r_year, m)
                thr_T, thr_R, _ = compute_opt_thresholds_for_period(
                    t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape,
                    op_T=opT, op_R=opR
                )
                daily_events, _, _ = process_daily_compound_aligned(
                    t_list, r_list, geoms_T, ref_transform, ref_crs, ref_shape,
                    thr_T, thr_R, comp_T, comp_R, RESAMPLE_METHOD
                )
                all_daily_events.append(daily_events)

            # 合并为全年逐日数据
            year_daily_events = np.concatenate(all_daily_events, axis=0)

            # 计算年度持续性统计
            year_stats["max"], year_stats["total"], year_stats["count"] = identify_continuous_events(year_daily_events)

            # 保存年度结果
            for stat_name, arr in year_stats.items():
                out_year = os.path.join(out_year_dir,
                                        f"Year_{stat_name}Duration_{tag}_clip.tif")
                write_with_stats(out_year, arr.astype(np.uint16), agg_crs, agg_transform,
                                 dtype="uint16", nodata=nodata_u16)
            print(f"[{y}] 完成年度持续性统计")

            # 更新多年年度累计
            for stat_name in ["max", "total", "count"]:
                current_arr = year_stats[stat_name]
                if agg_year_total[stat_name] is None:
                    agg_year_total[stat_name] = current_arr.copy().astype(np.uint32)
                else:
                    if stat_name == "max":
                        agg_year_total[stat_name] = np.maximum(
                            agg_year_total[stat_name],
                            np.where(current_arr == nodata_u16, 0, current_arr)
                        )
                    else:
                        agg_year_total[stat_name] += np.where(
                            current_arr == nodata_u16, 0, current_arr
                        ).astype(np.uint32)

        # —— 四季统计 ——
        for sname, months in SEASONS.items():
            t_files, r_files = [], []
            for m in months:
                t_files += list_month_tifs(t_year, m)
                r_files += list_month_tifs(r_year, m)
            if not t_files or not r_files:
                print(f"[{y}] Season {sname} 无温度或降雨数据，跳过。")
                continue

            # 计算季节阈值
            thr_Ts, thr_Rs, infoS = compute_opt_thresholds_for_period(
                t_files, r_files, inside_T, ref_transform, ref_crs, ref_shape,
                op_T=opT, op_R=opR
            )

            # 处理季节内逐日事件
            daily_events, out_crs, out_transform = process_daily_compound_aligned(
                t_files, r_files, geoms_T,
                ref_transform, ref_crs, ref_shape,
                thr_Ts, thr_Rs, comp_T, comp_R, RESAMPLE_METHOD
            )

            # 计算季节性持续性统计
            season_stats = {}
            season_stats["max"], season_stats["total"], season_stats["count"] = identify_continuous_events(daily_events)

            # 保存季节结果
            for stat_name, arr in season_stats.items():
                out_season = os.path.join(out_year_dir,
                                          f"Season_{sname}_{stat_name}Duration_{tag}_clip.tif")
                write_with_stats(out_season, arr.astype(np.uint16), out_crs, out_transform,
                                 dtype="uint16", nodata=nodata_u16)
            print(f"[{y}] 完成季节 {sname} 持续性统计")

            # 更新多年季节累计
            for stat_name in ["max", "total", "count"]:
                current_arr = season_stats[stat_name]
                if agg_season[sname][stat_name] is None:
                    agg_season[sname][stat_name] = current_arr.copy()
                else:
                    if stat_name == "max":
                        agg_season[sname][stat_name] = np.maximum(
                            agg_season[sname][stat_name],
                            np.where(current_arr == nodata_u16, 0, current_arr)
                        )
                    else:
                        agg_season[sname][stat_name] += np.where(
                            current_arr == nodata_u16, 0, current_arr
                        )

    # ============ AllYears 汇总 ============
    all_dir = os.path.join(output_root, "AllYears")
    os.makedirs(all_dir, exist_ok=True)

    # 月度汇总
    for m in agg_month:
        stats = agg_month[m]
        if stats["max"] is None:
            continue
        for stat_name in ["max", "total", "count"]:
            outp = os.path.join(all_dir,
                                f"AllYears_Month{m:02d}_{stat_name}Duration_{tag}_clip.tif")
            write_with_stats(outp, stats[stat_name].astype(np.uint16),
                             agg_crs, agg_transform, dtype="uint16", nodata=nodata_u16)
        print(f"[AllYears] 完成月 {m:02d} 持续性汇总")

    # 季节汇总
    for sname in agg_season:
        stats = agg_season[sname]
        if stats["max"] is None:
            continue
        for stat_name in ["max", "total", "count"]:
            outp = os.path.join(all_dir,
                                f"AllYears_Season_{sname}_{stat_name}Duration_{tag}_clip.tif")
            write_with_stats(outp, stats[stat_name].astype(np.uint16),
                             agg_crs, agg_transform, dtype="uint16", nodata=nodata_u16)
        print(f"[AllYears] 完成季节 {sname} 持续性汇总")

    # 年度汇总
    if agg_year_total["max"] is not None:
        for stat_name in ["max", "total", "count"]:
            outp = os.path.join(all_dir,
                                f"AllYears_Year_{stat_name}Duration_{tag}_clip.tif")
            write_with_stats(outp, agg_year_total[stat_name].astype(np.uint16),
                             agg_crs, agg_transform, dtype="uint16", nodata=nodata_u16)
        print(f"[AllYears] 完成年度持续性汇总")


if __name__ == "__main__":
    process_compound_years()
