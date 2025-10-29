# -*- coding: utf-8 -*-
"""
复合事件（T 条件 ∧ R 条件） — 使用 OPT 方法由目标发生率 P 自适应确定阈值
1981–2020 年批处理：
  1) 各自按月/季/年进行阈值搜索的数据聚合，但事件仍按“逐日 AND”判定与计数
  2) 复合判断时将降雨重采样到温度参考网格，再与温度进行 AND 组合
  3) 仅输出【最大连续持续天数】图（月/季/年），并在 AllYears 输出多年最大值

依赖：numpy, rasterio, geopandas, shapely
pip install numpy rasterio geopandas shapely
论文方法参考：Zhao et al. (2025) Environ. Res. Lett. 20, 024048

本版本支持四类事件（EVENT_MODE）：
  "WW": 暖湿 (T 高 ∧ R 高)      "WD": 暖干 (T 高 ∧ R 低)
  "CW": 冷湿 (T 低 ∧ R 高)      "CD": 冷低 (T 低 ∧ R 低)
也可直接用 TEMP_OPERATOR / RAIN_OPERATOR 指定 >, >=, <, <= 的任意组合。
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
from rasterio.windows import transform
# =============== 配置区（便于后续修改） ===============
TEMP_ROOT = r"E:\Pythondatadorenew\1980-2020T"
RAIN_ROOT = r"E:\Pythondatadorenew\1980-2020R"
# OUTPUT_ROOT 会在下方根据 EVENT_MODE 自动拼接子目录；也可直接指定绝对路径覆盖
OUTPUT_ROOT_BASE = r"E:\Pythondatadorenew\OPTD\WD"
XJ_SHP = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"

YEAR_START = 1981
YEAR_END = 2020

# 事件发生率（目标 P）：例如 0.01 表示 1%
OPT_P_TARGET = 0.01

# OPT 搜索网格设置（按论文建议：两变量 P100→P80；步长可 0.5~2% 之间折中）
OPT_PERC_HIGH = 100.0
OPT_PERC_LOW = 80.0
OPT_PERC_STEP = 1.0  # 越小越精细，但计算量更大

# 当比较符为 "<" 或 "<=" 时，百分位搜索走低端区间（0 → 此上限，单位 %）
OPT_LOWTAIL_MAX = 20.0  # 低端搜索上限：10–20% 常用

# 直方图分箱（值域 → 2D 联合直方图所用 bins；越大越精细，计算/内存越大）
OPT_BINS_T = 512
OPT_BINS_R = 512

# ========== 事件模式（四选一）==========
# "WW": T 高 ∧ R 高；"WD": T 高 ∧ R 低；"CW": T 低 ∧ R 高；"CD": T 低 ∧ R 低
EVENT_MODE = "WD"  # ← 默认“暖干”。改成 "WW" / "CW" / "CD" 可切换其它三类

# 若想完全手动指定比较符，设置下面两行（并把 EVENT_MODE 设为 None）：
# 比较符：">", ">=", "<", "<="
# TEMP_OPERATOR = ">"
# RAIN_OPERATOR = "<="

# 重采样方法（复合判断时把降雨对齐到温度网格）：'nearest' / 'bilinear' / 'cubic'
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
    """
    根据比较符生成搜索用的百分位序列：
      - '>' 或 '>=' ：高端 → 例如 100, 99, ..., 80
      - '<' 或 '<=' ：低端 → 例如 0, 1, 2, ..., lowtail_max
    """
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
    # 注意：这里的 inside_mask 是在 *参考网格* 上的
    inside_mask = geometry_mask(geoms, out_shape=(h, w), transform=transform, invert=True)
    return inside_mask, geoms, crs, transform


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


# ------------------ OPT：构建联合直方图 & 最优路径选阈值 ------------------
# ... (OPT 辅助函数 _first_pass_minmax, _build_hist2d, _percentile_indices_from_hist1d,
#      _cum2d_by_ops, _build_P_matrix_from_hist2d, _dp_optimal_path, compute_opt_thresholds_for_period 保持不变)
def _first_pass_minmax(t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape):
    """两轮遍历中的第一轮：在新疆掩膜内统计 T/R 的全期 vmin/vmax（用于固定分箱）"""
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
    # 若极端值一致，放宽一个极小范围避免直方图边界退化
    if tmin == tmax: tmax = tmin + 1e-6
    if rmin == rmax: rmax = rmin + 1e-6
    return (tmin, tmax), (rmin, rmax)


def _build_hist2d(t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape, t_edges, r_edges):
    """第二轮：在固定分箱上累计 2D 联合直方图（时空联合样本：天×像元）"""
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
    """
    给定 1D 计数（按值域升序分箱），返回多个百分位对应的“分箱下标”（用于阈值取边界）。
    百分位 p 定义：有 p% 样本 ≤ 阈值。
    """
    csum = np.cumsum(hist_counts)  # 升序
    idxs = []
    for p in perc_list:
        target = total_count * (p / 100.0)
        idx = int(np.searchsorted(csum, target, side="left"))
        if idx >= len(hist_counts):
            idx = len(hist_counts) - 1
        idxs.append(idx)
    return np.array(idxs, dtype=np.int64)


def _cum2d_by_ops(hist2d, opT, opR):
    """
    按比较符在两个轴上做累计计数：
      - 轴0对应温度T，轴1对应降雨R
      - T 为 "≥" 方向 → 轴0后缀和；T 为 "≤" 方向 → 轴0前缀和
      - R 为 "≥" 方向 → 轴1后缀和；R 为 "≤" 方向 → 轴1前缀和
    返回：counts(i,j) = # { T op_T t_i 且 R op_R r_j }
    """
    A = hist2d.astype(np.int64)
    A = (A[::-1, :].cumsum(0)[::-1, :] if opT in (">", ">=") else A.cumsum(0))
    A = (A[:, ::-1].cumsum(1)[:, ::-1] if opR in (">", ">=") else A.cumsum(1))
    return A


def _build_P_matrix_from_hist2d(hist2d, idx_T, idx_R, op_T, op_R):
    """
    通用版：P[i,j] = Pr{ T op_T t_thr_i 且 R op_R r_thr_j }
    先按比较符做二维累计，再抽取索引网格。
    """
    total = hist2d.sum()
    cum2d = _cum2d_by_ops(hist2d, op_T, op_R)
    P = cum2d[idx_T[:, None], idx_R[None, :]] / float(total)
    return P


def _dp_optimal_path(P):
    """
    论文式(2)的动态规划：在只能“向右或向下”的所有最短路径中，挑选路径上 P 值和最大者，并回溯路径。
    返回：路径上的 (i,j) 索引列表（从起点到终点）。
    """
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

    # 回溯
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
    """
    基于 OPT，以“天×像元”的联合样本发生率为目标，搜索 T/R 的最优百分位阈值组合。
    支持 op_T/op_R 为 '>', '>=', '<', '<=' 的任意组合。
    返回：thr_T_abs, thr_R_abs, info_dict
    """
    # 1) 两轮遍历：先取值域、再联合直方图
    (tmin, tmax), (rmin, rmax) = _first_pass_minmax(t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape)
    t_edges = np.linspace(tmin, tmax, bins_T + 1, dtype=np.float64)
    r_edges = np.linspace(rmin, rmax, bins_R + 1, dtype=np.float64)
    hist2d, total = _build_hist2d(t_list, r_list, inside_T, ref_transform, ref_crs, ref_shape, t_edges, r_edges)

    # 2) 1D 直方图及“百分位→分箱下标”映射
    hist_T = hist2d.sum(axis=1)  # T 的 1D 计数（按升序边界）
    hist_R = hist2d.sum(axis=0)  # R 的 1D 计数

    perc_T = _make_percentile_grid(op_T, perc_high, perc_low, perc_step)
    perc_R = _make_percentile_grid(op_R, perc_high, perc_low, perc_step)

    idx_T = _percentile_indices_from_hist1d(hist_T, total, perc_T)
    idx_R = _percentile_indices_from_hist1d(hist_R, total, perc_R)

    # 3) 通用 P 矩阵 + 最优路径
    Pmat = _build_P_matrix_from_hist2d(hist2d, idx_T, idx_R, op_T, op_R)
    path = _dp_optimal_path(Pmat)

    # 4) 贴近目标发生率 p_target 的节点
    P_path = np.array([Pmat[i, j] for (i, j) in path], dtype=np.float64)
    k = int(np.argmin(np.abs(P_path - p_target)))
    i_sel, j_sel = path[k]
    p_sel = float(Pmat[i_sel, j_sel])

    # 5) 取分箱左边界为绝对阈值近似（若需更精细可做箱内插值）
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


# ------------------ 【核心修改】计算最大连续持续天数 ------------------
# ------------------ 【核心修改】计算最大连续持续天数 ------------------
# ------------------ 【核心修改】计算最大连续持续天数 ------------------
def accumulate_month_compound_aligned(tif_temp_list, tif_rain_list, geoms_T,
                                      ref_transform_T, ref_crs_T, ref_shape_T,
                                      thr_T, thr_R, comp_T, comp_R, resampling):
    """
    将降雨重采样到温度参考网格；做 AND 判定事件；
    功能：计算该时间段内每个像元的【最大连续持续天数】。
    """
    # 假设 transform 函数已从 rasterio.windows 导入

    n = min(len(tif_temp_list), len(tif_rain_list))
    if len(tif_temp_list) != len(tif_rain_list):
        print(f"[警告] 温度与降雨天数不一致：T={len(tif_temp_list)}, R={len(tif_rain_list)}，按最小 {n} 对齐。")

    H, W = ref_shape_T
    nodata_u8 = np.uint8(255)
    nodata_u16 = np.uint16(65535)

    # 初始化：最大持续天数（结果）、当前持续天数
    max_consecutive_days = None  # 在全区(H, W)上记录的最大值
    current_consecutive_days = np.zeros((H, W), dtype=np.uint16)

    # 初始化裁剪结果的几何信息
    out_transform = ref_transform_T
    out_crs = ref_crs_T

    # 仅用于获取 profile 模板，用于 MemoryFile
    try:
        tsrc_profile = rasterio.open(tif_temp_list[0]).profile.copy()
    except IndexError:
        raise ValueError("tif_temp_list 为空，无法获取参考栅格 Profile。")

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

            # 1. 重采样到参考网格
            at_ref = reproject_to_ref(
                at, tsrc.transform, tsrc.crs,
                (H, W), ref_transform_T, ref_crs_T, _rs_method(RESAMPLE_METHOD)
            )
            ar_ref = reproject_to_ref(
                ar, rsrc.transform, rsrc.crs,
                (H, W), ref_transform_T, ref_crs_T, _rs_method(RESAMPLE_METHOD)
            )

            # 2. 逐日复合事件判定 (True/False)
            bt = comp_T(at_ref, thr_T)
            br = comp_R(ar_ref, thr_R)
            # 复合事件发生，且 T/R 均有有效数据
            event_happened = (bt & br) & (~np.isnan(at_ref)) & (~np.isnan(ar_ref))

            # 3. 持续性累加：事件发生的像元 +1，否则清零
            current_consecutive_days = np.where(event_happened,
                                                current_consecutive_days + 1,
                                                0)

            # 4. 首次确定裁剪后的几何信息和有效掩膜
            if max_consecutive_days is None:
                # 使用全 1 的掩膜来确定裁剪后的几何和 NoData 区域
                profile_bin = tsrc_profile.copy()
                profile_bin.update(dtype="uint8", count=1, nodata=nodata_u8,
                                   height=H, width=W, transform=ref_transform_T, crs=ref_crs_T)

                with MemoryFile() as memfile:
                    with memfile.open(**profile_bin) as mem:
                        # mask 返回：(裁剪后的数组, 窗口对象)
                        _, window = mask(mem, geoms_T, crop=True, filled=True, nodata=int(nodata_u8))

                # 【修复 1/2】使用导入的 transform 函数计算新的 transform
                out_transform = transform(window, ref_transform_T)
                out_crs = ref_crs_T  # CRS 不变

                # 首次初始化最大持续天数数组
                max_consecutive_days = current_consecutive_days.copy()

            # 5. 在全区 (H, W) 上更新最大持续天数
            else:
                max_consecutive_days = np.maximum(max_consecutive_days, current_consecutive_days)

    # 6. 循环结束后，对最终的 max_consecutive_days 进行裁剪和 NoData 赋值
    if max_consecutive_days is None:
        raise ValueError("没有有效数据用于持续性计算。")

    # 为了与原代码保持一致的裁剪输出结果，使用 mask/MemoryFile 再次对最终结果进行裁剪，
    # 确定其 NoData 区域和最终几何。
    profile_u16 = tsrc_profile.copy()
    profile_u16.update(dtype="uint16", count=1, nodata=nodata_u16,
                       height=H, width=W, transform=ref_transform_T, crs=ref_crs_T)

    with MemoryFile() as memfile:
        with memfile.open(**profile_u16) as mem:
            mem.write(max_consecutive_days.astype(np.uint16), 1)
            # mask 返回：(裁剪后的数组, 窗口对象)
            clipped_result_arr, window = mask(mem, geoms_T, crop=True, filled=True, nodata=int(nodata_u16))

    # 【修复 2/2】使用导入的 transform 函数计算新的 transform
    out_transform = transform(window, ref_transform_T)
    out_crs = ref_crs_T

    max_consecutive_days_clip = clipped_result_arr[0].astype(np.uint16)

    return max_consecutive_days_clip, out_crs, out_transform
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
    # 【修改】将输出目录改为 MaxDuration
    sub = {"WW": "MaxDuration_WW", "WD": "MaxDuration_WD", "CW": "MaxDuration_CW", "CD": "MaxDuration_CD"}[mode]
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
        output_root = os.path.join(OUTPUT_ROOT_BASE, "MaxDuration_Custom")

    comp_T = _make_comparator(opT)
    comp_R = _make_comparator(opR)

    tag = f"OPT_P{int(round(OPT_P_TARGET * 10000)):04d}_" \
          f"T{_op_to_tag(opT)}_R{_op_to_tag(opR)}"

    # 多年累计：记录多年中，每个像元在该月/季/年出现过的【最大持续天数】
    agg_month_max_dur = {m: None for m in range(1, 13)}
    agg_season_max_dur = {sn: None for sn in SEASONS.keys()}
    agg_year_max_dur = None  # 40年所有年份中出现过的最大持续天数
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
        _inside_R, _, _, _ = build_inside_mask_and_geoms(r_any, XJ_SHP)  # 仅为对齐完整性，此处未用

        with rasterio.open(t_any) as ref:
            ref_H, ref_W = ref.height, ref.width
            ref_transform = ref.transform
            ref_crs = ref.crs
        ref_shape = (ref_H, ref_W)

        out_year_dir = os.path.join(output_root, str(y))
        os.makedirs(out_year_dir, exist_ok=True)

        # —— 每月 ——（用 OPT 求该月阈值 → 再逐日 AND 计数最大持续天数）
        month_durations = {}
        for m in range(1, 13):
            t_list = list_month_tifs(t_year, m)
            r_list = list_month_tifs(r_year, m)
            if not t_list or not r_list:
                print(f"[{y}] Month{m:02d} 无温度或降雨数据，跳过。")
                continue

            # 1. OPT 计算阈值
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

            # 2. 计算最大持续天数
            max_dur_m, out_crs, out_transform = accumulate_month_compound_aligned(
                t_list, r_list, geoms_T,
                ref_transform, ref_crs, ref_shape,
                thr_T, thr_R, comp_T, comp_R, RESAMPLE_METHOD
            )
            out_month = os.path.join(out_year_dir, f"Month{m:02d}_max_duration_{tag}_clip.tif")
            write_with_stats(out_month, max_dur_m.astype(np.uint16), out_crs, out_transform,
                             dtype="uint16", nodata=nodata_u16)
            month_durations[m] = (max_dur_m, out_crs, out_transform)
            print(f"[{y}] 完成 Month{m:02d} → {out_month} (最大持续天数)")

            # 3. 多年月累计（Years x Month）：取最大值
            if agg_month_max_dur[m] is None:
                agg_month_max_dur[m] = max_dur_m.copy()
            else:
                if agg_month_max_dur[m].shape != max_dur_m.shape:
                    raise ValueError(f"AllYears 月 {m:02d} 栅格尺寸不一致。")

                # 在非 NoData 区域取 Max(当前年份, 累计最大值)
                agg_month_max_dur[m] = np.where(max_dur_m == nodata_u16, agg_month_max_dur[m],
                                                np.where(agg_month_max_dur[m] == nodata_u16, max_dur_m,
                                                         np.maximum(agg_month_max_dur[m], max_dur_m)))

            if agg_crs is None:
                agg_crs, agg_transform = out_crs, out_transform

        # —— 全年汇总 ——（取该年所有月份结果中的最大值）
        if month_durations:
            months_sorted = sorted(month_durations.keys())
            year_max_dur = None
            mask_valid = None
            for m in months_sorted:
                arr = month_durations[m][0]
                # 记录有效像元掩膜（假设所有月的掩膜相同）
                if mask_valid is None:
                    mask_valid = (arr != nodata_u16)

                if year_max_dur is None:
                    year_max_dur = np.where(arr == nodata_u16, 0, arr).astype(np.uint16)
                else:
                    # 全年最大持续天数 = Max(各月最大持续天数)
                    year_max_dur = np.maximum(year_max_dur, np.where(arr == nodata_u16, 0, arr).astype(np.uint16))

            # 重新应用 NoData 掩膜
            if mask_valid is not None:
                year_max_dur[~mask_valid] = nodata_u16

            out_year = os.path.join(out_year_dir, f"Year_max_duration_{tag}_clip.tif")
            write_with_stats(out_year, year_max_dur.astype(np.uint16), agg_crs, agg_transform,
                             dtype="uint16", nodata=nodata_u16)
            print(f"[{y}] 完成年汇总 → {out_year} (年内最大持续天数)")

            # 多年累计（AllYears x Year）：取最大值
            if agg_year_max_dur is None:
                agg_year_max_dur = year_max_dur.astype(np.uint16).copy()
            else:
                # 在非 NoData 区域取 Max(当前年份, 累计最大值)
                agg_year_max_dur = np.where(year_max_dur == nodata_u16, agg_year_max_dur,
                                            np.where(agg_year_max_dur == nodata_u16, year_max_dur,
                                                     np.maximum(agg_year_max_dur, year_max_dur)))

        # —— 四季 ——（为每个季节重新用 OPT 求阈值 → 再逐日 AND 计数最大持续天数）
        for sname, months in SEASONS.items():
            t_files, r_files = [], []
            for m in months:
                t_files += list_month_tifs(t_year, m)
                r_files += list_month_tifs(r_year, m)
            if not t_files or not r_files:
                print(f"[{y}] Season {sname} 无温度或降雨数据，跳过。")
                continue

            # 1. OPT 计算阈值
            thr_Ts, thr_Rs, infoS = compute_opt_thresholds_for_period(
                t_files, r_files, inside_T, ref_transform, ref_crs, ref_shape,
                bins_T=OPT_BINS_T, bins_R=OPT_BINS_R,
                perc_high=OPT_PERC_HIGH, perc_low=OPT_PERC_LOW, perc_step=OPT_PERC_STEP,
                p_target=OPT_P_TARGET,
                op_T=opT, op_R=opR
            )

            # 2. 计算最大持续天数
            max_dur_s, out_crs, out_transform = accumulate_month_compound_aligned(
                t_files, r_files, geoms_T,
                ref_transform, ref_crs, ref_shape,
                thr_Ts, thr_Rs, comp_T, comp_R, RESAMPLE_METHOD
            )
            out_season = os.path.join(out_year_dir, f"Season_{sname}_max_duration_{tag}_clip.tif")
            write_with_stats(out_season, max_dur_s.astype(np.uint16), out_crs, out_transform,
                             dtype="uint16", nodata=nodata_u16)
            print(f"[{y}] 完成季节 {sname} → {out_season} (最大持续天数)")

            # 3. 多年累计（Years x Season）：取最大值
            if agg_season_max_dur[sname] is None:
                agg_season_max_dur[sname] = max_dur_s.copy()
            else:
                if agg_season_max_dur[sname].shape != max_dur_s.shape:
                    raise ValueError(f"AllYears 季 {sname} 栅格尺寸不一致。")

                # 在非 NoData 区域取 Max(当前年份, 累计最大值)
                agg_season_max_dur[sname] = np.where(max_dur_s == nodata_u16, agg_season_max_dur[sname],
                                                     np.where(agg_season_max_dur[sname] == nodata_u16, max_dur_s,
                                                              np.maximum(agg_season_max_dur[sname], max_dur_s)))

    # ============ AllYears 汇总 (Years x Period 的最大持续天数) ============
    all_dir = os.path.join(output_root, "AllYears")
    os.makedirs(all_dir, exist_ok=True)

    # AllYears x Month
    for m, arr in agg_month_max_dur.items():
        if arr is None:
            continue
        outp = os.path.join(all_dir, f"AllYears_Month{m:02d}_max_duration_{tag}_clip.tif")
        write_with_stats(outp, arr.astype(np.uint16), agg_crs, agg_transform,
                         dtype="uint16", nodata=np.uint16(65535))
        print(f"[AllYears] 月 {m:02d} → {outp} (40年该月的最大持续天数)")

    # AllYears x Season
    for sname, arr in agg_season_max_dur.items():
        if arr is None:
            continue
        outp = os.path.join(all_dir, f"AllYears_Season_{sname}_max_duration_{tag}_clip.tif")
        write_with_stats(outp, arr.astype(np.uint16), agg_crs, agg_transform,
                         dtype="uint16", nodata=np.uint16(65535))
        print(f"[AllYears] 季 {sname} → {outp} (40年该季节的最大持续天数)")

    # AllYears x Year
    if agg_year_max_dur is not None:
        outp = os.path.join(all_dir, f"AllYears_Year_max_duration_{tag}_clip.tif")
        write_with_stats(outp, agg_year_max_dur.astype(np.uint16), agg_crs, agg_transform,
                         dtype="uint16", nodata=np.uint16(65535))
        print(f"[AllYears] 全年 → {outp} (40年内出现过的最大持续天数)")


if __name__ == "__main__":
    process_compound_years()