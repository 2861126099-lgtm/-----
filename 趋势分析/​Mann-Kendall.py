# -*- coding: utf-8 -*-
"""
像元级趋势分析（线性坡度 d/10a + Mann–Kendall 显著性）
- 面向你“EndingForWW/WD/CW/CD/年/Year_compound_*.tif”的输出结构
- 自动裁剪到新疆省级边界，并与首幅参考栅格严格对齐
- 分块计算，避免一次性读入全部年份×全域

依赖：numpy, rasterio, geopandas, shapely
可选：scipy（加速 Kendall tau p 值），或 pymannkendall（功能完备但较慢）
pip install numpy rasterio geopandas shapely scipy pymannkendall
"""

import os, glob, csv, math
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import geometry_mask
from rasterio.windows import Window
import geopandas as gpd
from shapely.geometry import mapping

# ===================== 配置区：按需修改 =====================

# 你的四类事件结果根目录（即“四类事件.py”跑出来的目录结构）
EVENT_ROOTS = {
    "WW": r"E:\Pythondatadorenew\OPT\EndingForWW",
    "WD": r"E:\Pythondatadorenew\OPT\EndingForWD",
    "CW": r"E:\Pythondatadorenew\OPT\EndingForCW",
    "CD": r"E:\Pythondatadorenew\OPT\EndingForCD",
}

# 做“全年趋势”还是“季节趋势”
MODE = "Year"   # 取值："Year" 或 "Season"
SEASON_NAME = "Spring"  # 仅当 MODE="Season" 时使用：Spring/Summer/Autumn/Winter

# 新疆省级边界（建议为单面 Polygon / MultiPolygon；若多面也可）
XJ_SHP = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"

# 输出根目录
OUT_ROOT = r"E:\Pythondatadorenew\TREND"

# 显著性设置
DO_MK = True          # 是否计算 Mann–Kendall 显著性（可能耗时）
ALPHA = 0.05          # 显著性水平
MK_BACKEND = "scipy"  # "scipy" | "pymk" | "none"
# 注：scipy 的 kendalltau 在C层实现，速度较快；pymannkendall 更贴近文献，但纯Python较慢

# 分块尺寸（None 表示用数据内置块；也可手动指定如 512,512）
BLOCK_SHAPE = None  # (512, 512)

# nodata 约定（输入多为 uint16 频数；65535 通常为空）
NODATA_IN = 65535
NODATA_OUT_FLOAT = np.float32(np.nan)  # 输出趋势的 NaN
NODATA_OUT_U8 = np.uint8(255)          # 显著性 mask 的 nodata

# ===========================================================

SEASONS = {"Spring":[3,4,5], "Summer":[6,7,8], "Autumn":[9,10,11], "Winter":[12,1,2]}

def discover_year_files(event_root, mode="Year", season=None):
    """
    扫描某事件根目录下的逐年栅格，返回 [(year, filepath), ...]（按年份升序）
    期望目录：event_root/1981/Year_compound_*.tif 或 Season_{s}/...
    """
    pairs = []
    for d in glob.glob(os.path.join(event_root, "*")):
        if not os.path.isdir(d):
            continue
        base = os.path.basename(d)
        if not base.isdigit():
            continue
        year = int(base)
        if mode == "Year":
            pats = glob.glob(os.path.join(d, "Year_compound_*.tif"))
        else:
            assert season in SEASONS, "季节名不合法"
            pats = glob.glob(os.path.join(d, f"Season_{season}_compound_*.tif"))
        if not pats:
            continue
        # 优先取名字里带 clip 的（与你之前流程一致）
        pats.sort(key=lambda p: (0 if "clip" in os.path.basename(p).lower() else 1, p))
        pairs.append((year, pats[0]))
    pairs.sort(key=lambda x: x[0])
    return pairs

def build_inside_mask(ref_path, shp_path):
    with rasterio.open(ref_path) as ref:
        H, W = ref.height, ref.width
        transform = ref.transform
        crs = ref.crs
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        raise ValueError("新疆 shp 缺少 CRS")
    if gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    geoms = [mapping(geom) for geom in gdf.geometry if geom is not None]
    if not geoms:
        raise ValueError("新疆 shp 未读取到有效几何。")
    inside = geometry_mask(geoms, out_shape=(H, W), transform=transform, invert=True)
    return inside, geoms

def reproject_to_ref(arr, src_profile, ref_profile, resampling=Resampling.bilinear):
    """把单波段 arr 重投影到参考格网，返回 float32，保留 NaN"""
    dst = np.full((ref_profile["height"], ref_profile["width"]), np.nan, dtype=np.float32)
    reproject(
        source=arr,
        destination=dst,
        src_transform=src_profile["transform"],
        src_crs=src_profile["crs"],
        dst_transform=ref_profile["transform"],
        dst_crs=ref_profile["crs"],
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=resampling
    )
    return dst

def read_as_float(path):
    with rasterio.open(path) as src:
        arr = src.read(1)
        prof = src.profile
    arr = arr.astype(np.float32)
    if prof.get("nodata") is not None:
        arr[arr == prof["nodata"]] = np.nan
    # 兼容 65535
    arr[arr >= 65530] = np.nan
    return arr, prof

def write_raster(out_path, arr, ref_profile, dtype="float32", nodata=None, compress="lzw"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    profile = ref_profile.copy()
    profile.update(driver="GTiff", count=1, dtype=dtype, nodata=nodata,
                   height=arr.shape[0], width=arr.shape[1], compress=compress, tiled=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr.astype(dtype), 1)

# ---------- 趋势与显著性（像元时间序列 → 统计量） ----------
def ols_slope_per_year(y, years):
    """返回 d/年；y 允许含 NaN（会在外部预筛）"""
    x = years.astype(np.float64)
    xm = x.mean()
    # 只用 y 有效处的权重
    m = ~np.isnan(y)
    if m.sum() < 3:
        return np.nan
    xx = x[m] - xm
    yy = y[m] - np.nanmean(y[m])
    denom = np.dot(xx, xx)
    if denom == 0:
        return np.nan
    return float(np.dot(xx, yy) / denom)

def normal_cdf(z):
    # 双精度正态 CDF
    return 0.5*(1.0 + math.erf(z / math.sqrt(2.0)))

def mk_z_pvalue(y):
    """
    Mann–Kendall（原始版，正态近似），返回 z, p（双侧）
    - 采用 O(n log n) 的秩法（通过排序计数 ties 来修正方差）
    - 为避免 O(n^2) 对大规模像元爆炸，这里实现轻量版
    """
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = y.size
    if n < 5:
        return np.nan, np.nan
    # 计算 S：用排序后的秩差近似（避免显式两两比较）
    # 这里采用“第二种写法”：S = sum_{i} (2*R_i - n - 1)，R 为 y 的秩，降序为负
    # 注意 ties 的修正
    order = np.argsort(y)              # 升序
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(1, n+1)   # 1..n
    # 处理 ties：相等值赋平均秩
    uniq, idx_start, counts = np.unique(y, return_counts=True, return_index=True)
    if np.any(counts > 1):
        for v, c in zip(uniq, counts):
            if c > 1:
                msk = (y == v)
                avg = ranks[msk].mean()
                ranks[msk] = int(round(avg))
    S = np.sum(2*ranks - n - 1)
    # ties 修正后的 Var(S)
    tie_term = np.sum(counts*(counts-1)*(2*counts+5))
    varS = (n*(n-1)*(2*n+5) - tie_term) / 18.0
    if S > 0:
        z = (S - 1)/math.sqrt(varS)
    elif S < 0:
        z = (S + 1)/math.sqrt(varS)
    else:
        z = 0.0
    p = 2*(1.0 - normal_cdf(abs(z)))
    return z, p

def kendall_p_scipy(y):
    """优先用 scipy.stats.kendalltau（C实现），仅返回 p 值；失败则退回 mk_z_pvalue。"""
    try:
        from scipy.stats import kendalltau
        y = np.asarray(y, dtype=np.float64)
        m = np.isfinite(y)
        if m.sum() < 5:
            return np.nan
        _, p = kendalltau(np.arange(m.sum()), y[m], nan_policy="omit", method="auto")
        return float(p)
    except Exception:
        z, p = mk_z_pvalue(y)
        return p

def kendall_p_pymk(y):
    """用 pymannkendall（最贴近文献，但可能慢），失败退回 mk_z_pvalue。"""
    try:
        import pymannkendall as mk
        y = np.asarray(y, dtype=np.float64)
        m = np.isfinite(y)
        if m.sum() < 5:
            return np.nan
        res = mk.original_test(y[m], alpha=ALPHA)
        return float(res.p)
    except Exception:
        z, p = mk_z_pvalue(y)
        return p

def mk_pvalue(y):
    if MK_BACKEND.lower() == "scipy":
        return kendall_p_scipy(y)
    elif MK_BACKEND.lower() == "pymk":
        return kendall_p_pymk(y)
    else:
        return np.nan

# ---------- 主过程 ----------
def run_one_event(event_name, event_root, mode="Year", season=None):
    pairs = discover_year_files(event_root, mode, season)
    if not pairs:
        print(f"[{event_name}] 未发现可用 {mode} 栅格，跳过。")
        return
    years = np.array([y for y, _ in pairs], dtype=np.float64)

    # 参考格网（首幅）
    ref_path = pairs[0][1]
    with rasterio.open(ref_path) as ref:
        ref_prof = ref.profile
        ref_prof.update(count=1, nodata=np.nan, dtype="float32", compress="lzw", tiled=True)
        height, width = ref.height, ref.width

    # 新疆掩膜（按参考格网）
    inside_mask, geoms = build_inside_mask(ref_path, XJ_SHP)

    # 生成对齐且裁剪后的“临时对齐栅格”列表（内存映射：用路径重写更稳）
    tmp_dir = os.path.join(OUT_ROOT, f"{event_name}_{mode}_{season or 'ALL'}", "_aligned")
    os.makedirs(tmp_dir, exist_ok=True)

    index_csv = os.path.join(tmp_dir, "inputs_index.csv")
    with open(index_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw)
        w.writerow(["year", "src_file", "aligned_file"])
        for y, fp in pairs:
            arr, prof = read_as_float(fp)
            # 重投影到参考格网
            arr_ref = reproject_to_ref(arr, prof, ref_prof, Resampling.bilinear)
            # 应用新疆掩膜（外部置 NaN）
            arr_ref[~inside_mask] = arr_ref[~inside_mask]
            arr_ref[~inside_mask == False] = arr_ref[~inside_mask == False]  # no-op，仅为强调
            # 写出对齐文件
            out_fp = os.path.join(tmp_dir, f"{y}.tif")
            write_raster(out_fp, arr_ref, ref_prof, dtype="float32", nodata=np.nan)
            w.writerow([y, fp, out_fp])

    # 准备分块窗口
    with rasterio.open(os.path.join(tmp_dir, f"{pairs[0][0]}.tif")) as ref:
        if BLOCK_SHAPE is None:
            windows = list(ref.block_windows(1))
            if not windows:
                # 若没有内部块，则定义一个自定块
                windows = [((0,0), Window(0,0, ref.width, ref.height))]
        else:
            windows = []
            bh, bw = BLOCK_SHAPE
            for r0 in range(0, ref.height, bh):
                for c0 in range(0, ref.width, bw):
                    h = min(bh, ref.height - r0)
                    w = min(bw, ref.width - c0)
                    windows.append(((0,0), Window(c0, r0, w, h)))

    slope_out = os.path.join(OUT_ROOT, f"{event_name}_{mode}_{season or 'ALL'}",
                             f"{event_name}_{mode}_{season or 'ALL'}_trend_d_per_10a.tif")
    mkp_out   = os.path.join(OUT_ROOT, f"{event_name}_{mode}_{season or 'ALL'}",
                             f"{event_name}_{mode}_{season or 'ALL'}_mk_p.tif")
    mks_out   = os.path.join(OUT_ROOT, f"{event_name}_{mode}_{season or 'ALL'}",
                             f"{event_name}_{mode}_{season or 'ALL'}_mk_sig{int(ALPHA*100)}.tif")
    os.makedirs(os.path.dirname(slope_out), exist_ok=True)

    # 预创建输出（便于窗口写入）
    slope_arr = np.full((height, width), np.nan, dtype=np.float32)
    mkp_arr   = np.full((height, width), np.nan, dtype=np.float32) if DO_MK else None
    mks_arr   = np.full((height, width), NODATA_OUT_U8, dtype=np.uint8) if DO_MK else None

    # 分块计算
    aligned_files = [os.path.join(tmp_dir, f"{y}.tif") for y in years.astype(int)]
    for _, win in windows:
        r0, c0, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
        # 堆叠该窗口的时间序列：shape (T, h, w)
        cube = np.zeros((len(aligned_files), h, w), dtype=np.float32)
        for i, f in enumerate(aligned_files):
            with rasterio.open(f) as src:
                arr = src.read(1, window=win)
                cube[i] = arr
        # 把外部非新疆区域（NaN）保持为 NaN
        # 计算 slope（d/年）→ ×10 成 d/10a
        # 向量化：按像元拉直
        T = cube.shape[0]
        flat = cube.reshape(T, -1)  # (T, N)
        # 对每个像元做 OLS：手写矢量化（最小二乘）
        x = years
        xm = x.mean()
        xx = (x - xm)
        denom = np.dot(xx, xx)
        # 对 NaN 需要逐像元掩膜；简单起见，对 NaN 过多的像元单独循环（数量少）
        slope_block = np.full(flat.shape[1], np.nan, dtype=np.float32)
        # 先处理“无 NaN”的像元（加速）
        mask_no_nan = ~np.isnan(flat).any(axis=0)
        if mask_no_nan.any():
            y = flat[:, mask_no_nan]
            yy = y - y.mean(axis=0, keepdims=True)
            slope_block[mask_no_nan] = (xx[:, None]*yy).sum(axis=0) / denom

        # 再处理“含 NaN”的像元
        idxs = np.where(~mask_no_nan)[0]
        for j in idxs:
            y = flat[:, j]
            m = np.isfinite(y)
            if m.sum() < 3:
                continue
            xx_j = xx[m]; yy_j = y[m] - y[m].mean()
            denom_j = float(np.dot(xx_j, xx_j))
            if denom_j == 0.0:
                continue
            slope_block[j] = float(np.dot(xx_j, yy_j) / denom_j)

        slope_block = (slope_block * 10.0).astype(np.float32)  # d/10a
        slope_arr[r0:r0+h, c0:c0+w] = slope_block.reshape(h, w)

        if DO_MK:
            # MK p 值（可能耗时）：仅对有效像元做
            p_block = np.full(flat.shape[1], np.nan, dtype=np.float32)
            valid_idxs = np.where(np.isfinite(flat).sum(axis=0) >= 5)[0]
            for j in valid_idxs:
                p_block[j] = mk_pvalue(flat[:, j])
            p_block = p_block.reshape(h, w).astype(np.float32)
            mkp_arr[r0:r0+h, c0:c0+w] = p_block
            sig = np.where(np.isfinite(p_block) & (p_block < ALPHA), 1, 0).astype(np.uint8)
            # 非数据区设 nodata
            sig[~np.isfinite(cube).any(axis=0)] = NODATA_OUT_U8
            mks_arr[r0:r0+h, c0:c0+w] = sig

    # 写出
    write_raster(slope_out, slope_arr, ref_prof, dtype="float32", nodata=np.nan)
    if DO_MK:
        write_raster(mkp_out, mkp_arr, ref_prof, dtype="float32", nodata=np.nan)
        write_raster(mks_out, mks_arr, ref_prof, dtype="uint8", nodata=NODATA_OUT_U8)
    print(f"[{event_name}] 完成趋势：{slope_out}")
    if DO_MK:
        print(f"[{event_name}] 完成显著性：{mks_out}；p 值：{mkp_out}")

def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    for ev, root in EVENT_ROOTS.items():
        run_one_event(ev, root, MODE, SEASON_NAME if MODE=="Season" else None)

if __name__ == "__main__":
    main()
