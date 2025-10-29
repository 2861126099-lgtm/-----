# -*- coding: utf-8 -*-
"""
新疆复合极端事件：像元级趋势 + 显著性（稳健版）
- 最近邻重采样；区外 NaN、区内 NaN→0（表示当年未发生）
- 斜率：Theil–Sen(默认) 或 OLS；单位 d/10a
- M–K：常数序列→p=1；SciPy NaN→回退原式（含 ties 修正）
- 阳性年数未达门槛→p=1（不显著）；仅“真缺年”写 NaN
- 写文件前强制删除旧文件；浮点 nodata=-9999，整型 nodata=255
- 输出：trend、mk_p、mk_sig5、trend_sig_class、valid_years、occ_years、const_series、mk_p_isnan
依赖：numpy, rasterio, geopandas, shapely, scipy
pip install numpy rasterio geopandas shapely scipy
"""

import os, glob, csv, math
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import geometry_mask
from rasterio.windows import Window
from rasterio.shutil import delete as rio_delete
import geopandas as gpd
from shapely.geometry import mapping
from scipy.stats import kendalltau, theilslopes

# ========================== 配 置 区 ==========================

EVENT_ROOTS = {
    "WW": r"E:\Pythondatadorenew\OPT\EndingForWW",
    "WD": r"E:\Pythondatadorenew\OPT\EndingForWD",
    "CW": r"E:\Pythondatadorenew\OPT\EndingForCW",
    "CD": r"E:\Pythondatadorenew\OPT\EndingForCD",
}

MODE = "Year"             # "Year" 或 "Season"
SEASON_NAME = "Spring"    # 仅当 MODE="Season" 时使用：Spring/Summer/Autumn/Winter

XJ_SHP = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"
OUT_ROOT = r"E:\Pythondatadorenew\TREND_FIXED"

# （可选）统一参考格网（保证四类事件完全对齐）。留空则用首幅影像为参考。
REF_GRID = ""  # 例如 r"E:\Pythondatadorenew\REF\XJ_1km_grid.tif"

# 趋势与显著性参数
USE_THEILSEN   = True     # True=Theil–Sen；False=OLS
ALPHA          = 0.05     # M-K 显著性阈值
MIN_VALID_YEARS= 5        # 最小有效年数（非 NaN）
MIN_OCC_YEARS  = 0        # 最小“阳性年”（>0 的年数）；若稀疏，先设0或5再视图像调整

# 分块尺寸（None=按图像内部块；或 (512,512)）
BLOCK_SHAPE = None

# ======================== 工 具 函 数 =========================

def discover_year_files(event_root, mode="Year", season=None):
    pairs = []
    for d in glob.glob(os.path.join(event_root, "*")):
        if os.path.isdir(d) and os.path.basename(d).isdigit():
            y = int(os.path.basename(d))
            if mode == "Year":
                pats = glob.glob(os.path.join(d, "Year_compound_*.tif"))
            else:
                pats = glob.glob(os.path.join(d, f"Season_{season}_compound_*.tif"))
            if pats:
                pats.sort(key=lambda p: (0 if "clip" in os.path.basename(p).lower() else 1, p))
                pairs.append((y, pats[0]))
    pairs.sort(key=lambda x: x[0])
    return pairs

def read_as_float(path):
    with rasterio.open(path) as src:
        arr = src.read(1)
        prof = src.profile
    arr = arr.astype(np.float32)
    # 通用 nodata
    if prof.get("nodata") is not None:
        arr[arr == prof["nodata"]] = np.nan
    # 常见计数 nodata=65535
    arr[arr >= 65530] = np.nan
    return arr, prof

def get_ref_profile(first_path):
    if REF_GRID and os.path.exists(REF_GRID):
        with rasterio.open(REF_GRID) as ref:
            return ref.profile
    with rasterio.open(first_path) as ref:
        return ref.profile

def reproject_to_ref(arr, src_profile, ref_profile, resampling=Resampling.nearest):
    """投影到参考格网；计数型用最近邻"""
    dst = np.full((ref_profile["height"], ref_profile["width"]), np.nan, dtype=np.float32)
    reproject(
        source=arr, destination=dst,
        src_transform=src_profile["transform"], src_crs=src_profile["crs"],
        dst_transform=ref_profile["transform"], dst_crs=ref_profile["crs"],
        src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling
    )
    return dst

def build_inside_mask(ref_profile, shp_path):
    H, W = ref_profile["height"], ref_profile["width"]
    transform, crs = ref_profile["transform"], ref_profile["crs"]
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        raise ValueError("新疆 shp 缺少 CRS")
    if gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    geoms = [mapping(geom) for geom in gdf.geometry if geom is not None]
    inside = geometry_mask(geoms, out_shape=(H, W), transform=transform, invert=True)
    return inside

def write_raster(out_path, arr, ref_profile, dtype="float32", nodata=None, compress="lzw"):
    """强删旧文件；浮点 nodata=-9999，整型 nodata=255；把 NaN 显式写 nodata"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    try:
        rio_delete(out_path)
    except Exception:
        try: os.remove(out_path)
        except Exception: pass

    profile = ref_profile.copy()
    profile.update(driver="GTiff", count=1, dtype=dtype,
                   height=arr.shape[0], width=arr.shape[1],
                   compress=compress, tiled=True)

    if dtype.startswith("float"):
        fill = -9999.0
    else:
        fill = 255
    if nodata is None:
        profile["nodata"] = fill
    else:
        profile["nodata"] = nodata
        fill = nodata

    out = np.array(arr)
    if np.issubdtype(out.dtype, np.floating):
        out = np.where(np.isfinite(out), out, fill).astype(np.float32)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(out.astype(dtype), 1)

# ------------------- 斜率与显著性（核心） --------------------

def slope_per_year(y, years):
    """返回 d/年；Theil–Sen 或 OLS；y、years 已按有效掩膜筛选"""
    if y.size < 3:
        return np.nan
    if USE_THEILSEN:
        s, _, _, _ = theilslopes(y, years)
        return float(s)
    # OLS
    xm = years.mean()
    denom = np.dot(years - xm, years - xm)
    if denom == 0: return np.nan
    return float(np.dot(years - xm, y - y.mean()) / denom)

def normal_cdf(z):
    return 0.5*(1.0 + math.erf(z / math.sqrt(2.0)))

def mk_z_pvalue(y):
    """Mann–Kendall 原式（含 ties 修正），y 已去 NaN"""
    n = y.size
    if n < 5: return np.nan, np.nan
    order = np.argsort(y)
    ranks = np.empty(n, dtype=np.int64); ranks[order] = np.arange(1, n+1)
    uniq, counts = np.unique(y, return_counts=True)
    if np.any(counts > 1):
        for v, c in zip(uniq, counts):
            if c > 1:
                m = (y == v)
                ranks[m] = int(round(ranks[m].mean()))
    S = np.sum(2*ranks - n - 1)
    tie_term = np.sum(counts*(counts-1)*(2*counts+5))
    varS = (n*(n-1)*(2*n+5) - tie_term) / 18.0
    if varS <= 0:
        return 0.0, 1.0
    if S > 0: z = (S - 1)/math.sqrt(varS)
    elif S < 0: z = (S + 1)/math.sqrt(varS)
    else: z = 0.0
    p = 2*(1.0 - normal_cdf(abs(z)))
    return z, p

def mk_pvalue_robust(y):
    """
    稳健 p 值：
      - 有效年数不足 → NaN（真缺年）
      - 常数序列     → p=1
      - SciPy NaN    → 回退 MK 原式
    传入的 y 已经是有效（非 NaN）的序列
    """
    if y.size < MIN_VALID_YEARS:
        return np.nan
    if np.max(y) == np.min(y):
        return 1.0
    tau, p = kendalltau(np.arange(y.size), y, nan_policy="omit", method="auto")
    if not np.isfinite(p):
        _, p2 = mk_z_pvalue(y)
        return float(p2)
    return float(p)

# -------------------------- 主 过 程 --------------------------

def run_one_event(event_name, event_root, mode="Year", season=None):
    pairs = discover_year_files(event_root, mode, season)
    if not pairs:
        print(f"[{event_name}] 未发现 {mode} 输入，跳过。")
        return

    years = np.array([y for y, _ in pairs], dtype=np.float64)

    ref_prof = get_ref_profile(pairs[0][1])
    ref_prof.update(count=1, dtype="float32", nodata=-9999.0, compress="lzw", tiled=True)

    inside_mask = build_inside_mask(ref_prof, XJ_SHP)
    H, W = ref_prof["height"], ref_prof["width"]

    tmp_dir = os.path.join(OUT_ROOT, f"{event_name}_{mode}_{season or 'ALL'}", "_aligned")
    os.makedirs(tmp_dir, exist_ok=True)

    # 对齐：最近邻 + 区外NaN/区内NaN→0
    index_csv = os.path.join(tmp_dir, "inputs_index.csv")
    with open(index_csv, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw); w.writerow(["year", "src_file", "aligned_file"])
        for y, fp in pairs:
            arr, prof = read_as_float(fp)
            arr_ref = reproject_to_ref(arr, prof, ref_prof, Resampling.nearest)
            arr_ref[~inside_mask] = np.nan
            arr_ref[np.isnan(arr_ref) & inside_mask] = 0.0
            out_fp = os.path.join(tmp_dir, f"{y}.tif")
            write_raster(out_fp, arr_ref, ref_prof, dtype="float32", nodata=-9999.0)
            w.writerow([y, fp, out_fp])

    # 准备窗口
    with rasterio.open(os.path.join(tmp_dir, f"{int(years[0])}.tif")) as ref:
        if BLOCK_SHAPE is None:
            windows = list(ref.block_windows(1)) or [((0,0), Window(0,0, ref.width, ref.height))]
        else:
            windows = []
            bh, bw = BLOCK_SHAPE
            for r0 in range(0, ref.height, bh):
                for c0 in range(0, ref.width, bw):
                    h = min(bh, ref.height - r0); w = min(bw, ref.width - c0)
                    windows.append(((0,0), Window(c0, r0, w, h)))

    out_dir = os.path.join(OUT_ROOT, f"{event_name}_{mode}_{season or 'ALL'}")
    os.makedirs(out_dir, exist_ok=True)

    slope_arr = np.full((H, W), np.nan, dtype=np.float32)
    mkp_arr   = np.full((H, W), np.nan, dtype=np.float32)
    mks_arr   = np.full((H, W), 255, dtype=np.uint8)

    # 诊断
    valid_years_all = np.zeros((H, W), dtype=np.uint16)
    occ_years_all   = np.zeros((H, W), dtype=np.uint16)
    const_series_all= np.zeros((H, W), dtype=np.uint8)
    p_isnan_all     = np.zeros((H, W), dtype=np.uint8)

    aligned_files = [os.path.join(tmp_dir, f"{int(y)}.tif") for y in years]
    for _, win in windows:
        r0, c0, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
        cube = np.zeros((len(aligned_files), h, w), dtype=np.float32)
        for i, f in enumerate(aligned_files):
            with rasterio.open(f) as src:
                cube[i] = src.read(1, window=win)

        T = cube.shape[0]
        flat = cube.reshape(T, -1)  # (T,N)
        N = flat.shape[1]

        # 诊断：有效年、阳性年、常数序列（std==0）
        valid = np.sum(np.isfinite(flat), axis=0)
        occ   = np.sum(flat > 0, axis=0)
        stdv  = np.nanstd(flat, axis=0)
        const_cols = (valid > 0) & np.isfinite(stdv) & (stdv == 0)

        valid_years_all[r0:r0+h, c0:c0+w] = valid.reshape(h, w).astype(np.uint16)
        occ_years_all[r0:r0+h, c0:c0+w]   = occ.reshape(h, w).astype(np.uint16)
        const_series_all[r0:r0+h, c0:c0+w]= const_cols.reshape(h, w).astype(np.uint8)

        # 斜率（d/年）→ ×10 成 d/10a
        slopes = np.full(N, np.nan, dtype=np.float64)
        if USE_THEILSEN:
            for j in range(N):
                y = flat[:, j]
                m = np.isfinite(y)
                if m.sum() >= 3:
                    slopes[j] = slope_per_year(y[m], years[m])
        else:
            # 向量化 OLS（无 NaN 的像元）
            mask_no_nan = ~np.isnan(flat).any(axis=0)
            if mask_no_nan.any():
                y = flat[:, mask_no_nan]
                xm = years.mean()
                denom = np.dot(years - xm, years - xm)
                slopes[mask_no_nan] = np.sum((years - xm)[:, None] * (y - y.mean(axis=0)), axis=0) / denom
            # 含 NaN 的逐像元
            idxs = np.where(~mask_no_nan)[0]
            for j in idxs:
                y = flat[:, j]
                m = np.isfinite(y)
                if m.sum() >= 3:
                    slopes[j] = slope_per_year(y[m], years[m])

        slope_arr[r0:r0+h, c0:c0+w] = (slopes * 10.0).reshape(h, w).astype(np.float32)

        # p 值：未达门槛→p=1；真缺年→NaN
        pvals = np.full(N, np.nan, dtype=np.float64)
        for j in range(N):
            y = flat[:, j]; m = np.isfinite(y)
            if m.sum() < MIN_VALID_YEARS:
                pvals[j] = np.nan                    # 真缺年
                continue
            if np.sum(y[m] > 0) < MIN_OCC_YEARS:
                pvals[j] = 1.0                       # 稀疏 → 不显著
                continue
            pvals[j] = mk_pvalue_robust(y[m])
        p_block = pvals.reshape(h, w).astype(np.float32)
        np.clip(p_block, 0.0, 1.0, out=p_block)
        mkp_arr[r0:r0+h, c0:c0+w] = p_block
        p_isnan_all[r0:r0+h, c0:c0+w] = (~np.isfinite(p_block)).astype(np.uint8)

        # 显著性掩膜（仅区外置 255）
        sig = np.where(np.isfinite(p_block) & (p_block < ALPHA), 1, 0).astype(np.uint8)
        sig[~inside_mask[r0:r0+h, c0:c0+w]] = 255
        mks_arr[r0:r0+h, c0:c0+w] = sig

    # —— 写出主结果 ——
    out_dir = os.path.join(OUT_ROOT, f"{event_name}_{mode}_{season or 'ALL'}")
    slope_out = os.path.join(out_dir, f"{event_name}_{mode}_{season or 'ALL'}_trend_d_per_10a.tif")
    mkp_out   = os.path.join(out_dir, f"{event_name}_{mode}_{season or 'ALL'}_mk_p.tif")
    mks_out   = os.path.join(out_dir, f"{event_name}_{mode}_{season or 'ALL'}_mk_sig{int(ALPHA*100)}.tif")
    write_raster(slope_out, slope_arr, ref_prof, dtype="float32", nodata=-9999.0)
    write_raster(mkp_out,   mkp_arr,   ref_prof, dtype="float32", nodata=-9999.0)
    write_raster(mks_out,   mks_arr,   ref_prof, dtype="uint8",  nodata=255)

    # 显著↑/显著↓/其他 分类图（1=增显著，2=减显著，0=其他，255=区外）
    cls = np.full((H, W), 0, dtype=np.uint8)
    inc = (np.isfinite(slope_arr) & np.isfinite(mkp_arr) & (slope_arr > 0) & (mkp_arr < ALPHA))
    dec = (np.isfinite(slope_arr) & np.isfinite(mkp_arr) & (slope_arr < 0) & (mkp_arr < ALPHA))
    cls[inc] = 1; cls[dec] = 2
    cls[~inside_mask] = 255
    cls_out = os.path.join(out_dir, f"{event_name}_{mode}_{season or 'ALL'}_trend_sig_class.tif")
    write_raster(cls_out, cls, ref_prof, dtype="uint8", nodata=255)

    # 诊断输出
    write_raster(os.path.join(out_dir, f"{event_name}_{mode}_{season or 'ALL'}_valid_years.tif"),
                 valid_years_all, ref_prof, dtype="uint16", nodata=0)
    write_raster(os.path.join(out_dir, f"{event_name}_{mode}_{season or 'ALL'}_occ_years.tif"),
                 occ_years_all, ref_prof, dtype="uint16", nodata=0)
    write_raster(os.path.join(out_dir, f"{event_name}_{mode}_{season or 'ALL'}_const_series.tif"),
                 const_series_all, ref_prof, dtype="uint8", nodata=255)
    write_raster(os.path.join(out_dir, f"{event_name}_{mode}_{season or 'ALL'}_mk_p_isnan.tif"),
                 p_isnan_all, ref_prof, dtype="uint8", nodata=255)

    print(f"[{event_name}] 斜率：{slope_out}")
    print(f"[{event_name}] p值：{mkp_out}；显著性：{mks_out}")
    print(f"[{event_name}] 分类：{cls_out}")
    print(f"[{event_name}] 诊断：valid/occ/const/p_isnan 四张已输出")

def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    for ev, root in EVENT_ROOTS.items():
        run_one_event(ev, root, MODE, SEASON_NAME if MODE=="Season" else None)

if __name__ == "__main__":
    main()
