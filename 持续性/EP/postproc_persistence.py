# -*- coding: utf-8 -*-
# postproc_persistence.py
import os
import numpy as np
from io_utils import read_as_float, save_raster_float, save_raster_u16, ensure_dir

# 可调参数
EP_QUANTILE = 0.90     # EP 分位（逐年 AM-Dur 的像元 P90）
PLOT_DPI = 300
SEASON_NAMES = ["Spring", "Summer", "Autumn", "Winter"]

# ========== 1) AM-Dur 多年平均 ==========
def make_amdur_mean(output_root: str, tag: str, years: list[int]):
    """从每年的 Year_maxDuration_{tag}_clip.tif 计算多年平均 AM-Dur，并保存为 GeoTIFF"""
    stacks, crs, transform = [], None, None
    for y in years:
        fp = os.path.join(output_root, str(y), f"Year_maxDuration_{tag}_clip.tif")
        if not os.path.exists(fp):
            print(f"[AM-Dur-Mean] 缺少：{fp}")
            continue
        a, crs, transform, _ = read_as_float(fp)
        stacks.append(a)
    if not stacks:
        print("[AM-Dur-Mean] 未找到任何年度 AM-Dur。")
        return None

    A = np.stack(stacks, axis=0)  # (Y,H,W)
    mean_map = np.nanmean(A, axis=0)
    out_dir = os.path.join(output_root, "AllYears")
    ensure_dir(out_dir)
    out_tif = os.path.join(out_dir, f"AllYears_Year_AMDurMean_{tag}_clip.tif")
    save_raster_float(out_tif, mean_map, crs, transform, nodata=-9999.0)
    print(f"[AM-Dur-Mean] 输出栅格：{out_tif}")
    # 简单出图（无需地理要素）
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6,5), dpi=PLOT_DPI)
        im = ax.imshow(mean_map, origin="upper")
        cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("Day")
        ax.set_title("AM-Dur Mean (years-mean of annual maximum duration)")
        ax.set_axis_off()
        out_png = out_tif.replace(".tif", ".png")
        fig.savefig(out_png, bbox_inches="tight", dpi=PLOT_DPI); plt.close(fig)
        print(f"[AM-Dur-Mean] 出图：{out_png}")
    except Exception as e:
        print(f"[AM-Dur-Mean] 出图失败：{e}")
    return out_tif

# ========== 2) 分季“持续次数”2×2 面板 ==========
def plot_season_count_panel(output_root: str, tag: str):
    """读取 AllYears_Season_{S}_countDuration_{tag}_clip.tif，绘制 2×2 面板"""
    import os
    import numpy as np
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[Season-Panel] 无法导入 matplotlib：{e}")
        return None

    arrs, vmaxs = [], []
    paths = []
    for s in SEASON_NAMES:
        fp = os.path.join(output_root, "AllYears", f"AllYears_Season_{s}_countDuration_{tag}_clip.tif")
        if not os.path.exists(fp):
            print(f"[Season-Panel] 缺少：{fp}")
            return None
        a, _, _, _ = read_as_float(fp)
        arrs.append(a); vmaxs.append(np.nanpercentile(a, 98)); paths.append(fp)
    vmax = np.nanmax(vmaxs)

    fig, axes = plt.subplots(2, 2, figsize=(9,7), dpi=PLOT_DPI)
    for ax, a, s in zip(axes.flat, arrs, SEASON_NAMES):
        im = ax.imshow(a, origin="upper", vmin=0, vmax=vmax, cmap="Greens")
        ax.set_title(f"{s} 持续事件次数")
        ax.set_axis_off()
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9); cb.set_label("Frequency")
    out_png = os.path.join(output_root, "AllYears", f"AllYears_Season_Count_panel_{tag}.png")
    fig.savefig(out_png, bbox_inches="tight", dpi=PLOT_DPI); plt.close(fig)
    print(f"[Season-Panel] 出图：{out_png}")
    return out_png

# ========== 3) EP 频次 + 覆盖度时间序列 ==========
def make_ep_from_yearly_amdur(output_root: str, tag: str, years: list[int],
                              q: float = EP_QUANTILE, clip_shp: str | None = None):
    """
    EP 定义（修正版）：
    - 仅在“至少某年 AM-Dur>0”的像元上计算分位阈值与年度判定；
    - 计算 Pq 时把 0 视为缺失（NaN），避免“全0像元”的阈值=0；
    - 年度判定要求 mat>0 且 mat>=阈值；
    - 若给出 clip_shp（新疆边界等），对 EP 频次与阈值栅格执行矢量裁剪 + crop=True。
    """
    import os, csv, numpy as np
    from io_utils import read_as_float, save_raster_float, save_raster_u16, ensure_dir

    stacks, crs, transform = [], None, None
    kept_years = []
    for y in years:
        fp = os.path.join(output_root, str(y), f"Year_maxDuration_{tag}_clip.tif")
        if not os.path.exists(fp):
            print(f"[EP] 缺少：{fp}")
            continue
        a, crs, transform, _ = read_as_float(fp)
        stacks.append(a); kept_years.append(y)
    if not stacks:
        print("[EP] 未找到年度 AM-Dur。")
        return None

    A = np.stack(stacks, axis=0)            # (Y,H,W)
    A_pos = np.where(A > 0, A, np.nan)      # 0 视为无事件
    valid = np.any(~np.isnan(A_pos), axis=0)  # 至少某年>0 才参与

    thr = np.nanpercentile(A_pos, q * 100.0, axis=0)  # 像元本地 Pq；全NaN像元→阈值NaN

    H, W = A.shape[1], A.shape[2]
    ep_freq = np.zeros((H, W), dtype=np.uint16)
    coverages = []
    for i in range(A.shape[0]):
        mat = A[i]
        ep = (mat > 0) & valid & (~np.isnan(thr)) & (mat >= thr)
        ep_freq += ep.astype(np.uint16)
        denom = np.count_nonzero(valid)
        coverages.append((np.count_nonzero(ep) / denom) if denom else 0.0)

    out_dir = os.path.join(output_root, "AllYears")
    ensure_dir(out_dir)
    # 先保存“未裁剪版”
    ep_tif_raw = os.path.join(out_dir, f"AllYears_EPfreq_fromYearAMDurP{int(q*100):02d}_{tag}_clip.tif")
    thr_tif_raw = os.path.join(out_dir, f"AllYears_AMDur_P{int(q*100):02d}_threshold_{tag}_clip.tif")
    save_raster_u16(ep_tif_raw, ep_freq, crs, transform, nodata=65535)
    save_raster_float(thr_tif_raw, thr.astype(np.float32), crs, transform, nodata=-9999.0)
    print(f"[EP] 频次（未裁剪）：{ep_tif_raw}")
    print(f"[EP] 阈值（未裁剪）：{thr_tif_raw}")

    # —— 可选：按 shapefile 裁剪并 crop 到紧边界 ——
    if clip_shp:
        try:
            import geopandas as gpd, rasterio, rasterio.mask
            geoms = gpd.read_file(clip_shp)
            with rasterio.open(ep_tif_raw) as src:
                geoms = geoms.to_crs(src.crs).geometry
                ep_arr, ep_transform = rasterio.mask.mask(src, geoms, crop=True, nodata=src.nodata)
                prof = src.profile; prof.update(height=ep_arr.shape[1], width=ep_arr.shape[2], transform=ep_transform)
                ep_tif = ep_tif_raw.replace(".tif", "_poly.tif")
                with rasterio.open(ep_tif, "w", **prof): src.write(ep_arr)
            with rasterio.open(thr_tif_raw) as src:
                geoms = geoms.to_crs(src.crs).geometry
                th_arr, th_transform = rasterio.mask.mask(src, geoms, crop=True, nodata=src.nodata)
                prof = src.profile; prof.update(height=th_arr.shape[1], width=th_arr.shape[2], transform=th_transform)
                thr_tif = thr_tif_raw.replace(".tif", "_poly.tif")
                with rasterio.open(thr_tif, "w", **prof): src.write(th_arr)
            print(f"[EP] 频次（裁剪）：{ep_tif}")
            print(f"[EP] 阈值（裁剪）：{thr_tif}")
        except Exception as e:
            print(f"[EP] 裁剪失败（继续使用未裁剪版）：{e}")

    # 覆盖度曲线 & CSV
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.2,3.6), dpi=PLOT_DPI)
        ax.plot(kept_years, np.array(coverages)*100.0, marker="o", lw=1.5)
        ax.set_xlabel("Year"); ax.set_ylabel("EP Coverage (%)"); ax.grid(True, alpha=0.35)
        out_png = os.path.join(out_dir, f"EP_Coverage_timeseries_P{int(q*100)}_{tag}.png")
        fig.savefig(out_png, bbox_inches="tight", dpi=PLOT_DPI); plt.close(fig)
        print(f"[EP] 覆盖度曲线：{out_png}")
    except Exception as e:
        print(f"[EP] 覆盖度曲线出图失败：{e}")

    csv_fp = os.path.join(out_dir, f"EP_Coverage_timeseries_P{int(q*100)}_{tag}.csv")
    with open(csv_fp, "w", newline="", encoding="utf-8") as fw:
        w = csv.writer(fw); w.writerow(["Year","Coverage"])
        for y, c in zip(kept_years, coverages): w.writerow([y, c])
    print(f"[EP] 覆盖度 CSV：{csv_fp}")

    return {"ep_freq": ep_tif_raw, "thr": thr_tif_raw, "coverage_png": out_png, "coverage_csv": csv_fp}
