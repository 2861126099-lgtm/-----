# -*- coding: utf-8 -*-
"""
极端事件趋势出图一体化脚本
- 生成：斜率+显著性叠加主图（PNG）
- 生成：趋势显著性分类栅格（TIF）+ 预览（PNG）
- 导出：全区统计 CSV（显著增/减/非显著/不变）
- 可选：分自然区划统计 CSV + 分区柱状图（PNG）
- 支持批量事件：例如 WW / WD / CW / CD / 单因子

依赖：numpy rasterio geopandas matplotlib pandas
pip install numpy rasterio geopandas matplotlib pandas
"""

import os
import warnings
import numpy as np
import rasterio
from rasterio.features import geometry_mask
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import geopandas as gpd
import pandas as pd

# ---------------------------------------------------------------------
# ① 必填区：把你的输入路径填这里（可多个事件批量）
# 每个事件三件套：trend（斜率，单位建议：次/10a 或 d/10a）
#                 sig5（显著性掩膜，显著=1；若你的文件是255/0，脚本会自动识别）
#                 p（p值，可留空 None）
INPUTS = {
    "CD": {
        "trend": r"E:\Pythondatadorenew\TREND\CD_Year_ALL\CD_Year_ALL_trend_d_per_10a.tif",
        "sig5":  r"E:\Pythondatadorenew\TREND\CD_Year_ALL\CD_Year_ALL_mk_sig5.tif",
        "p":     r"E:\Pythondatadorenew\TREND\CD_Year_ALL\CD_Year_ALL_mk_p.tif",   # 没有就写 None
        "title": "冷干（CD）事件：像元级趋势斜率与显著性（1981–2020）",
        "cbar":  "变化率（次/10a）",
    },
    # 按需继续加：
    # "WW": {"trend": r"...", "sig5": r"...", "p": None, "title": "...", "cbar": "变化率（次/10a）"},
    # "WD": {...},
    # "CW": {...},
}

# 输出目录
OUT_DIR = r"E:\Pythondatadorenew\TREND\CD_Year_ALL\TREND_FIGS"

# 自然区划矢量（可选）
ZONE_SHP = None  # 没有就设为 None
ZONE_NAME_FIELD = None                   # 名称字段；没有就 None（将用 Zone_1, Zone_2...）

# 是否叠加区划边界到主图
PLOT_ZONE_BORDER = True

# ---------------------------------------------------------------------
# ② 全局绘图风格（中文字体适配 + 减少无关警告）
def _setup_matplotlib_for_chinese():
    """自动适配中文字体，消除缺字警告。"""
    # 候选字体（Windows优先），有哪个就用哪个
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans CN"]
    chosen = None
    for f in candidates:
        try:
            matplotlib.font_manager.findfont(f, fallback_to_default=False)
            chosen = f
            break
        except Exception:
            continue

    if chosen is None:
        # 退化：仍然使用 DejaVu，但关闭中文文字以免警告（或者用英文标题）
        warnings.warn(
            "未找到中文字体（微软雅黑/黑体/思源黑体等）。已使用默认英文字体，"
            "建议安装中文字体或在脚本 candidates 中加入你机器上的字体名。"
        )
    else:
        matplotlib.rcParams["font.sans-serif"] = [chosen]
    matplotlib.rcParams["axes.unicode_minus"] = False  # 负号正常显示

    # 可选：忽略“缺失字形”的 UserWarning（双保险）
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    warnings.filterwarnings("ignore", message="找不到字形")  # 有些中文环境

_setup_matplotlib_for_chinese()

# ---------------------------------------------------------------------
# ③ 工具函数
def read_raster(path):
    with rasterio.open(path) as ds:
        arr = ds.read(1).astype("float32")
        nd = ds.nodatavals[0]
        if nd is not None:
            arr = np.where(arr == nd, np.nan, arr)
        prof = ds.profile
        transform = ds.transform
        crs = ds.crs
    return arr, prof, transform, crs

def ensure_bool_sig(sig_arr):
    """将任意显著性栅格标准化为 True/False（显著/非显著）。"""
    if sig_arr is None:
        return None
    out = np.zeros_like(sig_arr, dtype=bool)
    # 常见编码：1/0 或 255/0 或 True/False
    out[(sig_arr != 0) & (~np.isnan(sig_arr))] = True
    return out

def make_trend_sig_map(event, trend_tif, sig5_tif, out_dir,
                       title="趋势斜率与显著性", cbar_label="变化率", zone_shp=None,
                       zone_name_field=None, plot_zone_border=True, cmap="RdBu_r"):
    os.makedirs(out_dir, exist_ok=True)
    trend, prof, transform, crs = read_raster(trend_tif)
    sig5, _, _, _ = read_raster(sig5_tif)
    sig = ensure_bool_sig(sig5)

    vmax = np.nanpercentile(np.abs(trend), 99)  # 对称色阶
    fig, ax = plt.subplots(figsize=(8.2, 7.2), dpi=300)
    img = ax.imshow(trend, cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_axis_off()
    cbar = plt.colorbar(img, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(cbar_label, rotation=90)

    # 显著像元叠加（比 scatter 快）：用透明/黑色双级cmap
    if sig is not None:
        sig_float = np.where(sig, 1.0, np.nan)  # 非显著->nan
        ax.imshow(sig_float, cmap=ListedColormap([(0,0,0,0), (0,0,0,0.6)]))

    # 叠加区划边界（可选）
    if plot_zone_border and zone_shp and os.path.exists(zone_shp):
        gdf = gpd.read_file(zone_shp).to_crs(crs)
        gdf.boundary.plot(ax=ax, linewidth=0.6, edgecolor="k")

    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{event}_trend_sig_map.png"), bbox_inches="tight")
    plt.close()
    return trend, prof, transform, crs, sig

def make_sig_class_and_preview(event, trend, prof, out_dir, sig_bool):
    """
    生成趋势显著性分类：0无数据，1显著减，2不显著减，3不变，4不显著增，5显著增
    """
    os.makedirs(out_dir, exist_ok=True)
    cls = np.full(trend.shape, 3, dtype=np.uint8)
    valid = ~np.isnan(trend)
    inc = trend > 0
    dec = trend < 0
    sig = sig_bool if sig_bool is not None else np.zeros_like(trend, dtype=bool)

    cls[np.where(valid & dec & sig)] = 1
    cls[np.where(valid & dec & ~sig)] = 2
    cls[np.where(valid & inc & ~sig)] = 4
    cls[np.where(valid & inc & sig)]  = 5
    cls[~valid] = 0

    # 写TIF
    prof2 = prof.copy()
    prof2.update(dtype=rasterio.uint8, nodata=0, count=1, compress="LZW")
    out_tif = os.path.join(out_dir, f"{event}_trend_sig_class.tif")
    with rasterio.open(out_tif, "w", **prof2) as dst:
        dst.write(cls, 1)

    # 预览PNG
    cmap_cls = ListedColormap(["#ffffff", "#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"])
    fig, ax = plt.subplots(figsize=(8.2, 7.2), dpi=300)
    ax.imshow(cls, cmap=cmap_cls, vmin=0, vmax=5)
    ax.set_axis_off()
    ax.set_title(f"{event} 事件趋势显著性分类（1减—5增，0无数据）")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{event}_trend_sig_class.png"), bbox_inches="tight")
    plt.close()
    return cls

def export_area_stats(event, trend, cls, out_dir):
    valid = ~np.isnan(trend)
    total = int(np.count_nonzero(valid))
    sig_inc = int(np.count_nonzero((cls==5)))
    sig_dec = int(np.count_nonzero((cls==1)))
    non_sig = int(np.count_nonzero((cls==2)|(cls==4)))
    no_change = int(np.count_nonzero((cls==3)))

    rows = [
        ["显著增加", sig_inc, round(sig_inc*100.0/max(total,1), 2)],
        ["显著减少", sig_dec, round(sig_dec*100.0/max(total,1), 2)],
        ["非显著(增或减)", non_sig, round(non_sig*100.0/max(total,1), 2)],
        ["不变/无信号", no_change, round(no_change*100.0/max(total,1), 2)],
    ]
    df = pd.DataFrame(rows, columns=["项", "像元数", "占有效像元比例(%)"])
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"{event}_area_stats_all.csv"),
              index=False, encoding="utf-8-sig")
    return df

def export_zonal_stats_and_bar(event, trend, cls, transform, crs,
                               zone_shp, zone_name_field, out_dir):
    if not (zone_shp and os.path.exists(zone_shp)):
        return None
    gdf = gpd.read_file(zone_shp).to_crs(crs)
    rows = []
    valid = ~np.isnan(trend)

    for idx, row in gdf.iterrows():
        name = (row[zone_name_field] if (zone_name_field and zone_name_field in gdf.columns)
                else f"Zone_{idx+1}")
        geom = row.geometry
        mask = geometry_mask([geom], out_shape=trend.shape, transform=transform, invert=True)
        m_valid = valid & mask
        n = int(np.count_nonzero(m_valid))
        if n == 0:
            rows.append([name, 0, np.nan, 0, 0, np.nan, np.nan])
            continue
        slope_vals = trend[m_valid]
        cls_vals = cls[m_valid]
        sig_inc = int(np.count_nonzero(cls_vals==5))
        sig_dec = int(np.count_nonzero(cls_vals==1))
        rows.append([
            name, n, float(np.nanmedian(slope_vals)),
            sig_inc, sig_dec,
            round(sig_inc*100.0/n, 2), round(sig_dec*100.0/n, 2)
        ])

    df = pd.DataFrame(rows, columns=["区划","有效像元","斜率中位数",
                                     "显著增像元","显著减像元","显著增(%)","显著减(%)"])
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f"{event}_zonal_trend_stats.csv"),
              index=False, encoding="utf-8-sig")

    # 柱图
    plt.figure(figsize=(10, 5), dpi=300)
    x = np.arange(len(df))
    plt.bar(x-0.2, df["显著增(%)"], width=0.4, label="显著增加%")
    plt.bar(x+0.2, df["显著减(%)"], width=0.4, label="显著减少%")
    plt.xticks(x, df["区划"], rotation=45, ha="right")
    plt.ylabel("占比（%）")
    plt.title(f"{event} 事件各区划显著变化占比")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{event}_zonal_trend_bars.png"), bbox_inches="tight")
    plt.close()
    return df

# ---------------------------------------------------------------------
# ④ 主流程（可批量跑多个事件）
def run_all():
    os.makedirs(OUT_DIR, exist_ok=True)
    for event, conf in INPUTS.items():
        print(f"[{event}] 开始处理 ...")
        trend_tif = conf["trend"]
        sig5_tif  = conf["sig5"]
        title     = conf.get("title", f"{event} 趋势斜率与显著性")
        cbar      = conf.get("cbar", "变化率")

        trend, prof, transform, crs, sig = make_trend_sig_map(
            event, trend_tif, sig5_tif, OUT_DIR, title, cbar,
            zone_shp=ZONE_SHP, zone_name_field=ZONE_NAME_FIELD,
            plot_zone_border=PLOT_ZONE_BORDER, cmap="RdBu_r"
        )
        cls = make_sig_class_and_preview(event, trend, prof, OUT_DIR, sig)

        _ = export_area_stats(event, trend, cls, OUT_DIR)
        _ = export_zonal_stats_and_bar(event, trend, cls, transform, crs,
                                       ZONE_SHP, ZONE_NAME_FIELD, OUT_DIR)
        print(f"[{event}] 完成，结果已输出到：{OUT_DIR}")

if __name__ == "__main__":
    run_all()
