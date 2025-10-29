# -*- coding: utf-8 -*-
"""
pack_minimal_outputs.py  — 只打包三类最小图组，并把源 .tif 拷贝到位：
  1) AMDurMean ：AllYears_Year_AMDurMean_*.tif（及同名 .png）
  2) Season    ：四季 countDuration 的四张 .tif（Spring/Summer/Autumn/Winter）
  3) EP        ：EP 频次 .tif（优先裁剪后 *_poly.tif）、EP 阈值 .tif、覆盖度折线 .png/.csv

额外行为：
  - EP 频次 TIF 若无裁剪版本，将用 CLIP_SHP 裁剪并生成 *_poly.tif，再拷贝；
  - 若你的环境没装 geopandas，则跳过裁剪但照样拷贝未裁剪版。

目录假设（与您当前一致）：
PARENT/
 ├─ WW/EndingForWW/AllYears/...
 ├─ WD/EndingForWD/AllYears/...
 ├─ CW/EndingForCW/AllYears/...
 └─ CD/EndingForCD/AllYears/...

运行：python pack_minimal_outputs.py
"""

import os, re, glob, shutil

# ========= 只改这三行路径 =========
PARENT   = r"E:\Pythondatadorenew\OPTDuration"        # 四类事件父目录
OUT_ROOT = r"E:\Pythondatadorenew\OPTDuration\OPTDuration_PACK"   # 归档输出目录
CLIP_SHP = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"                          # 用于 EP 裁剪的矢量边界；不裁剪就设成 "" 或 None
# =================================

EVENTS = ["WW","WD","CW","CD"]

def _ensure(p): os.makedirs(p, exist_ok=True); return p

def _clip_tif_to_shp(in_tif: str, shp: str) -> str:
    """对 in_tif 执行矢量裁剪，输出 *_poly.tif；如失败则返回原始路径"""
    if not shp:
        return in_tif
    try:
        import geopandas as gpd, rasterio, rasterio.mask
        out_tif = in_tif.replace(".tif", "_poly.tif")
        if os.path.exists(out_tif):
            return out_tif
        with rasterio.open(in_tif) as src:
            geoms = gpd.read_file(shp).to_crs(src.crs).geometry
            arr, tr = rasterio.mask.mask(src, geoms, crop=True, nodata=src.nodata)
            prof = src.profile
            prof.update(height=arr.shape[1], width=arr.shape[2], transform=tr)
            with rasterio.open(out_tif, "w", **prof) as dst:
                dst.write(arr)
        print(f"[CLIP] {os.path.basename(in_tif)} -> {os.path.basename(out_tif)}")
        return out_tif
    except Exception as e:
        print(f"[CLIP] 裁剪失败（将使用未裁剪版）：{os.path.basename(in_tif)} | {e}")
        return in_tif

def _copy(src: str, dst_dir: str):
    if not src or not os.path.exists(src):
        return
    _ensure(dst_dir)
    dst = os.path.join(dst_dir, os.path.basename(src))
    shutil.copy2(src, dst)
    print(f"[COPY] {os.path.basename(src)} -> {dst_dir}")

def _event_root(ev: str) -> str:
    cand1 = os.path.join(PARENT, ev, f"EndingFor{ev}")
    cand2 = os.path.join(PARENT, f"EndingFor{ev}")
    return cand1 if os.path.isdir(cand1) else (cand2 if os.path.isdir(cand2) else "")

def pack_event(ev: str):
    root = _event_root(ev)
    if not root:
        print(f"[Skip] 未找到 {ev} 根目录");
        return
    ay = os.path.join(root, "AllYears")
    if not os.path.isdir(ay):
        print(f"[Skip] {ev} 无 AllYears 目录");
        return

    out_ev  = _ensure(os.path.join(OUT_ROOT, ev))
    out_am  = _ensure(os.path.join(out_ev, "AMDurMean"))
    out_se  = _ensure(os.path.join(out_ev, "Season"))
    out_ep  = _ensure(os.path.join(out_ev, "EP"))

    # ---------- 1) AMDurMean ----------
    for tif in glob.glob(os.path.join(ay, "AllYears_Year_AMDurMean_*.tif")):
        _copy(tif, out_am)
        png = tif.replace(".tif", ".png")
        if os.path.exists(png): _copy(png, out_am)

    # 同时把“多年取最大/计数/总天数”的 TIF 也备份（有就拷）
    for pat in ("AllYears_Year_maxDuration_*.tif", "AllYears_Year_countDuration_*.tif", "AllYears_Year_totalDuration_*.tif"):
        for tif in glob.glob(os.path.join(ay, pat)):
            _copy(tif, out_am)

    # ---------- 2) Season（四张源 TIF，countDuration） ----------
    seasons = ["Spring","Summer","Autumn","Winter"]
    found_any = False
    for s in seasons:
        tif = os.path.join(ay, f"AllYears_Season_{s}_countDuration_")
        # 匹配任意 tag
        cand = glob.glob(tif + "*.tif")
        if cand:
            found_any = True
            # 若有多个 tag，拷第一个；需要固定 tag 可在这里筛选
            _copy(cand[0], out_se)
        else:
            print(f"[Warn] 缺少季节 countDuration：{s}（{ev}）")
    # 面板 PNG 只是备份（不用它做主图）
    for png in glob.glob(os.path.join(ay, "AllYears_Season_Count_panel_*.png")):
        _copy(png, out_se)

    # ---------- 3) EP（频次 TIF 优先裁剪；阈值 TIF；折线 .png/.csv） ----------
    # 频次 TIF：优先 P90，其次任选
    cands = sorted(glob.glob(os.path.join(ay, "AllYears_EPfreq_fromYearAMDurP*.tif")))
    if not cands:
        print(f"[Warn] 未找到 EP 频次 TIF（{ev}）")
    else:
        target = None
        # 优先 P90（_P90_ 或 _P090_ 两种命名都兼容）
        for fp in cands:
            if re.search(r"_P0?90_", os.path.basename(fp)):
                target = fp; break
        if target is None:
            target = cands[0]
        # 裁剪（若成功将得到 *_poly.tif）
        target_clip = _clip_tif_to_shp(target, CLIP_SHP) if CLIP_SHP else target
        _copy(target_clip, out_ep)
        # 附带同名 PNG（若你的流程生成了）
        png = target.replace(".tif", ".png")
        if os.path.exists(png): _copy(png, out_ep)

        # 匹配相同 Pxx 的阈值 TIF 与折线图/CSV
        m = re.search(r"_P(\d{2})_", os.path.basename(target))
        pxx = m.group(1) if m else None
        if pxx:
            # 阈值 TIF（有的话也裁剪一份）
            thr_cands = glob.glob(os.path.join(ay, f"AllYears_AMDur_P{pxx}_threshold_*.tif"))
            if thr_cands:
                thr = thr_cands[0]
                thr_clip = _clip_tif_to_shp(thr, CLIP_SHP) if CLIP_SHP else thr
                _copy(thr_clip, out_ep)
            # 覆盖度折线 图/表
            for ext in ("png","csv"):
                for f in glob.glob(os.path.join(ay, f"EP_Coverage_timeseries_P{pxx}_*.{ext}")):
                    _copy(f, out_ep)

def main():
    print(f"[START] PARENT={PARENT}\n       OUT_ROOT={OUT_ROOT}\n       CLIP_SHP={CLIP_SHP or '(不裁剪)'}\n")
    _ensure(OUT_ROOT)
    for ev in EVENTS:
        print(f"\n==== {ev} ====")
        pack_event(ev)
    print("\n[DONE] 已将三类最小图组（含源 .tif）整理到 OUT_ROOT。")

if __name__ == "__main__":
    main()
