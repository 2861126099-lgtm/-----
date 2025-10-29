# -*- coding: utf-8 -*-
"""
一年的对照实验（稳健搜文件版）：
- Year_Count_<TAG>.tif（逐日累计天数）
- Year_AMDur_<TAG>_year.tif（年最大连续天数）
- QC_Violation_AMDur_gt_Count_<TAG>.tif（QC）
- 逻辑：严格阈值 T_thr/R_thr；比较符来自文件名(含≥/≤)，WD= T> & R<=
- 重采样：T=nearest，R=bilinear（与旧流程一致）；可选去毛毛雨 DRIZZLE_EPS
- 关键更新：逐日文件“稳健递归匹配”，并打印 T/R 找到的数量与样例路径
"""

import os, re, glob, calendar
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

# ===================== 配置区 =====================
EVENT_TAG         = "WD"   # WW / WD / CW / CD
YEAR              = 1981

MONTH_OUT_ROOT    = r"E:\Pythondatadorenew\OPT\EndingForWD"     # 含 MonthMM_* 与 MonthMM_OPT_thresholds_*.txt
TEMP_DAILY_ROOT   = r"E:\Pythondatadorenew\1980-2020T"          # 逐日温度根目录
RAIN_DAILY_ROOT   = r"E:\Pythondatadorenew\1980-2020R"          # 逐日降雨根目录
OUTPUT_DIR        = r"E:\Pythondatadorenew\AMDur_experiment\WD_1981_only"

# 可选：把结果再对齐到“老产品网格”（Year_compound_..._clip.tif），方便一张图对比
OLD_YEAR_COMPOUND_TIF = None  # r"E:\...\Year_compound_OPT_P0100_Tgt_Rle_clip.tif"

# 去毛毛雨（mm/day），0 表示不启用；常用 0.1~0.5
DRIZZLE_EPS       = 0.0
# =================================================

RS_T = Resampling.nearest     # 温度
RS_R = Resampling.bilinear    # 降雨（与旧流程一致）
RS_ALIGN = Resampling.nearest # 对齐到老产品网格时用最近邻（保持整数）

COUNT_NODATA_U16 = np.uint16(65535)

def _op_func(op): return {">":lambda a,b:a>b,"<":lambda a,b:a<b,">=":lambda a,b:a>=b,"<=":lambda a,b:a<=b}[op]

def _read_float(fp):
    with rasterio.open(fp) as src:
        a = src.read(1).astype(np.float32)
        if src.nodata is not None: a = np.where(a==src.nodata, np.nan, a)
        return a, src.transform, src.crs

def _to_ref(arr, tr, crs, ref_shape, ref_tr, ref_crs, rs):
    out = np.zeros(ref_shape, dtype=np.float32)
    reproject(arr, out, src_transform=tr, src_crs=crs, dst_transform=ref_tr, dst_crs=ref_crs, resampling=rs)
    return out

def _open_ref(tif_path):
    with rasterio.open(tif_path) as ds:
        ref_shape = (ds.height, ds.width); tr, crs = ds.transform, ds.crs
        a = ds.read(1); mask = np.ones_like(a, dtype=bool)
        if ds.nodata is not None: mask = (a != ds.nodata)
        return (ref_shape, tr, crs), mask

def _write_tif(path, arr, crs, tr, dtype="uint16", nodata=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                   dtype=dtype, crs=crs, transform=tr, compress="lzw", tiled=True, nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst: dst.write(arr.astype(dtype), 1)

# ---------- 稳健：逐日路径收集（优先常见目录，失败则递归全搜） ----------
def _collect_daily_paths(root, y, m):
    yy, mm = f"{y:04d}", f"{m:02d}"
    year_dir = os.path.join(root, yy)
    results = []
    # 1) 常见目录优先
    for d in [os.path.join(year_dir, "After", f"Month{mm}"),
              os.path.join(year_dir, f"Month{mm}"),
              os.path.join(year_dir, mm)]:
        if os.path.isdir(d):
            for dd in range(1, calendar.monthrange(y, m)[1]+1):
                day = f"{dd:02d}"
                for pat in [f"{yy}-{mm}-{day}", f"{yy}{mm}{day}", f"{yy}_{mm}_{day}"]:
                    for ext in ("tif","tiff","TIF","TIFF"):
                        hits = glob.glob(os.path.join(d, f"*{pat}*.{ext}"))
                        if hits:
                            # 只留一个最匹配的
                            best = sorted(hits, key=lambda s: len(os.path.basename(s)))[0]
                            results.append((f"{yy}{mm}{day}", os.path.normpath(best)))
                            break
    # 2) 递归全搜（兜底）
    if not results:
        pats = [f"*{yy}-{mm}-??", f"*{yy}{mm}??", f"*{yy}_{mm}_??"]
        cands = set()
        for pat in pats:
            for ext in ("tif","tiff","TIF","TIFF"):
                cands |= set(glob.glob(os.path.join(year_dir, "**", f"{pat}.{ext}"), recursive=True))
        # 过滤非本月 & 取日
        rg = re.compile(rf"(?P<y>{yy})[-_\.]?(?P<m>{mm})[-_\.]?(?P<d>\d{{2}})")
        for fp in cands:
            m1 = rg.search(os.path.basename(fp))
            if m1:
                dd = m1.group("d"); key = f"{yy}{mm}{dd}"
                results.append((key, os.path.normpath(fp)))
    # 去重（按 key 保留路径最短的）
    bykey = {}
    for k, fp in results:
        if (k not in bykey) or (len(fp) < len(bykey[k])):
            bykey[k] = fp
    results = sorted(bykey.items(), key=lambda t: t[0])
    return results

def _pair_by_date(t_list, r_list):
    tm = {k:fp for k,fp in t_list}; rm = {k:fp for k,fp in r_list}
    keys = sorted(set(tm) & set(rm))
    return [(k, tm[k], rm[k]) for k in keys]

def _parse_thr_txt_strict(txt_path):
    s = open(txt_path, "r", encoding="utf-8", errors="ignore").read()
    mT = re.search(r"T_thr\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", s)
    mR = re.search(r"R_thr\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", s)
    if not (mT and mR): raise ValueError(f"阈值文件缺少 T_thr/R_thr：{txt_path}")
    T_thr = float(mT.group(1)); R_thr = float(mR.group(1))
    if T_thr > 150: T_thr -= 273.15
    return T_thr, R_thr

def _ops_from_filename(name_lower: str):
    def pick(prefix):
        if f"{prefix}ge" in name_lower or f"{prefix}gte" in name_lower: return ">="
        if f"{prefix}gt" in name_lower: return ">"
        if f"{prefix}le" in name_lower or f"{prefix}lte" in name_lower: return "<="
        if f"{prefix}lt" in name_lower: return "<"
        return None
    return pick("t"), pick("r")

DEFAULT_OPS = {"WW": (">", ">"), "WD": (">", "<="), "CW": ("<=", ">"), "CD": ("<=", "<=")}

def _get_year_meta_ops(year_dir, event_tag):
    ref_meta=None; ref_mask=None; thr_map={}; any_name=None
    for m in range(1,13):
        mm=f"{m:02d}"
        comp = glob.glob(os.path.join(year_dir, f"Month{mm}_compound_*_clip.tif"))
        txts = glob.glob(os.path.join(year_dir, f"Month{mm}_OPT_thresholds_*.txt"))
        if comp and txts:
            if ref_meta is None: ref_meta, ref_mask = _open_ref(comp[0])
            thr_map[m] = _parse_thr_txt_strict(txts[0])
            if any_name is None: any_name = (os.path.basename(comp[0])+"__"+os.path.basename(txts[0])).lower()
    if not thr_map: return None, None, None
    t_op, r_op = _ops_from_filename(any_name or "")
    if (t_op is None) or (r_op is None):
        t_op, r_op = DEFAULT_OPS.get(event_tag.upper(), (">", ">"))
        print(f"[提示] 未从文件名识别比较符 → 用默认（{event_tag}）：T{t_op}/R{r_op}")
    else:
        print(f"[自动识别] 比较符：T{t_op} / R{r_op}")
    return ref_meta, ref_mask, (thr_map, (t_op, r_op))

def run_one_year(y):
    year_dir = os.path.join(MONTH_OUT_ROOT, str(y))
    assert os.path.isdir(year_dir), f"{year_dir} 不存在"
    ref_meta, ref_mask, pack = _get_year_meta_ops(year_dir, EVENT_TAG)
    assert pack is not None, f"{y} 年未找到阈值/compound 文件"
    (ref_shape, ref_tr, ref_crs) = ref_meta; H, W = ref_shape
    thr_map, (t_op, r_op) = pack; fT, fR = _op_func(t_op), _op_func(r_op)
    print(f"[{y}] 使用比较符：T{t_op} / R{r_op}")

    cur = np.zeros((H,W), np.uint16)
    amdur_year = np.zeros((H,W), np.uint16)
    sum_year   = np.zeros((H,W), np.uint16)

    for m in range(1,13):
        cur[:] = 0
        if m not in thr_map:
            print(f"[{y}-{m:02d}] 无阈值，跳过。");
            continue
        T_thr, R_thr = thr_map[m]
        t_list = _collect_daily_paths(TEMP_DAILY_ROOT, y, m)
        r_list = _collect_daily_paths(RAIN_DAILY_ROOT, y, m)
        pairs  = _pair_by_date(t_list, r_list)

        # —— 调试信息：各自找到多少、交集多少、各举一个样例 —— #
        def _sample(L):
            return os.path.basename(L[0][1]) if L else "None"
        print(f"[{y}-{m:02d}] T天数={len(t_list)} (例:{_sample(t_list)}) | R天数={len(r_list)} (例:{_sample(r_list)}) | 交集={len(pairs)}；阈值 T={T_thr:.3f}°C, R={R_thr:.3f} mm/d")

        for key, t_fp, r_fp in pairs:
            T, trT, crsT = _read_float(t_fp)
            R, trR, crsR = _read_float(r_fp)
            Tref = _to_ref(T, trT, crsT, ref_shape, ref_tr, ref_crs, RS_T)
            Rref = _to_ref(R, trR, crsR, ref_shape, ref_tr, ref_crs, RS_R)
            if DRIZZLE_EPS > 0:
                Rref = np.where(np.isnan(Rref), np.nan, Rref)
                Rref[Rref < DRIZZLE_EPS] = 0.0

            valid = ref_mask & (~np.isnan(Tref)) & (~np.isnan(Rref))
            evt = (fT(Tref, T_thr) & fR(Rref, R_thr)).astype(np.uint8)
            evt[~valid] = 0

            inc = (evt==1)
            cur[inc] = (cur[inc] + 1).astype(np.uint16)
            cur[~inc] = 0
            amdur_year = np.maximum(amdur_year, cur)

            sum_year[valid] = (sum_year[valid] + evt[valid]).astype(np.uint16)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_cnt = os.path.join(OUTPUT_DIR, f"Year_Count_{EVENT_TAG}.tif")
    out_dur = os.path.join(OUTPUT_DIR, f"Year_AMDur_{EVENT_TAG}_year.tif")
    _write_tif(out_cnt, sum_year, ref_crs, ref_tr, dtype="uint16", nodata=COUNT_NODATA_U16)
    _write_tif(out_dur, amdur_year, ref_crs, ref_tr, dtype="uint16", nodata=COUNT_NODATA_U16)

    viol = (amdur_year > sum_year).astype(np.uint8)
    _write_tif(os.path.join(OUTPUT_DIR, f"QC_Violation_AMDur_gt_Count_{EVENT_TAG}.tif"),
               viol, ref_crs, ref_tr, dtype="uint8", nodata=255)
    print(f"[QC] 违反(AMDur>Count) 像元数 = {int(np.sum(viol==1))}")
    print(f"[{y}] 完成。Year_Count 最大={int(np.nanmax(sum_year))}，AMDur(year) 最大={int(np.nanmax(amdur_year))}。")

    # 可选：对齐到老产品网格
    if OLD_YEAR_COMPOUND_TIF and os.path.isfile(OLD_YEAR_COMPOUND_TIF):
        with rasterio.open(OLD_YEAR_COMPOUND_TIF) as ref:
            tgt_shape=(ref.height, ref.width); tgt_tr, tgt_crs = ref.transform, ref.crs
            def _align(arr):
                out = np.full(tgt_shape, COUNT_NODATA_U16, dtype=np.float32)
                reproject(arr.astype(np.float32), out,
                          src_transform=ref_tr, src_crs=ref_crs,
                          dst_transform=tgt_tr, dst_crs=tgt_crs,
                          resampling=RS_ALIGN)
                return out
        _write_tif(os.path.join(OUTPUT_DIR, f"Year_Count_{EVENT_TAG}_aligned.tif"),
                   _align(sum_year), tgt_crs, tgt_tr, dtype="uint16", nodata=COUNT_NODATA_U16)
        _write_tif(os.path.join(OUTPUT_DIR, f"Year_AMDur_{EVENT_TAG}_year_aligned.tif"),
                   _align(amdur_year), tgt_crs, tgt_tr, dtype="uint16", nodata=COUNT_NODATA_U16)
        print("[对齐] 已输出 *_aligned.tif。")

if __name__ == "__main__":
    year_dir = os.path.join(MONTH_OUT_ROOT, str(YEAR))
    assert os.path.isdir(year_dir), f"月阈值目录不存在：{year_dir}"
    # 读取一次月产品，触发比较符识别
    # （函数内部会打印“自动识别：T>/R<=”之类文案）
    run_one_year(YEAR)
