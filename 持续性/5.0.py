# -*- coding: utf-8 -*-
"""
AM-Dur（最大连续天数, 持续性）—— 完整版
- 严格阈值：仅从 MonthMM_OPT_thresholds_*.txt 读取 T_thr/R_thr（若 T>150 视为 K→°C）
- 比较符：从文件名解析 Tgt/Tge/Tlt/Tle、Rgt/Rge/Rlt/Rle（含 ≥/≤），否则用事件默认
- 重采样：T=nearest，R=bilinear（与旧流程保持一致）；可选“去毛毛雨”
- 同一年只读一遍逐日：同步计算 month/season/year 的 AM-Dur
- 同步输出逐日累计 Year_Count_*（自洽校验）；输出 QC 栅格：AMDur>Count 的像元
- 输出 40 年聚合（mean/meanRounded/max/freqHasEvent）与“全期不截断”最长连段
- 新疆 shp 裁剪（可选）、逐月进度条
依赖：numpy、rasterio、geopandas（用于裁剪，可选）、tqdm（可选）
"""

import os, re, glob, calendar
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

# ========================= 配置区 =========================
# 事件标签（仅影响输出文件名）
EVENT_TAG = "WD"                    # WW / WD / CW / CD

# OPT 月目录（内含 MonthMM_compound_*.tif 与 MonthMM_OPT_thresholds_*.txt）
MONTH_OUT_ROOT  = r"E:\Pythondatadorenew\OPT\EndingForWD"

# 逐日温度 / 降雨数据的根目录（示例结构：YYYY\After\MonthMM\YYYY-MM-DD.tif）
TEMP_DAILY_ROOT = r"E:\Pythondatadorenew\1980-2020T"
RAIN_DAILY_ROOT = r"E:\Pythondatadorenew\1980-2020R"

# 输出目录
OUTPUT_ROOT     = r"E:\Pythondatadorenew\AMDur_persistence\WD"

# 年份范围
YEARS = list(range(1981, 2020 + 1))

# 新疆边界（用于最终裁剪；不需要裁剪就设为 None）
XJ_SHP = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"    # 或 None

# 是否导出逐日二值（体量较大，默认 False）
EXPORT_DAILY_BIN = False

# 降雨“去毛毛雨”阈值（mm/day）。为 0 则不开启；常用 0.1 ~ 0.5。
DRIZZLE_EPS = 0.0

# ========================================================

# 重采样方式：与旧流程一致 → T=nearest，R=bilinear
RS_T = Resampling.nearest
RS_R = Resampling.bilinear

DAILY_NODATA_U8  = np.uint8(255)
AMDUR_NODATA_U16 = np.uint16(65535)

# 进度条（可选）
try:
    from tqdm import tqdm as _tqdm
    def pbar(it, **kw): return _tqdm(it, **kw)
except Exception:
    def pbar(it, total=None, desc="", unit="it"):
        it = list(it); total = total or len(it)
        print(f"[{desc}] 总 {total}{unit}")
        for i, x in enumerate(it, 1):
            if i == 1 or i == total or i % max(1, total // 10) == 0:
                print(f"  · {desc}: {i}/{total}{unit}")
            yield x

# -------------------- 基础工具 --------------------
def _op_func(op):
    return {">": lambda a,b:a>b, "<": lambda a,b:a<b, ">=":lambda a,b:a>=b, "<=":lambda a,b:a<=b}[op]

def _read_float(fp):
    with rasterio.open(fp) as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr = np.where(arr == src.nodata, np.nan, arr)
        return arr, src.transform, src.crs

def _to_ref(arr, tr, crs, ref_shape, ref_tr, ref_crs, rs_method):
    out = np.zeros(ref_shape, dtype=np.float32)
    reproject(arr, out, src_transform=tr, src_crs=crs,
              dst_transform=ref_tr, dst_crs=ref_crs,
              resampling=rs_method)
    return out

def _open_ref(tif_path):
    with rasterio.open(tif_path) as ds:
        ref = (ds.height, ds.width), ds.transform, ds.crs
        a = ds.read(1)
        mask = np.ones_like(a, dtype=bool)
        if ds.nodata is not None:
            mask = (a != ds.nodata)
        return ref, mask

def _write_tif(path, arr, crs, tr, dtype="uint16", nodata=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                   dtype=dtype, crs=crs, transform=tr, tiled=True, compress="lzw", nodata=nodata)
    with rasterio.open(path, "w", **profile):
        pass
    with rasterio.open(path, "r+") as dst:
        dst.write(arr.astype(dtype), 1)

# -------------------- 逐日路径匹配 --------------------
def _collect_daily_paths(root, y, m):
    yy, mm = f"{y:04d}", f"{m:02d}"
    results = []
    preferred = [
        os.path.join(root, yy, "After", f"Month{mm}"),
        os.path.join(root, yy, f"Month{mm}"),
        os.path.join(root, yy, mm),
    ]
    for d in preferred:
        if os.path.isdir(d):
            for dd in range(1, calendar.monthrange(y, m)[1] + 1):
                key = f"{yy}{mm}{dd:02d}"
                cands = [os.path.join(d, f"{yy}-{mm}-{dd:02d}.tif"),
                         os.path.join(d, f"{yy}{mm}{dd:02d}.tif")]
                hit = None
                for fp in cands:
                    if os.path.isfile(fp): hit = fp; break
                if not hit:
                    hits = glob.glob(os.path.join(d, f"*{yy}-{mm}-{dd:02d}*.tif"))
                    if hits: hit = hits[0]
                if hit: results.append((key, os.path.normpath(hit)))
    if not results:
        pats = [f"**/*{yy}-{mm}-*.tif", f"**/*{yy}_{mm}_*.tif", f"**/{yy}/**/Month{mm}/**/*.tif"]
        cands = set()
        for p in pats:
            for fp in glob.glob(os.path.join(root, p), recursive=True):
                if os.path.isfile(fp): cands.add(os.path.normpath(fp))
        rg = re.compile(rf"(?P<y>{yy})[-_\.]?(?P<m>{mm})[-_\.]?(?P<d>\d{{2}})")
        for fp in cands:
            m1 = rg.search(os.path.basename(fp))
            if m1:
                d = int(m1.group("d"))
                results.append((f"{yy}{mm}{d:02d}", fp))
    results.sort(key=lambda t: t[0])
    return results

def _pair_by_date(t_list, r_list):
    tm = {k:fp for k,fp in t_list}
    rm = {k:fp for k,fp in r_list}
    keys = sorted(set(tm.keys()) & set(rm.keys()))
    return [(k, tm[k], rm[k]) for k in keys]

# -------------------- 阈值与比较符（严格） --------------------
def _parse_thr_txt_strict(txt_path):
    """只读 T_thr=..., R_thr=...；温度>150 视为 K→°C"""
    s = open(txt_path, "r", encoding="utf-8", errors="ignore").read()
    mT = re.search(r"T_thr\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", s)
    mR = re.search(r"R_thr\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", s)
    if not (mT and mR):
        raise ValueError(f"阈值文件缺少 T_thr/R_thr：{txt_path}")
    T_thr = float(mT.group(1)); R_thr = float(mR.group(1))
    if T_thr > 150: T_thr -= 273.15
    return T_thr, R_thr

def _ops_from_filename(name_lower: str):
    """识别 Tgt/Tge/Tlt/Tle、Rgt/Rge/Rlt/Rle（含等号）"""
    def pick(prefix):
        if f"{prefix}ge" in name_lower or f"{prefix}gte" in name_lower: return ">="
        if f"{prefix}gt" in name_lower: return ">"
        if f"{prefix}le" in name_lower or f"{prefix}lte" in name_lower: return "<="
        if f"{prefix}lt" in name_lower: return "<"
        return None
    return pick("t"), pick("r")

# 事件默认比较符（解析不到时使用）
DEFAULT_OPS = {"WW": (">", ">"), "WD": (">", "<="), "CW": ("<=", ">"), "CD": ("<=", "<=")}

def _year_ref_thr_ops(year_dir):
    ref_meta=None; ref_mask=None; thr_map={}; sample_name=None
    for m in range(1,13):
        mm=f"{m:02d}"
        comp = glob.glob(os.path.join(year_dir, f"Month{mm}_compound_*_clip.tif"))
        txts = glob.glob(os.path.join(year_dir, f"Month{mm}_OPT_thresholds_*.txt"))
        if comp and txts:
            if ref_meta is None:
                ref_meta, ref_mask = _open_ref(comp[0])
            thr_map[m] = _parse_thr_txt_strict(txts[0])
            if sample_name is None:
                sample_name = (os.path.basename(comp[0])+"__"+os.path.basename(txts[0])).lower()
    if not thr_map: return None, None, None
    t_op, r_op = _ops_from_filename(sample_name or "")
    if (t_op is None) or (r_op is None):
        t_op, r_op = DEFAULT_OPS.get(EVENT_TAG.upper(), (">", ">"))
        print(f"[提示] 文件名未含比较符 → 使用默认（{EVENT_TAG}）：T{t_op}/R{r_op}")
    else:
        print(f"[自动识别] 比较符：T{t_op} / R{r_op}")
    return ref_meta, ref_mask, (thr_map, (t_op, r_op))

# -------------------- shp 裁剪 --------------------
def _load_shapes(shp_path, target_crs):
    import geopandas as gpd
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None: raise ValueError("shp 没有 CRS")
    if str(gdf.crs) != str(target_crs): gdf = gdf.to_crs(target_crs)
    return [geom.__geo_interface__ for geom in gdf.geometry if geom is not None]

def _clip_with_shapes(arr, tr, crs, shapes, nodata):
    from rasterio.mask import mask
    from rasterio.io import MemoryFile
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                   dtype=arr.dtype, crs=crs, transform=tr, nodata=nodata)
    with MemoryFile() as memfile:
        with memfile.open(**profile) as mem:
            mem.write(arr, 1)
            out, new_tr = mask(mem, shapes, crop=True, filled=True, nodata=nodata)
    return out[0], new_tr

# -------------------- 40 年聚合 & 全期不截断 --------------------
class AllYearsAgg:
    def __init__(self):
        self.sum_m=self.sum_s=self.sum_y=None
        self.cnt_m=self.cnt_s=self.cnt_y=None
        self.max_m=self.max_s=self.max_y=None
        self.has_m=self.has_s=self.has_y=None
        self.tr=None; self.crs=None
    def _init_like(self, arr, tr, crs):
        shp=arr.shape
        self.sum_m=np.zeros(shp,dtype=np.float32); self.cnt_m=np.zeros(shp,dtype=np.uint16)
        self.sum_s=np.zeros(shp,dtype=np.float32); self.cnt_s=np.zeros(shp,dtype=np.uint16)
        self.sum_y=np.zeros(shp,dtype=np.float32); self.cnt_y=np.zeros(shp,dtype=np.uint16)
        self.max_m=np.zeros(shp,dtype=np.uint16);  self.has_m=np.zeros(shp,dtype=np.uint16)
        self.max_s=np.zeros(shp,dtype=np.uint16);  self.has_s=np.zeros(shp,dtype=np.uint16)
        self.max_y=np.zeros(shp,dtype=np.uint16);  self.has_y=np.zeros(shp,dtype=np.uint16)
        self.tr, self.crs = tr, crs
    def add(self, arr_m, arr_s, arr_y, tr, crs):
        if self.sum_m is None: self._init_like(arr_m, tr, crs)
        vm=(arr_m!=AMDUR_NODATA_U16); vs=(arr_s!=AMDUR_NODATA_U16); vy=(arr_y!=AMDUR_NODATA_U16)
        self.sum_m += np.where(vm, arr_m.astype(np.float32), 0.0); self.cnt_m += vm.astype(np.uint16)
        self.sum_s += np.where(vs, arr_s.astype(np.float32), 0.0); self.cnt_s += vs.astype(np.uint16)
        self.sum_y += np.where(vy, arr_y.astype(np.float32), 0.0); self.cnt_y += vy.astype(np.uint16)
        self.max_m = np.maximum(self.max_m, np.where(vm, arr_m, 0).astype(np.uint16)); self.has_m += (vm&(arr_m>0)).astype(np.uint16)
        self.max_s = np.maximum(self.max_s, np.where(vs, arr_s, 0).astype(np.uint16)); self.has_s += (vs&(arr_s>0)).astype(np.uint16)
        self.max_y = np.maximum(self.max_y, np.where(vy, arr_y, 0).astype(np.uint16)); self.has_y += (vy&(arr_y>0)).astype(np.uint16)
    def _mean(self, s, c):
        m = np.divide(s, np.maximum(c,1), dtype=np.float32); m[c==0]=np.nan; return m
    def write_all(self, out_root, tag):
        mean_m=self._mean(self.sum_m,self.cnt_m); mean_s=self._mean(self.sum_s,self.cnt_s); mean_y=self._mean(self.sum_y,self.cnt_y)
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_mean_{tag}_month.tif"),  mean_m,self.crs,self.tr,dtype="float32",nodata=np.float32(np.nan))
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_mean_{tag}_season.tif"), mean_s,self.crs,self.tr,dtype="float32",nodata=np.float32(np.nan))
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_mean_{tag}_year.tif"),   mean_y,self.crs,self.tr,dtype="float32",nodata=np.float32(np.nan))
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_meanRounded_{tag}_month.tif"),  np.rint(mean_m).astype(np.uint16),self.crs,self.tr,dtype="uint16",nodata=AMDUR_NODATA_U16)
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_meanRounded_{tag}_season.tif"), np.rint(mean_s).astype(np.uint16),self.crs,self.tr,dtype="uint16",nodata=AMDUR_NODATA_U16)
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_meanRounded_{tag}_year.tif"),   np.rint(mean_y).astype(np.uint16),self.crs,self.tr,dtype="uint16",nodata=AMDUR_NODATA_U16)
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_max_{tag}_month.tif"), self.max_m,self.crs,self.tr,dtype="uint16",nodata=AMDUR_NODATA_U16)
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_max_{tag}_season.tif"),self.max_s,self.crs,self.tr,dtype="uint16",nodata=AMDUR_NODATA_U16)
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_max_{tag}_year.tif"),  self.max_y,self.crs,self.tr,dtype="uint16",nodata=AMDUR_NODATA_U16)
        freq_m=np.divide(self.has_m.astype(np.float32),np.maximum(self.cnt_m,1)); freq_m[self.cnt_m==0]=np.nan
        freq_s=np.divide(self.has_s.astype(np.float32),np.maximum(self.cnt_s,1)); freq_s[self.cnt_s==0]=np.nan
        freq_y=np.divide(self.has_y.astype(np.float32),np.maximum(self.cnt_y,1)); freq_y[self.cnt_y==0]=np.nan
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_freqHasEvent_{tag}_month.tif"),  freq_m,self.crs,self.tr,dtype="float32",nodata=np.float32(np.nan))
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_freqHasEvent_{tag}_season.tif"), freq_s,self.crs,self.tr,dtype="float32",nodata=np.float32(np.nan))
        _write_tif(os.path.join(out_root,f"AllYears_AMDur_freqHasEvent_{tag}_year.tif"),   freq_y,self.crs,self.tr,dtype="float32",nodata=np.float32(np.nan))

class NoResetState:
    def __init__(self): self.cur=None; self.mx=None; self.tr=None; self.crs=None; self.mask=None
    def ensure(self, ref_shape, tr, crs, mask):
        if self.cur is None:
            self.cur = np.zeros(ref_shape, dtype=np.uint16)
            self.mx  = np.zeros(ref_shape, dtype=np.uint16)
            self.tr, self.crs, self.mask = tr, crs, mask
    def update(self, evt, valid):
        inc = (evt==1) & valid
        self.cur[inc]=(self.cur[inc]+1).astype(np.uint16); self.cur[~inc]=0
        self.mx = np.maximum(self.mx, self.cur)

# -------------------- 单年计算 --------------------
def run_one_year(y, shapes_cache, allagg: AllYearsAgg, nonereset: NoResetState):
    year_dir = os.path.join(MONTH_OUT_ROOT, str(y))
    if not os.path.isdir(year_dir):
        print(f"[{y}] 年目录不存在，跳过。"); return

    ref_meta, ref_mask, pack = _year_ref_thr_ops(year_dir)
    if pack is None:
        print(f"[{y}] 未找到月阈值/compound 文件，跳过。"); return
    (thr_map, (t_op, r_op)) = pack
    (ref_shape, ref_tr, ref_crs) = ref_meta
    H, W = ref_shape
    fT, fR = _op_func(t_op), _op_func(r_op)
    print(f"[{y}] 使用比较符：T{t_op} / R{r_op}")

    # shp
    def get_shapes():
        if XJ_SHP is None: return None
        key = str(ref_crs)
        if key not in shapes_cache:
            shapes_cache[key] = _load_shapes(XJ_SHP, ref_crs)
        return shapes_cache[key]
    shapes = get_shapes()

    # 三口径计数 & 年逐日累计
    cur_month  = np.zeros((H, W), dtype=np.uint16)
    cur_season = np.zeros((H, W), dtype=np.uint16)
    cur_year   = np.zeros((H, W), dtype=np.uint16)
    max_month_this_month   = np.zeros((H, W), dtype=np.uint16)
    max_season_this_season = np.zeros((H, W), dtype=np.uint16)
    amdur_month  = np.zeros((H, W), dtype=np.uint16)
    amdur_season = np.zeros((H, W), dtype=np.uint16)
    amdur_year   = np.zeros((H, W), dtype=np.uint16)
    sum_year     = np.zeros((H, W), dtype=np.uint16)

    for m in range(1, 13):
        # 季节分段：在 3/6/9/12 月开始前清零；在 2/5/8/11 月结束后落盘
        cur_month[:] = 0; max_month_this_month[:] = 0
        if m in (3,6,9,12): cur_season[:] = 0; max_season_this_season[:] = 0
        if m == 1:          cur_year[:] = 0
        if m not in thr_map: continue

        T_thr, R_thr = thr_map[m]
        t_list = _collect_daily_paths(TEMP_DAILY_ROOT, y, m)
        r_list = _collect_daily_paths(RAIN_DAILY_ROOT, y, m)
        pairs  = _pair_by_date(t_list, r_list)
        if not pairs:
            print(f"[{y}-{m:02d}] 没配到任何日对。"); continue
        print(f"[{y}-{m:02d}] 配到 {len(pairs)} 天；阈值 T={T_thr:.3f}°C, R={R_thr:.3f} mm/d")

        hit_ratio_acc=[]

        for day_key, t_fp, r_fp in pbar(pairs, total=len(pairs), desc=f"{y}-{m:02d}", unit="天"):
            # 读 & 重采样
            T, trT, crsT = _read_float(t_fp)
            R, trR, crsR = _read_float(r_fp)
            Tref = _to_ref(T, trT, crsT, ref_shape, ref_tr, ref_crs, RS_T)
            Rref = _to_ref(R, trR, crsR, ref_shape, ref_tr, ref_crs, RS_R)

            # 去毛毛雨（可选）
            if DRIZZLE_EPS > 0:
                Rref = np.where(np.isnan(Rref), np.nan, Rref)
                Rref[Rref < DRIZZLE_EPS] = 0.0

            valid = ref_mask & (~np.isnan(Tref)) & (~np.isnan(Rref))
            evt = np.zeros((H, W), dtype=np.uint8)
            evt[valid] = (fT(Tref[valid], T_thr) & fR(Rref[valid], R_thr)).astype(np.uint8)

            if EXPORT_DAILY_BIN:
                out_day = os.path.join(OUTPUT_ROOT, str(y), "DailyBinary", f"Month{m:02d}",
                                       f"{day_key}_{EVENT_TAG}_bin_clip.tif")
                os.makedirs(os.path.dirname(out_day), exist_ok=True)
                day_u8 = np.where(valid, evt, DAILY_NODATA_U8).astype(np.uint8)
                _write_tif(out_day, day_u8, ref_crs, ref_tr, dtype="uint8", nodata=DAILY_NODATA_U8)

            if np.any(valid): hit_ratio_acc.append(float(np.nanmean(evt[valid])))

            # 三口径 & 累计
            inc = (evt==1) & valid
            cur_month[inc]=(cur_month[inc]+1).astype(np.uint16); cur_month[~inc]=0
            max_month_this_month = np.maximum(max_month_this_month, cur_month)

            cur_season[inc]=(cur_season[inc]+1).astype(np.uint16); cur_season[~inc]=0
            max_season_this_season = np.maximum(max_season_this_season, cur_season)

            cur_year[inc]=(cur_year[inc]+1).astype(np.uint16); cur_year[~inc]=0
            amdur_year = np.maximum(amdur_year, cur_year)

            sum_year[valid] = (sum_year[valid] + evt[valid]).astype(np.uint16)

            # 全期不截断
            nonereset.ensure(ref_shape, ref_tr, ref_crs, ref_mask)
            nonereset.update(evt, valid)

        month_hit = np.mean(hit_ratio_acc) if hit_ratio_acc else 0.0
        if month_hit < 1e-3:
            print(f"\033[91m[警告] {y}-{m:02d} 当月命中比例≈{month_hit:.6f}\033[0m")

        amdur_month = np.maximum(amdur_month, max_month_this_month)
        if m in (2,5,8,11):  # 季末落盘（不跨年 DJF）
            amdur_season = np.maximum(amdur_season, max_season_this_season)

    # —— 年度输出（新疆裁剪） —— #
    shapes = _load_shapes(XJ_SHP, ref_crs) if XJ_SHP else None
    def _clip_arr(arr, nodata):
        if shapes:
            arr_c, tr_c = _clip_with_shapes(arr, ref_tr, ref_crs, shapes, nodata)
            return arr_c, tr_c
        else:
            return arr, ref_tr

    arr_m, tr_m   = _clip_arr(amdur_month, AMDUR_NODATA_U16)
    arr_s, tr_s   = _clip_arr(amdur_season, AMDUR_NODATA_U16)
    arr_y, tr_y   = _clip_arr(amdur_year, AMDUR_NODATA_U16)
    arr_cnt, tr_c = _clip_arr(sum_year, AMDUR_NODATA_U16)

    out_dir = os.path.join(OUTPUT_ROOT, str(y)); os.makedirs(out_dir, exist_ok=True)
    _write_tif(os.path.join(out_dir, f"Year_AMDur_{EVENT_TAG}_month_clip.tif"),  arr_m,   ref_crs, tr_m, dtype="uint16", nodata=AMDUR_NODATA_U16)
    _write_tif(os.path.join(out_dir, f"Year_AMDur_{EVENT_TAG}_season_clip.tif"), arr_s,   ref_crs, tr_s, dtype="uint16", nodata=AMDUR_NODATA_U16)
    _write_tif(os.path.join(out_dir, f"Year_AMDur_{EVENT_TAG}_year_clip.tif"),   arr_y,   ref_crs, tr_y, dtype="uint16", nodata=AMDUR_NODATA_U16)
    _write_tif(os.path.join(out_dir, f"Year_Count_{EVENT_TAG}_clip.tif"),        arr_cnt, ref_crs, tr_c, dtype="uint16", nodata=AMDUR_NODATA_U16)

    # QC：AMDur(year) > Count 的像元
    viol = (amdur_year > sum_year).astype(np.uint8)
    arr_v, tr_v = _clip_arr(viol, 255)
    _write_tif(os.path.join(out_dir, f"QC_Violation_AMDur_gt_Count_{EVENT_TAG}.tif"),
               arr_v, ref_crs, tr_v, dtype="uint8", nodata=255)
    print(f"[{y}] QC: 违反(AMDur>Count) 像元数 = {int(np.sum(arr_v==1))}")

    # 40 年聚合
    allagg.add(arr_m, arr_s, arr_y, tr_m, ref_crs)
    print(f"[{y}] Done. 年度 AMDur(year) 像元最大 ≈ {int(np.nanmax(np.where(arr_y==AMDUR_NODATA_U16, np.nan, arr_y)))} 天")

# -------------------- 主程序 --------------------
def main():
    if os.path.normpath(TEMP_DAILY_ROOT) == os.path.normpath(RAIN_DAILY_ROOT):
        print("[警告] 温度与降雨根目录相同；请分开。")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    shapes_cache = {}
    allagg = AllYearsAgg()
    nonereset = NoResetState()

    for y in YEARS:
        run_one_year(y, shapes_cache, allagg, nonereset)

    # —— 40 年聚合输出 —— #
    allagg.write_all(OUTPUT_ROOT, EVENT_TAG)
    print("[AllYears] 已输出 mean / meanRounded / max / freqHasEvent")

    # —— 全期不截断 —— #
    if nonereset.tr is None:
        print("[提示] 未产生全期数据，可能没有任何年份被处理。")
        return
    if XJ_SHP:
        shapes = _load_shapes(XJ_SHP, nonereset.crs)
        arr_all, tr_all = _clip_with_shapes(nonereset.mx, nonereset.tr, nonereset.crs, shapes, AMDUR_NODATA_U16)
    else:
        arr_all, tr_all = nonereset.mx, nonereset.tr
    _write_tif(os.path.join(OUTPUT_ROOT, f"AllYears_AMDur_noreset_{EVENT_TAG}_clip.tif"),
               arr_all, nonereset.crs, tr_all, dtype="uint16", nodata=AMDUR_NODATA_U16)
    print("[none] 已输出全期不截断 AM-Dur。")

if __name__ == "__main__":
    main()
