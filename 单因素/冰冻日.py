# -*- coding: utf-8 -*-
"""
冰冻日与持续冰冻事件识别（仅基于温度数据，包含单位转换）
1981–2020 年批处理：
  1) 冰冻日：单日气温 < 0℃ 即记为1次事件，按日判定、按年/季汇总
  2) 持续冰冻事件：连续 ≥3 天气温 < 0℃ 记为1次事件（事件期间不重复计数）
  3) 输出结果：年尺度（单年+40年汇总）、季节尺度（40年春季/夏季/秋季/冬季各1张）
依赖：numpy, rasterio, geopandas, shapely
pip install numpy rasterio geopandas shapely
"""

import os
import glob
import numpy as np
import geopandas as gpd
import rasterio
from shapely.geometry import mapping
from rasterio.mask import mask
from rasterio.features import geometry_mask
from rasterio.warp import reproject, Resampling

# =============== 配置区（便于后续修改） ===============
TEMP_ROOT = r"E:\Pythondatadorenew\1980-2020T"  # 温度数据根目录
OUTPUT_ROOT = r"E:\Pythondatadorenew\FrostEvents"  # 结果输出根目录
XJ_SHP = r"E:\Pythondatadorenew\XinJiang\新疆省级边界.shp"  # 新疆边界矢量

YEAR_START = 1981  # 起始年份
YEAR_END = 2020  # 结束年份

# 事件判定阈值
FROST_THR = 0.0  # 冰冻日判定阈值：气温 < FROST_THR（默认0℃）
PERSISTENT_DAYS = 3  # 持续冰冻事件判定：连续 ≥ PERSISTENT_DAYS 天（默认3天）

# 温度单位转换参数
TEMP_INPUT_UNIT = "K"  # 输入数据单位："K"（开尔文）或 "C"（摄氏度）
KELVIN_TO_CELSIUS = 273.15  # 开尔文转摄氏度的偏移量

# 重采样方法
RESAMPLE_METHOD = "bilinear"

# 季节定义
SEASONS = {
    "Spring": [3, 4, 5],  # 春季：3-5月
    "Summer": [6, 7, 8],  # 夏季：6-8月
    "Autumn": [9, 10, 11],  # 秋季：9-11月
    "Winter": [12, 1, 2]  # 冬季：12-2月（跨年度）
}


# =====================================================


# ------------------ 工具函数 ------------------
def _rs_method(name):
    """重采样方法映射"""
    return {"nearest": Resampling.nearest,
            "bilinear": Resampling.bilinear,
            "cubic": Resampling.cubic}[name]


def convert_temperature(temp_arr, input_unit="K"):
    """
    温度单位转换：将开尔文(K)转换为摄氏度(℃)
    如果输入已经是摄氏度，则不进行转换
    """
    if input_unit.upper() == "K":
        return temp_arr - KELVIN_TO_CELSIUS
    return temp_arr  # 已经是摄氏度


def write_with_stats(out_path, arr, crs, transform, dtype, nodata):
    """栅格写入函数（保留统计信息功能）"""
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
        # 计算有效像元统计信息
        valid_mask = (arr != nodata) if nodata is not None else np.ones_like(arr, dtype=bool)
        valid_values = arr[valid_mask]
        if valid_values.size > 0:
            dst.update_tags(1,
                            STATISTICS_MINIMUM=str(float(valid_values.min())),
                            STATISTICS_MAXIMUM=str(float(valid_values.max())),
                            STATISTICS_MEAN=str(float(valid_values.mean())),
                            STATISTICS_STDDEV=str(float(valid_values.std()))
                            )


def list_daily_tifs(year_dir, month_num):
    """获取指定年份-月份的所有日尺度温度TIFF"""
    month_dir = os.path.join(year_dir, "After", f"Month{month_num:02d}")
    if not os.path.exists(month_dir):
        return []
    # 匹配日尺度TIFF
    tif_patterns = [
        os.path.join(month_dir, "*.tif"),
        os.path.join(month_dir, "*.tiff")
    ]
    daily_tifs = []
    for pattern in tif_patterns:
        daily_tifs.extend(glob.glob(pattern))
    # 按日期排序
    return sorted(daily_tifs)


def find_ref_tif(year_dir):
    """找到指定年份的任意一个TIFF作为参考"""
    for month in range(1, 13):
        daily_tifs = list_daily_tifs(year_dir, month)
        if daily_tifs:
            return daily_tifs[0]
    return None


def build_mask_and_ref_info(ref_tif_path, shp_path):
    """构建研究区掩膜+参考网格信息"""
    # 读取参考栅格信息
    with rasterio.open(ref_tif_path) as src:
        ref_height, ref_width = src.height, src.width
        ref_transform = src.transform
        ref_crs = src.crs
        ref_nodata = src.nodata

    # 读取矢量边界并匹配CRS
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        raise ValueError("新疆边界矢量缺少CRS定义，请补充后重试！")
    if gdf.crs != ref_crs:
        gdf = gdf.to_crs(ref_crs)

    # 生成研究区掩膜
    geoms = [mapping(geom) for geom in gdf.geometry if geom is not None]
    if not geoms:
        raise ValueError("未从矢量文件中读取到有效几何形状！")
    inside_mask = geometry_mask(geoms, out_shape=(ref_height, ref_width),
                                transform=ref_transform, invert=True)

    return {
        "inside_mask": inside_mask,
        "geoms": geoms,
        "crs": ref_crs,
        "transform": ref_transform,
        "shape": (ref_height, ref_width),
        "nodata": ref_nodata
    }


def resample_to_ref(src_arr, src_transform, src_crs, ref_info):
    """将单幅温度栅格重采样到参考网格"""
    ref_shape = ref_info["shape"]
    ref_transform = ref_info["transform"]
    ref_crs = ref_info["crs"]

    # 初始化输出数组
    dst_arr = np.full(ref_shape, np.nan, dtype=np.float32)

    # 重采样
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=ref_transform,
        dst_crs=ref_crs,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=_rs_method(RESAMPLE_METHOD)
    )
    return dst_arr


# ------------------ 核心事件计算 ------------------
def compute_daily_frost_mask(daily_tif_list, ref_info):
    """计算每日冰冻掩膜（1=冰冻日，0=非冰冻日，NaN=无效值）"""
    ref_shape = ref_info["shape"]
    daily_frost_masks = []  # 存储每日冰冻掩膜

    for tif_path in daily_tif_list:
        with rasterio.open(tif_path) as src:
            # 读取温度数据并处理无效值
            temp_arr = src.read(1).astype(np.float32)
            temp_arr = np.where(temp_arr == src.nodata, np.nan, temp_arr)

            # 温度单位转换：开尔文(K) -> 摄氏度(℃)
            temp_arr = convert_temperature(temp_arr, TEMP_INPUT_UNIT)

            # 重采样到参考网格
            temp_ref = resample_to_ref(temp_arr, src.transform, src.crs, ref_info)

            # 生成当日冰冻掩膜（< FROST_THR 为冰冻日）
            frost_mask = np.where(
                np.isnan(temp_ref) | ~ref_info["inside_mask"],  # 无效区域
                np.nan,
                (temp_ref < FROST_THR).astype(np.uint8)  # 有效区域：1=冰冻，0=非冰冻
            )
            daily_frost_masks.append(frost_mask)

    # 转换为3D数组（时间×高度×宽度）
    return np.stack(daily_frost_masks, axis=0) if daily_frost_masks else None


def compute_frost_days(frost_masks):
    """计算冰冻日总数（时间序列求和）"""
    if frost_masks is None:
        return None
    # 无效值按0处理，求和后转换为整数
    frost_days = np.nansum(frost_masks, axis=0).astype(np.uint16)
    # 恢复无效区域的NaN
    invalid_mask = np.any(np.isnan(frost_masks), axis=0)
    frost_days[invalid_mask] = np.uint16(65535)
    return frost_days


def compute_persistent_frost(frost_masks):
    """计算持续冰冻事件次数（连续≥PERSISTENT_DAYS天记1次）"""
    if frost_masks is None or frost_masks.shape[0] < PERSISTENT_DAYS:
        return None

    ref_shape = frost_masks.shape[1:]
    persistent_count = np.zeros(ref_shape, dtype=np.uint16)
    invalid_mask = np.any(np.isnan(frost_masks), axis=0)  # 全局无效区域

    # 对每个像元单独计算持续事件
    for i in range(ref_shape[0]):
        for j in range(ref_shape[1]):
            if invalid_mask[i, j]:
                persistent_count[i, j] = np.uint16(65535)
                continue

            # 提取单个像元的时间序列
            pixel_series = frost_masks[:, i, j]
            if np.any(np.isnan(pixel_series)):
                persistent_count[i, j] = np.uint16(65535)
                continue

            # 检测连续冰冻事件（滑动窗口法）
            window = np.ones(PERSISTENT_DAYS, dtype=np.uint8)
            # 卷积：连续PERSISTENT_DAYS天为1时，卷积结果=PERSISTENT_DAYS
            conv_result = np.convolve(pixel_series, window, mode="valid")
            # 标记事件起始位置
            event_starts = np.where(conv_result == PERSISTENT_DAYS)[0]
            # 去重：相邻起始位置属于同一事件
            if len(event_starts) > 0:
                unique_starts = [event_starts[0]]
                for s in event_starts[1:]:
                    if s > unique_starts[-1] + PERSISTENT_DAYS - 1:
                        unique_starts.append(s)
                persistent_count[i, j] = len(unique_starts)

    return persistent_count


def clip_to_study_area(arr, ref_info):
    """将结果裁剪到研究区"""
    if arr is None:
        return None, None

    # 临时写入内存栅格
    profile = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width": arr.shape[1],
        "count": 1,
        "dtype": arr.dtype,
        "crs": ref_info["crs"],
        "transform": ref_info["transform"],
        "nodata": np.uint16(65535)
    }

    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(**profile) as mem_dst:
            mem_dst.write(arr, 1)
            # 裁剪到研究区
            clipped_arr, clipped_transform = mask(
                mem_dst, ref_info["geoms"], crop=True, filled=True,
                nodata=np.uint16(65535)
            )
    return clipped_arr[0], clipped_transform  # 移除通道维度


# ------------------ 时间尺度汇总 ------------------
def get_yearly_daily_tifs(year, temp_root):
    """获取单年所有日尺度温度TIFF"""
    yearly_tifs = []
    year_dir = os.path.join(temp_root, str(year))
    if not os.path.exists(year_dir):
        return yearly_tifs

    # 按月份顺序收集日TIFF
    for month in range(1, 13):
        monthly_tifs = list_daily_tifs(year_dir, month)
        yearly_tifs.extend(monthly_tifs)
    return yearly_tifs


def get_seasonal_daily_tifs(season_name, season_months, year, temp_root):
    """获取单年指定季节的日尺度温度TIFF"""
    seasonal_tifs = []
    year_dir = os.path.join(temp_root, str(year))
    prev_year_dir = os.path.join(temp_root, str(year - 1)) if year > YEAR_START else None

    for month in season_months:
        if month in [1, 2] and season_name == "Winter":
            # 冬季1-2月属于上一年度的冬季
            if prev_year_dir and os.path.exists(prev_year_dir):
                monthly_tifs = list_daily_tifs(prev_year_dir, month)
                seasonal_tifs.extend(monthly_tifs)
        else:
            # 其他季节/月份属于当前年度
            if os.path.exists(year_dir):
                monthly_tifs = list_daily_tifs(year_dir, month)
                seasonal_tifs.extend(monthly_tifs)
    return seasonal_tifs


# ------------------ 主流程 ------------------
def process_frost_events():
    """主流程：处理冰冻日和持续冰冻事件"""
    # 初始化40年汇总数组
    agg_data = {
        # 冰冻日：年汇总（40年）+ 季节汇总（40年春/夏/秋/冬）
        "frost_days": {
            "yearly_all": None,
            "seasonal": {s: None for s in SEASONS.keys()}
        },
        # 持续冰冻：年汇总（40年）+ 季节汇总（40年春/夏/秋/冬）
        "persistent_frost": {
            "yearly_all": None,
            "seasonal": {s: None for s in SEASONS.keys()}
        },
        # 参考信息
        "ref_info": None
    }

    # 1. 处理单年数据（1981-2020）
    for year in range(YEAR_START, YEAR_END + 1):
        print(f"=== 开始处理 {year} 年 ===")
        # 获取单年参考信息（首次初始化）
        year_dir = os.path.join(TEMP_ROOT, str(year))
        ref_tif = find_ref_tif(year_dir)
        if not ref_tif:
            print(f"警告：{year} 年未找到有效温度TIFF，跳过该年！")
            continue
        if agg_data["ref_info"] is None:
            agg_data["ref_info"] = build_mask_and_ref_info(ref_tif, XJ_SHP)

        # ------------------ 单年冰冻日计算 ------------------
        yearly_tifs = get_yearly_daily_tifs(year, TEMP_ROOT)
        if not yearly_tifs:
            print(f"警告：{year} 年无有效日温度数据，跳过冰冻日计算！")
            continue

        # 计算单年冰冻掩膜→冰冻日总数→裁剪
        yearly_frost_masks = compute_daily_frost_mask(yearly_tifs, agg_data["ref_info"])
        yearly_frost_days = compute_frost_days(yearly_frost_masks)
        if yearly_frost_days is None:
            print(f"警告：{year} 年冰冻日计算失败！")
            continue

        # 裁剪到研究区
        yearly_frost_days_clip, yearly_transform = clip_to_study_area(
            yearly_frost_days, agg_data["ref_info"]
        )

        # 保存单年冰冻日结果
        yearly_frost_path = os.path.join(
            OUTPUT_ROOT, "Yearly", str(year),
            f"{year}_frost_days.tif"
        )
        write_with_stats(
            yearly_frost_path,
            yearly_frost_days_clip,
            agg_data["ref_info"]["crs"],
            yearly_transform,
            "uint16",
            np.uint16(65535)
        )
        print(f"已保存 {year} 年冰冻日结果：{yearly_frost_path}")

        # 更新40年冰冻日汇总
        if agg_data["frost_days"]["yearly_all"] is None:
            agg_data["frost_days"]["yearly_all"] = yearly_frost_days_clip.copy()
        else:
            valid_mask = (yearly_frost_days_clip != np.uint16(65535))
            agg_data["frost_days"]["yearly_all"][valid_mask] += yearly_frost_days_clip[valid_mask]

        # ------------------ 单年持续冰冻事件计算 ------------------
        yearly_persistent = compute_persistent_frost(yearly_frost_masks)
        if yearly_persistent is None:
            print(f"警告：{year} 年持续冰冻事件计算失败！")
            continue

        # 裁剪到研究区
        yearly_persistent_clip, _ = clip_to_study_area(
            yearly_persistent, agg_data["ref_info"]
        )

        # 保存单年持续冰冻事件结果
        yearly_persistent_path = os.path.join(
            OUTPUT_ROOT, "Yearly", str(year),
            f"{year}_persistent_frost.tif"
        )
        write_with_stats(
            yearly_persistent_path,
            yearly_persistent_clip,
            agg_data["ref_info"]["crs"],
            yearly_transform,
            "uint16",
            np.uint16(65535)
        )
        print(f"已保存 {year} 年持续冰冻事件结果：{yearly_persistent_path}")

        # 更新40年持续冰冻事件汇总
        if agg_data["persistent_frost"]["yearly_all"] is None:
            agg_data["persistent_frost"]["yearly_all"] = yearly_persistent_clip.copy()
        else:
            valid_mask = (yearly_persistent_clip != np.uint16(65535))
            agg_data["persistent_frost"]["yearly_all"][valid_mask] += yearly_persistent_clip[valid_mask]

        # ------------------ 季节尺度计算 ------------------
        for season_name, season_months in SEASONS.items():
            # 获取季节日数据（处理冬季跨年度）
            seasonal_tifs = get_seasonal_daily_tifs(
                season_name, season_months, year, TEMP_ROOT
            )
            if not seasonal_tifs:
                print(f"警告：{year} 年 {season_name} 无有效日温度数据，跳过！")
                continue

            # 计算季节冰冻掩膜
            seasonal_frost_masks = compute_daily_frost_mask(
                seasonal_tifs, agg_data["ref_info"]
            )

            # 计算季节冰冻日
            seasonal_frost_days = compute_frost_days(seasonal_frost_masks)
            if seasonal_frost_days is None:
                print(f"警告：{year} 年 {season_name} 冰冻日计算失败！")
                continue

            # 裁剪到研究区
            seasonal_frost_clip, seasonal_transform = clip_to_study_area(
                seasonal_frost_days, agg_data["ref_info"]
            )

            # 更新40年季节冰冻日汇总
            if agg_data["frost_days"]["seasonal"][season_name] is None:
                agg_data["frost_days"]["seasonal"][season_name] = seasonal_frost_clip.copy()
            else:
                valid_mask = (seasonal_frost_clip != np.uint16(65535))
                agg_data["frost_days"]["seasonal"][season_name][valid_mask] += seasonal_frost_clip[valid_mask]

            # 计算季节持续冰冻事件
            seasonal_persistent = compute_persistent_frost(seasonal_frost_masks)
            if seasonal_persistent is None:
                print(f"警告：{year} 年 {season_name} 持续冰冻事件计算失败！")
                continue

            # 裁剪到研究区
            seasonal_persistent_clip, _ = clip_to_study_area(
                seasonal_persistent, agg_data["ref_info"]
            )

            # 更新40年季节持续冰冻事件汇总
            if agg_data["persistent_frost"]["seasonal"][season_name] is None:
                agg_data["persistent_frost"]["seasonal"][season_name] = seasonal_persistent_clip.copy()
            else:
                valid_mask = (seasonal_persistent_clip != np.uint16(65535))
                agg_data["persistent_frost"]["seasonal"][season_name][valid_mask] += seasonal_persistent_clip[
                    valid_mask]

        print(f"=== {year} 年处理完成 ===\n")

    # 2. 保存40年汇总结果
    if agg_data["ref_info"] is None:
        print("错误：未处理任何有效数据，无法生成汇总结果！")
        return

    # 创建汇总结果目录
    all_years_dir = os.path.join(OUTPUT_ROOT, "AllYears")
    os.makedirs(all_years_dir, exist_ok=True)

    # 保存40年冰冻日汇总
    if agg_data["frost_days"]["yearly_all"] is not None:
        frost_all_path = os.path.join(all_years_dir, "AllYears_frost_days.tif")
        write_with_stats(
            frost_all_path,
            agg_data["frost_days"]["yearly_all"],
            agg_data["ref_info"]["crs"],
            agg_data["ref_info"]["transform"],
            "uint16",
            np.uint16(65535)
        )
        print(f"已保存40年冰冻日汇总结果：{frost_all_path}")

    # 保存40年持续冰冻事件汇总
    if agg_data["persistent_frost"]["yearly_all"] is not None:
        persistent_all_path = os.path.join(all_years_dir, "AllYears_persistent_frost.tif")
        write_with_stats(
            persistent_all_path,
            agg_data["persistent_frost"]["yearly_all"],
            agg_data["ref_info"]["crs"],
            agg_data["ref_info"]["transform"],
            "uint16",
            np.uint16(65535)
        )
        print(f"已保存40年持续冰冻事件汇总结果：{persistent_all_path}")

    # 保存40年季节汇总结果
    for season_name in SEASONS.keys():
        # 季节冰冻日汇总
        if agg_data["frost_days"]["seasonal"][season_name] is not None:
            season_frost_path = os.path.join(
                all_years_dir, f"AllYears_{season_name}_frost_days.tif"
            )
            write_with_stats(
                season_frost_path,
                agg_data["frost_days"]["seasonal"][season_name],
                agg_data["ref_info"]["crs"],
                agg_data["ref_info"]["transform"],
                "uint16",
                np.uint16(65535)
            )
            print(f"已保存40年{season_name}冰冻日汇总结果：{season_frost_path}")

        # 季节持续冰冻事件汇总
        if agg_data["persistent_frost"]["seasonal"][season_name] is not None:
            season_persistent_path = os.path.join(
                all_years_dir, f"AllYears_{season_name}_persistent_frost.tif"
            )
            write_with_stats(
                season_persistent_path,
                agg_data["persistent_frost"]["seasonal"][season_name],
                agg_data["ref_info"]["crs"],
                agg_data["ref_info"]["transform"],
                "uint16",
                np.uint16(65535)
            )
            print(f"已保存40年{season_name}持续冰冻事件汇总结果：{season_persistent_path}")

    print("\n所有数据处理完成！")


if __name__ == "__main__":
    process_frost_events()
