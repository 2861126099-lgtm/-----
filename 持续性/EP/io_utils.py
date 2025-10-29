# -*- coding: utf-8 -*-
# io_utils.py
import os, glob
import numpy as np
import rasterio
from rasterio.transform import Affine

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path

def read_as_float(fp: str):
    """读单波段栅格为 float32，同时把 nodata 转为 np.nan；返回 (arr, crs, transform, nodata)"""
    with rasterio.open(fp) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata
        if nd is not None:
            arr = np.where(arr == nd, np.nan, arr)
        return arr, src.crs, src.transform, nd

def save_raster_float(out_fp: str, arr_f32: np.ndarray, crs, transform: Affine, nodata: float = -9999.0):
    """保存 float32 GeoTIFF"""
    arr_out = np.where(np.isnan(arr_f32), nodata, arr_f32).astype(np.float32)
    ensure_dir(os.path.dirname(out_fp))
    h, w = arr_out.shape
    with rasterio.open(
        out_fp, "w",
        driver="GTiff",
        height=h, width=w,
        count=1, dtype="float32",
        crs=crs, transform=transform,
        nodata=nodata,
        compress="lzw"
    ) as dst:
        dst.write(arr_out, 1)
    return out_fp

def save_raster_u16(out_fp: str, arr_u16: np.ndarray, crs, transform: Affine, nodata: int = 65535):
    """保存 uint16 GeoTIFF"""
    ensure_dir(os.path.dirname(out_fp))
    h, w = arr_u16.shape
    with rasterio.open(
        out_fp, "w",
        driver="GTiff",
        height=h, width=w,
        count=1, dtype="uint16",
        crs=crs, transform=transform,
        nodata=nodata,
        compress="lzw"
    ) as dst:
        dst.write(arr_u16, 1)
    return out_fp

def auto_detect_tag(output_root: str, years: list[int]):
    """
    在 <root>/<year>/Year_maxDuration_*_clip.tif 中自动识别最常出现的 tag。
    返回 tag 字符串；若未找到返回 None。
    """
    tags = []
    for y in years:
        pat = os.path.join(output_root, str(y), "Year_maxDuration_*_clip.tif")
        for fp in glob.glob(pat):
            name = os.path.basename(fp)
            # Year_maxDuration_{TAG}_clip.tif
            tag = name.replace("Year_maxDuration_", "").replace("_clip.tif", "")
            tags.append(tag)
    if not tags:
        return None
    # 取出现次数最多的 tag
    from collections import Counter
    return Counter(tags).most_common(1)[0][0]
