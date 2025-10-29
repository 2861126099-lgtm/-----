import os
import rasterio
from rasterio.mask import mask
import fiona
import numpy as np
from tqdm import tqdm

# -------------------------- 1. 路径配置（按你的实际路径固定） --------------------------
# 源文件路径：全国TIFF文件所在文件夹（文件名格式：1981-01-01.tif）
SOURCE_TIF_DIR = r"E:\pythonDataDo\YearsOfRain\1985ALL\1985Y"
# 裁剪边界：新疆省级边界SHP文件
XINJIANG_SHP = r"E:\pythonDataDo\XinJiang\新疆省级边界.shp"
# 目标根路径：最终结果的根目录（1981文件夹下）
DEST_ROOT = r"E:\Pythondatadorenew\1980-2020R\1985"
# 目标子路径：After文件夹（存放Month01~Month12）
AFTER_DIR = os.path.join(DEST_ROOT, "After")


# -------------------------- 2. 文件夹创建函数（自动生成Month01~Month12） --------------------------
def create_month_folders():
    """
    在 AFTER_DIR 下创建 Month01 到 Month12 共12个月份文件夹
    若文件夹已存在，不重复创建（避免报错）
    """
    # 先创建After文件夹
    if not os.path.exists(AFTER_DIR):
        os.makedirs(AFTER_DIR)
        print(f"✅ 已创建 After 文件夹：{AFTER_DIR}")
    else:
        print(f"ℹ️  After 文件夹已存在：{AFTER_DIR}")

    # 再创建12个月份文件夹
    for month in range(1, 13):
        month_folder = os.path.join(AFTER_DIR, f"Month{month:02d}")  # 格式：Month01, Month02...
        if not os.path.exists(month_folder):
            os.makedirs(month_folder)
            print(f"✅ 已创建月份文件夹：{month_folder}")
        else:
            print(f"ℹ️  月份文件夹已存在：{month_folder}")


# -------------------------- 3. 文件名解析函数（适配1981-01-01.tif格式） --------------------------
def extract_month_from_filename(filename):
    """
    从文件名（如1981-01-01.tif）中提取月份
    返回：整数月份（如1），若解析失败返回None
    """
    # 步骤1：去掉文件名后缀（.tif），得到纯日期字符串（如1981-01-01）
    date_str = os.path.splitext(filename)[0]  # splitext会分割成["1981-01-01", ".tif"]

    # 步骤2：按“-”分割日期字符串（如["1981", "01", "01"]）
    date_parts = date_str.split("-")

    # 步骤3：验证格式是否正确（必须是3段，且第二段是月份）
    if len(date_parts) != 3:
        print(f"❌ 文件名格式错误（非年-月-日）：{filename}")
        return None

    month_str = date_parts[1]  # 第二段是月份（如"01"）
    # 验证月份是否为1-12的数字
    if not month_str.isdigit():
        print(f"❌ 月份不是数字：{filename}（提取到的月份：{month_str}）")
        return None

    month = int(month_str)
    if 1 <= month <= 12:
        return month
    else:
        print(f"❌ 月份超出范围（1-12）：{filename}（提取到的月份：{month}）")
        return None


# -------------------------- 4. TIFF裁剪函数（按新疆边界裁剪） --------------------------
def crop_tif(source_tif_path, dest_tif_path):
    """
    按新疆边界裁剪单个TIFF文件
    参数：
        source_tif_path：源TIFF文件路径
        dest_tif_path：裁剪后保存的路径
    返回：True（成功）/False（失败）
    """
    try:
        # 步骤1：读取新疆边界SHP的几何信息
        with fiona.open(XINJIANG_SHP, "r", encoding="utf-8") as shp_file:
            # 提取SHP中的所有几何体（通常边界是一个多边形，所以取第一个即可）
            geometries = [feature["geometry"] for feature in shp_file]
            if not geometries:
                print(f"❌ 新疆边界SHP文件中无有效几何数据：{XINJIANG_SHP}")
                return False

        # 步骤2：读取源TIFF文件，执行裁剪
        with rasterio.open(source_tif_path) as src:
            # mask函数：按几何体裁剪，crop=True表示只保留裁剪区域
            out_image, out_transform = mask(
                dataset=src,
                shapes=geometries,
                crop=True,
                all_touched=True,  # 边缘像元只要接触边界就保留（避免漏区域）
                nodata=src.nodata  # 保留源文件的NoData值
            )

            # 步骤3：更新裁剪后文件的元数据（尺寸、坐标等会变化）
            out_meta = src.meta.copy()
            out_meta.update({
                "driver": "GTiff",  # 保存为TIFF格式
                "height": out_image.shape[1],  # 裁剪后图像的高度（原格式：(波段数, 高度, 宽度)）
                "width": out_image.shape[2],  # 裁剪后图像的宽度
                "transform": out_transform  # 裁剪后的地理坐标变换
            })

        # 步骤4：保存裁剪后的文件
        with rasterio.open(dest_tif_path, "w", **out_meta) as dest:
            dest.write(out_image)  # 写入裁剪后的图像数据

        return True

    except Exception as e:
        # 捕获所有异常（如文件损坏、权限不足等）
        print(f"❌ 裁剪文件失败：{os.path.basename(source_tif_path)}，错误：{str(e)}")
        return False


# -------------------------- 5. 主函数（串联所有流程） --------------------------
def batch_process_tifs():
    # 步骤1：创建文件夹结构（After/Month01~Month12）
    create_month_folders()

    # 步骤2：获取源文件夹中所有TIFF文件
    # 只筛选后缀为.tif的文件（不区分大小写，如.TIF也会被识别）
    tif_files = [f for f in os.listdir(SOURCE_TIF_DIR) if f.lower().endswith(".tif")]

    if not tif_files:
        print(f"❌ 在源文件夹 {SOURCE_TIF_DIR} 中未找到任何TIFF文件！")
        return

    print(f"\n✅ 共找到 {len(tif_files)} 个TIFF文件，开始批量裁剪...\n")

    # 步骤3：初始化统计变量
    success_count = 0  # 成功裁剪的文件数
    fail_count = 0  # 失败的文件数
    skip_count = 0  # 跳过的文件数（解析月份失败）

    # 步骤4：遍历所有TIFF文件，批量处理（带进度条）
    for filename in tqdm(tif_files, desc="裁剪进度", unit="文件"):
        # 4.1 解析月份
        month = extract_month_from_filename(filename)
        if month is None:
            skip_count += 1
            continue

        # 4.2 构建源文件路径和目标文件路径
        source_path = os.path.join(SOURCE_TIF_DIR, filename)
        # 目标路径：After/MonthXX/原文件名（如After/Month01/1981-01-01.tif）
        month_folder = os.path.join(AFTER_DIR, f"Month{month:02d}")
        dest_path = os.path.join(month_folder, filename)

        # 4.3 执行裁剪
        if crop_tif(source_path, dest_path):
            success_count += 1
        else:
            fail_count += 1

    # 步骤5：输出处理结果统计
    print("\n" + "=" * 50)
    print("批量裁剪处理完成！")
    print(f"总文件数：{len(tif_files)}")
    print(f"✅ 成功：{success_count} 个")
    print(f"❌ 失败：{fail_count} 个")
    print(f"⚠️  跳过：{skip_count} 个（月份解析失败）")
    print(f"\n📁 结果保存根目录：{AFTER_DIR}")
    print("=" * 50)


# -------------------------- 6. 运行程序 --------------------------
if __name__ == "__main__":
    # 安全确认（避免误操作）
    print("=" * 60)
    print("⚠️  警告：此程序将执行以下操作：")
    print(f"1. 读取 {SOURCE_TIF_DIR} 中的所有TIFF文件（格式：1981-01-01.tif）")
    print(f"2. 按 {XINJIANG_SHP} 中的新疆边界裁剪文件")
    print(f"3. 将裁剪结果按月份放入 {AFTER_DIR}/Month01~Month12")
    print("⚠️  建议先备份源文件，确认无误后再执行！")
    print("=" * 60)

    confirm = input("请输入 'yes' 确认执行，输入其他内容取消：").strip().lower()
    if confirm == "yes":
        batch_process_tifs()
    else:
        print("✅ 已取消操作，程序退出。")