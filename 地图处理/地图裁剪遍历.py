import os
import rasterio
from rasterio.mask import mask
import fiona
from tqdm import tqdm

# -------------------------- 1. 路径配置（按实际路径确认） --------------------------
# 源文件根路径：包含年份文件夹的上层目录
SOURCE_ROOT_DIR = r"E:\pythonDataDo\YearsOfRain"
# 裁剪边界：新疆省级边界SHP文件
XINJIANG_SHP = r"E:\pythonDataDo\XinJiang\新疆省级边界.shp"
# 目标根路径：裁剪结果保存的根目录
DEST_ROOT = r"E:\Pythondatadorenew\1980-2020R"
# 年份范围：需要处理的年份（可根据实际情况调整）
START_YEAR = 1986
END_YEAR = 2020


# -------------------------- 2. 文件夹创建函数 --------------------------
def create_year_month_folders(year):
    """为指定年份创建目标文件夹结构：目标根目录/年份/After/Month01~Month12"""
    # 创建年份文件夹（如E:\Pythondatadorenew\1980-2020R\1981）
    year_dir = os.path.join(DEST_ROOT, str(year))
    if not os.path.exists(year_dir):
        os.makedirs(year_dir)
        print(f"✅ 已创建年份文件夹：{year_dir}")
    else:
        print(f"ℹ️  年份文件夹已存在：{year_dir}")

    # 创建After文件夹（如E:\...\1981\After）
    after_dir = os.path.join(year_dir, "After")
    if not os.path.exists(after_dir):
        os.makedirs(after_dir)
        print(f"✅ 已创建 After 文件夹：{after_dir}")
    else:
        print(f"ℹ️  After 文件夹已存在：{after_dir}")

    # 创建12个月份文件夹（如E:\...\1981\After\Month01）
    for month in range(1, 13):
        month_folder = os.path.join(after_dir, f"Month{month:02d}")
        if not os.path.exists(month_folder):
            os.makedirs(month_folder)
            print(f"✅ 已创建月份文件夹：{month_folder}")
        else:
            print(f"ℹ️  月份文件夹已存在：{month_folder}")

    return after_dir


# -------------------------- 3. 文件名解析函数 --------------------------
def extract_month_from_filename(filename):
    """从文件名（如1981-01-01.tif）提取月份，返回整数月份（1-12）"""
    # 去掉文件后缀，得到日期字符串
    date_str = os.path.splitext(filename)[0]
    # 按"-"分割为年、月、日
    date_parts = date_str.split("-")

    # 验证格式
    if len(date_parts) != 3:
        print(f"❌ 文件名格式错误（需为年-月-日）：{filename}")
        return None

    month_str = date_parts[1]
    if not month_str.isdigit():
        print(f"❌ 月份不是数字：{filename}（提取到：{month_str}）")
        return None

    month = int(month_str)
    if 1 <= month <= 12:
        return month
    else:
        print(f"❌ 月份超出范围（1-12）：{filename}（提取到：{month}）")
        return None


# -------------------------- 4. TIFF裁剪函数 --------------------------
def crop_tif(source_tif_path, dest_tif_path):
    """按新疆边界裁剪TIFF文件，返回裁剪是否成功"""
    try:
        # 读取SHP边界
        with fiona.open(XINJIANG_SHP, "r", encoding="utf-8") as shp_file:
            geometries = [feature["geometry"] for feature in shp_file]
            if not geometries:
                print(f"❌ SHP文件无有效边界：{XINJIANG_SHP}")
                return False

        # 读取源TIFF并裁剪
        with rasterio.open(source_tif_path) as src:
            out_image, out_transform = mask(
                dataset=src,
                shapes=geometries,
                crop=True,
                all_touched=True,
                nodata=src.nodata
            )

            # 更新元数据
            out_meta = src.meta.copy()
            out_meta.update({
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform
            })

        # 保存裁剪结果
        with rasterio.open(dest_tif_path, "w", **out_meta) as dest:
            dest.write(out_image)

        return True

    except Exception as e:
        print(f"❌ 裁剪失败 {os.path.basename(source_tif_path)}：{str(e)}")
        return False


# -------------------------- 5. 单年份处理函数 --------------------------
def process_year(year):
    """处理单个年份的所有TIFF文件，适配路径：年份/年份Y"""
    # 源文件夹路径（如E:\pythonDataDo\YearsOfRain\1981\1981Y）
    source_tif_dir = os.path.join(SOURCE_ROOT_DIR, str(year), f"{year}Y")

    # 检查源文件夹是否存在
    if not os.path.exists(source_tif_dir):
        print(f"❌ 源文件夹不存在：{source_tif_dir}，已跳过")
        return 0, 0, 0  # 成功数, 失败数, 跳过数

    # 创建目标文件夹结构
    after_dir = create_year_month_folders(year)

    # 获取所有TIFF文件（不区分大小写）
    tif_files = [f for f in os.listdir(source_tif_dir) if f.lower().endswith(".tif")]

    if not tif_files:
        print(f"❌ 源文件夹 {source_tif_dir} 中未找到TIFF文件")
        return 0, 0, 0

    print(f"\n✅ 年份 {year} 找到 {len(tif_files)} 个TIFF文件，开始裁剪...\n")

    # 统计变量
    success_count = 0
    fail_count = 0
    skip_count = 0

    # 批量处理
    for filename in tqdm(tif_files, desc=f"{year}年处理进度", unit="文件"):
        # 解析月份
        month = extract_month_from_filename(filename)
        if month is None:
            skip_count += 1
            continue

        # 构建路径
        source_path = os.path.join(source_tif_dir, filename)
        month_folder = os.path.join(after_dir, f"Month{month:02d}")
        dest_path = os.path.join(month_folder, filename)

        # 裁剪
        if crop_tif(source_path, dest_path):
            success_count += 1
        else:
            fail_count += 1

    # 输出该年份结果
    print(f"\n{year}年处理完成：")
    print(f"总文件数：{len(tif_files)} | 成功：{success_count} | 失败：{fail_count} | 跳过：{skip_count}\n")

    return success_count, fail_count, skip_count


# -------------------------- 6. 主函数（批量处理所有年份） --------------------------
def batch_process_all_years():
    total_success = 0
    total_fail = 0
    total_skip = 0
    total_files = 0

    # 循环处理每个年份
    for year in range(START_YEAR, END_YEAR + 1):
        print("\n" + "=" * 60)
        print(f"开始处理 {year} 年数据")
        print("=" * 60)

        # 处理当前年份
        success, fail, skip = process_year(year)

        # 累计统计
        total_success += success
        total_fail += fail
        total_skip += skip
        total_files += (success + fail + skip)

    # 输出总结果
    print("\n" + "=" * 70)
    print(f"所有年份（{START_YEAR}-{END_YEAR}）处理完成！")
    print(f"总文件数：{total_files}")
    print(f"✅ 成功：{total_success} | ❌ 失败：{total_fail} | ⚠️ 跳过：{total_skip}")
    print(f"结果保存根目录：{DEST_ROOT}")
    print("=" * 70)


# -------------------------- 7. 运行程序 --------------------------
if __name__ == "__main__":
    # 安全提示
    print("=" * 70)
    print("⚠️  操作提示：")
    print(f"1. 即将处理路径格式：{SOURCE_ROOT_DIR}\\年份\\年份Y 下的TIFF文件")
    print(f"2. 处理年份范围：{START_YEAR}-{END_YEAR}")
    print(f"3. 裁剪结果保存到：{DEST_ROOT}")
    print("⚠️  建议先备份源文件，确认后再执行！")
    print("=" * 70)

    confirm = input(f"请输入 'yes' 确认处理{START_YEAR}-{END_YEAR}年数据：").strip().lower()
    if confirm == "yes":
        batch_process_all_years()
    else:
        print("✅ 已取消操作")
