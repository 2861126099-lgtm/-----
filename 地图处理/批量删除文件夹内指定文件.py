import os
import shutil
import logging

# -------------------------- 1. 配置参数（按需求修改） --------------------------
# 根目录：存放1980-2020年份文件夹的总目录
ROOT_DIR = r"E:\Pythondatadorenew\1980-2020R"
# 要删除的两个子文件夹名称（固定）
TARGET_FOLDERS = ["Final", "Percentile"]
# 年份范围：1980-2020（包含2020，range需写2021）
YEAR_START = 1980
YEAR_END = 2020

# -------------------------- 2. 配置日志（清晰显示操作过程） --------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]  # 日志输出到控制台
)
logger = logging.getLogger(__name__)


# -------------------------- 3. 核心删除函数 --------------------------
def delete_target_folders_in_year(year_folder_path, target_folders):
    """
    删除单个年份文件夹下的指定子文件夹
    :param year_folder_path: 年份文件夹路径（如E:\...\1980）
    :param target_folders: 要删除的子文件夹名称列表（如["Final", "Percentile"]）
    """
    # 1. 检查年份文件夹是否存在（避免路径错误）
    if not os.path.exists(year_folder_path):
        logger.warning(f"⚠️  年份文件夹不存在，跳过：{year_folder_path}")
        return

    logger.info(f"\n📂 正在处理年份文件夹：{os.path.basename(year_folder_path)}")

    # 2. 遍历要删除的两个目标文件夹
    for target in target_folders:
        # 构建目标文件夹的完整路径
        target_path = os.path.join(year_folder_path, target)

        # 3. 检查目标文件夹是否存在
        if os.path.exists(target_path):
            # 确认是文件夹（避免误删文件）
            if os.path.isdir(target_path):
                try:
                    # 强制删除文件夹及内部所有内容（shutil.rmtree）
                    shutil.rmtree(target_path)
                    logger.success(f"✅ 已删除目标文件夹：{target_path}")
                except Exception as e:
                    # 捕获异常（如权限不足、文件夹被占用）
                    logger.error(f"❌ 删除 {target_path} 失败：{str(e)}（请检查权限或是否被占用）")
            else:
                logger.warning(f"⚠️ {target_path} 不是文件夹，跳过（仅删除文件夹）")
        else:
            logger.info(f"ℹ️  目标文件夹不存在，跳过：{target_path}")


# -------------------------- 4. 批量执行（遍历1980-2020年份） --------------------------
def batch_delete():
    # 安全提示（避免误操作）
    logger.warning("=" * 50)
    logger.warning("⚠️  警告：此操作将永久删除1980-2020年每个文件夹下的【Final】和【Percentile】文件夹！")
    logger.warning("⚠️  建议先备份重要数据，确认无误后再执行！")
    confirm = input("请输入 'yes' 确认执行删除操作，输入其他内容取消：").strip().lower()
    if confirm != "yes":
        logger.info("✅ 已取消删除操作，程序退出。")
        return

    logger.info("\n" + "=" * 50)
    logger.info(f"开始批量删除：{YEAR_START}-{YEAR_END}年文件夹下的{TARGET_FOLDERS}")
    logger.info(f"根目录：{ROOT_DIR}")
    logger.info("=" * 50)

    # 遍历1980-2020年份（range左闭右开，需写YEAR_END+1）
    for year in range(YEAR_START, YEAR_END + 1):
        # 构建年份文件夹路径（如E:\...\1980）
        year_folder = os.path.join(ROOT_DIR, str(year))
        # 执行删除操作
        delete_target_folders_in_year(year_folder, TARGET_FOLDERS)

    logger.info("\n" + "=" * 50)
    logger.info("批量删除操作已完成！")
    logger.info("=" * 50)


# -------------------------- 5. 运行程序 --------------------------
if __name__ == "__main__":
    batch_delete()