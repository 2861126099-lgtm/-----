import os
import shutil
import logging

# -------------------------- 1. 配置参数（按需求修改） --------------------------
# 根目录：存放1986-2020年份文件夹的总目录
ROOT_DIR = r"E:\Pythondatadorenew\1980-2020R"
# 要保留的子文件夹名称（仅保留此文件夹，其余全部删除）
KEEP_FOLDER_NAME = "After"
# 年份范围：1986-2020（包含2020，range需写2021）
YEAR_START = 1986
YEAR_END = 2020

# -------------------------- 2. 配置日志（清晰跟踪操作过程） --------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]  # 日志输出到控制台，便于查看
)
logger = logging.getLogger(__name__)


# -------------------------- 3. 核心处理函数（单个年份文件夹） --------------------------
def clean_year_folder(year_folder_path, keep_folder_name):
    """
    清理单个年份文件夹：仅保留指定名称的子文件夹，删除其余所有内容
    :param year_folder_path: 单个年份文件夹路径（如E:\...\1986）
    :param keep_folder_name: 要保留的子文件夹名称（如"After"）
    """
    # 1. 检查年份文件夹是否存在（避免路径错误）
    if not os.path.exists(year_folder_path):
        logger.warning(f"⚠️  年份文件夹不存在，跳过处理：{year_folder_path}")
        return

    # 2. 构建要保留的文件夹完整路径
    keep_folder_path = os.path.join(year_folder_path, keep_folder_name)
    year_name = os.path.basename(year_folder_path)  # 提取年份名称（如"1986"）
    logger.info(f"\n📂 开始处理年份文件夹：{year_name}（路径：{year_folder_path}）")

    # 3. 检查要保留的"After"文件夹是否存在
    if not os.path.exists(keep_folder_path):
        logger.warning(
            f"⚠️  要保留的【{keep_folder_name}】文件夹不存在！此年份文件夹下所有内容将被删除（若需保留请终止程序）")
        # 等待用户确认（避免误删无After的年份文件夹）
        confirm = input(f"请输入 'delete' 确认删除{year_name}文件夹下所有内容，输入其他内容跳过：").strip().lower()
        if confirm != "delete":
            logger.info(f"ℹ️  已跳过{year_name}文件夹的删除操作")
            return

    # 4. 遍历年份文件夹下的所有内容（文件/子文件夹）
    for item_name in os.listdir(year_folder_path):
        # 构建当前 item 的完整路径
        item_path = os.path.join(year_folder_path, item_name)

        # 5. 跳过要保留的"After"文件夹，其余全部删除
        if item_path == keep_folder_path:
            logger.info(f"✅ 保留文件夹：{item_path}")
            continue

        # 6. 删除非保留内容（区分文件和文件夹）
        try:
            if os.path.isdir(item_path):
                # 删除子文件夹（含内部所有内容）
                shutil.rmtree(item_path)
                logger.success(f"🗑️  已删除子文件夹：{item_path}")
            else:
                # 删除单个文件（如.txt、.tif等）
                os.remove(item_path)
                logger.success(f"🗑️  已删除文件：{item_path}")
        except Exception as e:
            # 捕获删除异常（如权限不足、文件被占用）
            logger.error(f"❌ 删除 {item_path} 失败：{str(e)}（请检查权限或是否被其他程序占用）")


# -------------------------- 4. 批量执行（遍历1986-2020所有年份） --------------------------
def batch_clean_year_folders():
    # 1. 安全提示（防止误操作，必须手动确认）
    logger.warning("=" * 60)
    logger.warning("⚠️  警告：此操作将对 1986-2020 年每个文件夹执行以下操作：")
    logger.warning(f"   1. 仅保留名为【{KEEP_FOLDER_NAME}】的子文件夹")
    logger.warning("   2. 删除该年份文件夹下的所有其他文件/子文件夹（永久删除，无法恢复）")
    logger.warning("⚠️  强烈建议：先备份重要数据，确认无误后再执行！")
    logger.warning("=" * 60)

    # 手动确认（避免误点运行）
    confirm = input("请输入 'YES'（大写）确认执行批量清理，输入其他内容取消：").strip()
    if confirm != "YES":
        logger.info("✅ 已取消批量清理操作，程序退出。")
        return

    # 2. 遍历1986-2020所有年份（range左闭右开，需写YEAR_END+1）
    logger.info(f"\n📅 开始批量清理：{YEAR_START}-{YEAR_END}年文件夹")
    logger.info(f"📁 根目录：{ROOT_DIR}")
    logger.info("=" * 60)

    # 按年份顺序处理（也可按其他顺序，此处按自然年排序）
    for year in range(YEAR_START, YEAR_END + 1):
        # 构建单个年份文件夹的完整路径（如E:\...\1986）
        year_folder = os.path.join(ROOT_DIR, str(year))
        # 执行清理操作
        clean_year_folder(year_folder, KEEP_FOLDER_NAME)

    # 3. 处理完成提示
    logger.info("\n" + "=" * 60)
    logger.info("🎉 1986-2020年文件夹批量清理操作已全部完成！")
    logger.info(f"💡 每个年份文件夹仅保留了【{KEEP_FOLDER_NAME}】子文件夹")
    logger.info("=" * 60)


# -------------------------- 5. 运行程序 --------------------------
if __name__ == "__main__":
    batch_clean_year_folders()