# -*- coding: utf-8 -*-
"""
run_postproc_all.py  —— 一键批处理四类事件（WW/WD/CW/CD）
用法：
1) 与 io_utils.py、postproc_persistence.py 放在同一文件夹
2) 仅修改下面“用户区配置”的 PARENT 路径（指向含 WW、WD、CW、CD 四个子目录的父目录）
3) 右键 Run 或在终端执行：python run_postproc_all.py
生成物写入：<PARENT>/<EV>/EndingFor<EV>/AllYears/ 下
"""

import os, re
from io_utils import auto_detect_tag
from postproc_persistence import (
    make_amdur_mean,          # AM-Dur 多年平均（定位最不利走廊）
    plot_season_count_panel,  # 分季持续次数 2×2 面板（识别主导季节）
    make_ep_from_yearly_amdur # EP 频次 + 覆盖度（判断是否扩张）
)

# ====================== 用户区配置（仅改这里） ======================
# 父目录：其下应有 WW\EndingForWW、WD\EndingForWD、CW\EndingForCW、CD\EndingForCD
PARENT = r"E:\Pythondatadorenew\OPTDuration"

# 需要批处理的事件（可按需删改）
EVENTS = ["WW", "WD", "CW", "CD"]

# EP 分位（0.90= P90；如需 P95 改为 0.95）
EP_QUANTILE = 0.90

# 年份范围：None 表示自动扫描 EndingForXX 下的四位年份文件夹；或手填 (1981, 2020)
YEARS = None

# tag 覆盖：文件名中 Year_maxDuration_{tag}_clip.tif 的 {tag}；None=自动识别
TAG_OVERRIDE = None
# ==================================================================


def _find_year_range(root: str):
    """在 root 下找四位数字子目录，返回 (min_year, max_year) 或 None"""
    yrs = []
    for name in os.listdir(root):
        if re.fullmatch(r"\d{4}", name):
            try:
                yrs.append(int(name))
            except:
                pass
    return (min(yrs), max(yrs)) if yrs else None


def _root_for_event(ev: str):
    """
    常见两种层级：
      1) <PARENT>/<EV>/EndingFor<EV>   ← 你的目录是这种
      2) <PARENT>/EndingFor<EV>
    两种都尝试，存在即返回。
    """
    cand1 = os.path.join(PARENT, ev, f"EndingFor{ev}")
    cand2 = os.path.join(PARENT, f"EndingFor{ev}")
    if os.path.isdir(cand1):
        return cand1
    if os.path.isdir(cand2):
        return cand2
    return None


def run_one(ev: str):
    root = _root_for_event(ev)
    if not root:
        print(f"[Skip] 未找到 {ev} 的根目录（期望 {PARENT}\\{ev}\\EndingFor{ev} 或 {PARENT}\\EndingFor{ev}）")
        return

    yr_pair = YEARS or _find_year_range(root)
    if not yr_pair:
        print(f"[Skip] {root} 下未发现四位年份文件夹（如 1981、1982…）")
        return
    y0, y1 = yr_pair
    years = list(range(y0, y1 + 1))

    tag = TAG_OVERRIDE or auto_detect_tag(root, years)
    if not tag:
        # 自动识别失败时给个兜底（可改成你文件名里真实的 tag）
        tag = "XJ_T>_R<="
        print(f"[Warn] 未自动识别 tag，使用默认：{tag}")

    print(f"\n==== {ev} ====")
    print(f"ROOT: {root}")
    print(f"YEARS: {y0}–{y1}")
    print(f"TAG: {tag}")
    print(f"EP_QUANTILE: {EP_QUANTILE}\n")

    # ① AM-Dur 多年平均
    make_amdur_mean(root, tag, years)

    # ② 分季“持续次数”2×2 面板（若缺 AllYears 季节文件，会自动提示并跳过）
    plot_season_count_panel(root, tag)

    # ③ EP 频次 + 覆盖度时间序列
    make_ep_from_yearly_amdur(root, tag, years, q=EP_QUANTILE)


def main():
    print(f"[Start] PARENT = {PARENT}")
    for ev in EVENTS:
        run_one(ev)
    print("\n[Done] 全部完成。输出见各事件目录的 AllYears 子目录。")


if __name__ == "__main__":
    main()
