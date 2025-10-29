import os, re, glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ① 改成你的父目录（其下有 WW/WD/CW/CD/EndingForXX/AllYears/）
BASE = r"E:\Pythondatadorenew\OPTDuration"

def find_csv(ev, pxx="90"):
    pat = os.path.join(BASE, ev, f"EndingFor{ev}", "AllYears", f"EP_Coverage_timeseries_P{pxx}_*.csv")
    files = glob.glob(pat)
    return files[0] if files else None

series = {}
for ev in ["WW","WD","CW","CD"]:
    fp = find_csv(ev, "90")
    if fp:
        df = pd.read_csv(fp)
        # 保障列名兼容（Year, Coverage）
        y = df.columns[0]; c = df.columns[1]
        s = pd.Series(df[c].values * 100.0 if df[c].max()<=1 else df[c].values, index=df[y].values)
        series[ev] = s.sort_index()

if not series:
    raise SystemExit("找不到任何 EP 覆盖度 CSV。")

# ② 合并为 DataFrame 并计算 5 年滚动均值
years = sorted(set().union(*[s.index for s in series.values()]))
data = pd.DataFrame({k: series[k].reindex(years) for k in series})
roll = data.rolling(window=5, min_periods=1, center=True).mean()

# ③ 画图（主曲线+淡色滚动均值；统一坐标；线末标注数值）
fig, ax = plt.subplots(figsize=(9,4.5), dpi=300)
colors = {"WW":"tab:green","WD":"tab:orange","CW":"tab:blue","CD":"tab:purple"}
for ev in ["WW","WD","CW","CD"]:
    if ev in data:
        ax.plot(years, data[ev], lw=1.8, label=ev, color=colors.get(ev,"tab:gray"))
        ax.plot(years, roll[ev], lw=3.0, alpha=0.35, color=colors.get(ev,"tab:gray"))
        # 末尾标签
        last_y = data[ev].dropna().iloc[-1]
        last_x = data[ev].dropna().index[-1]
        ax.text(last_x+0.4, last_y, f"{ev} {last_y:.1f}%", color=colors.get(ev,"tab:gray"),
                va="center", fontsize=9)

ax.set_xlim(min(years)-0.5, max(years)+1.5)
ax.set_ylim(0, max(5, np.nanmax(data.values))*1.05)
ax.set_ylabel("EP Coverage (%)")
ax.set_xlabel("Year")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left", ncol=4, frameon=False)
fig.tight_layout()
out_png = os.path.join(BASE, "EP_Coverage_P90_all_events.png")
fig.savefig(out_png, dpi=300)
print("已保存：", out_png)
