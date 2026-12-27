"""研究报告插图 (PNG, 200dpi)。所有数字来自 report/stats.json 与 exp/cache 中的验证分数, 不涉及测试标签。
用法: python -X utf8 report/figs.py     (使用系统 Python 的 matplotlib)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exp"))
from configs import MLP_FAMILY
from data import load_data, split_train

FIG = ROOT / "report" / "fig"
CACHE = ROOT / "exp" / "cache"
FIG.mkdir(exist_ok=True)

available = {f.name for f in fm.fontManager.ttflist}
CN = next((n for n in ["SimSun", "Microsoft YaHei", "SimHei", "STSong"] if n in available), "sans-serif")
plt.rcParams.update({
    "font.family": ["Times New Roman", CN], "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444",
    "savefig.dpi": 200, "figure.dpi": 110,
})
BLUE, BROWN, GREEN, RED, GREY = "#6B9DAD", "#C49B72", "#7BA68A", "#B87472", "#B0B0B0"
st = json.loads((ROOT / "report" / "stats.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("已生成", name)


# ---------- 图2-1 数据特点 ----------
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
ax = axes[0]
cats = ["1 个症状", "2 个症状", "≥3 个症状"]
tr = [st["sym_train"]["one"], st["sym_train"]["two"], st["sym_train"]["three"]]
te = [st["sym_test"]["one"], st["sym_test"]["two"], st["sym_test"]["three"]]
x = np.arange(3)
ax.bar(x - 0.19, tr, 0.36, color=GREY, label="训练集")
ax.bar(x + 0.19, te, 0.36, color=BLUE, label="测试集")
for xi, v in zip(x - 0.19, tr):
    ax.text(xi, v + 0.012, "%.1f%%" % (100 * v), ha="center", fontsize=8, color="#444444")
for xi, v in zip(x + 0.19, te):
    ax.text(xi, v + 0.012, "%.1f%%" % (100 * v), ha="center", fontsize=8, color="#444444")
ax.set_xticks(x)
ax.set_xticklabels(cats)
ax.set_ylim(0, 0.86)
ax.set_ylabel("记录占比")
ax.set_title("(a) 每条记录的症状数", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
j = st["jaccard"]
vals = [j["adjacent"], j["dist5"], j["random"]]
bars = ax.bar(["相邻记录对\n(距离 1)", "距离 5 的\n记录对", "随机记录对"], vals,
              color=[BLUE, "#9DBEC8", GREY], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.003, "%.3f" % v, ha="center", fontsize=8.5)
ax.set_ylim(0, 0.165)
ax.set_ylabel("处方 Jaccard 相似度（均值）")
ax.set_title("(b) 处方在训练序列中的近重复程度", fontsize=10)
ax.grid(axis="y", alpha=0.3)
save(fig, "fig2-1_data.png")

# ---------- 图2-2 测试集症状构成偏移 ----------
over = [("食欲不振", 47, 114), ("心悸", 138, 203), ("胸闷", 108, 159), ("腹泻", 21, 76), ("疲乏", 16, 57),
        ("头晕", 255, 243), ("健忘", 200, 128), ("嗳气", 65, 72)]
under = [("手足厥冷", 155, 15), ("发黄", 180, 13), ("肠鸣", 289, 39), ("干呕", 225, 27), ("腹满", 422, 65),
         ("潮热", 542, 69), ("目昏", 620, 91), ("壮热", 1154, 201)]
items = sorted(over + under, key=lambda t: t[2] / (t[1] + t[2]))
fig, ax = plt.subplots(figsize=(7.4, 3.6))
pct = [100 * c / (a + c) for _, a, c in items]
cols = [BROWN if it in over else GREEN for it in items]
bars = ax.barh([n for n, _, _ in items], pct, color=cols, height=0.62)
ax.set_ylim(-0.6, len(items) + 0.5)
ax.axvline(20, color="#222222", ls="--", lw=1, zorder=1)
ax.text(20.8, len(items) - 0.05, "逐条随机划分的期望值 20%", fontsize=8.5, va="center", zorder=4)
for b, v, (_, a, c) in zip(bars, pct, items):
    ax.text(v + 0.8, b.get_y() + b.get_height() / 2, "%.1f%%  (%d/%d)" % (v, a, c),
            va="center", fontsize=8, zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.6))
ax.set_xlim(0, 100)
ax.set_xlabel("该症状的记录落在测试集的比例（括号内：训练条数/测试条数）")
ax.set_title("全体条数 ≥100 的症状中偏离最大的 16 个（棕：过度代表，绿：代表不足）", fontsize=9.5)
ax.grid(axis="x", alpha=0.3)
save(fig, "fig2-2_shift.png")

# ---------- 图3-1 评测协议对照 ----------
versions = ["官方基线\n双塔", "重计数融合", "本方案\n(种子 2026/12)", "5 模型\n集成版"]
plat = [0.17427, 0.18701, 0.19119, 0.18600]
novel = [0.1794, 0.1861, 0.1913, 0.1931]
old = [0.2139, 0.2277, 0.2340, 0.2357]
fig, ax = plt.subplots(figsize=(7.4, 3.2))
x = np.arange(4)
ax.bar(x - 0.26, old, 0.24, color=GREY, label="旧协议：后缀划分验证（全部验证记录）")
ax.bar(x, novel, 0.24, color=BLUE, label="新方子协议预测")
ax.bar(x + 0.26, plat, 0.24, color=BROWN, label="平台实测")
for xi, v in zip(x, novel):
    ax.text(xi, v + 0.003, "%.4f" % v, ha="center", fontsize=7.5)
for xi, v in zip(x + 0.26, plat):
    ax.text(xi, v + 0.003, "%.4f" % v, ha="center", fontsize=7.5)
for xi, v in zip(x - 0.26, old):
    ax.text(xi, v + 0.003, "%.4f" % v, ha="center", fontsize=7.5, color="#555555")
ax.set_xticks(x)
ax.set_xticklabels(versions, fontsize=9)
ax.set_ylim(0.15, 0.255)
ax.set_ylabel("宏平均 F1@5")
ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=1)
ax.grid(axis="y", alpha=0.3)
save(fig, "fig3-1_protocol.png")

# ---------- 图4-1 方法示意 ----------
fig, ax = plt.subplots(figsize=(10.4, 4.3))
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis("off")


def box(x, y, w, h, text, fc="#EEF3F5", ec=BLUE, fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.0, color="#444444"))


box(1, 17, 15, 10, "输入\n症状集合\n(平均 1.5 个)", fc="#F7F4EE", ec=BROWN, bold=True)
box(21, 27, 31, 13, "症状编码器（MLP，1024–512）\n390 维 multi-hot ⊕ 512 维名称向量均值\n→ 805 维 logit", fs=8.4)
box(21, 19.5, 31, 5.5, "训练时以概率 0.3 随机屏蔽活跃症状", fc="#FFFFFF", ec=GREY, fs=7.8)
box(21, 3, 31, 13, "分段检索\n症状组合在训练集出现 n 次\n→ 4 个频次段", fc="#F1F5F0", ec=GREEN, fs=8.4)
box(56, 29.5, 22, 10, "mlp\nSymDropout = 0", fs=8.4)
box(56, 18, 22, 10, "symdrop30\nSymDropout = 0.3", fs=8.4)
box(56, 8, 22, 6.5, "同组合药频计数  log(1 + C)", fc="#F1F5F0", ec=GREEN, fs=8.2)
box(56, 0.5, 22, 6.5, "近邻投票 Top-K  log(1 + V)", fc="#F1F5F0", ec=GREEN, fs=8.2)
box(82, 15, 17, 18, "分段融合\n→ Top-5\n\nS = M + a(n)·wl·log(1+C)\n         + wk·log(1+V)", fc="#FBF3EF", ec=RED, fs=7.8)
ax.text(67, 17.3, "低频段(n=0,1) 取 mlp\n高频段(n≥2) 取 symdrop30", ha="center", va="top", fontsize=7.2, color="#444444")
arrow(16.3, 24.5, 20.6, 33)
arrow(16.3, 19.5, 20.6, 10)
arrow(52.3, 35, 55.6, 34.5)
arrow(52.3, 30, 55.6, 23.5)
arrow(52.3, 12.5, 55.6, 12.5)
arrow(52.3, 7, 55.6, 4.5)
arrow(78.3, 34.5, 81.6, 29.5)
arrow(78.3, 23, 81.6, 25)
arrow(78.3, 12, 81.6, 19.5)
arrow(78.3, 4, 81.6, 16.5)
save(fig, "fig4-1_method.png")

# ---------- 图5-1 候选配置的分数带 ----------
features, labels, test, herbs, symptoms = load_data(ROOT / "data")
_, val_ids = split_train(labels, ratio=0.1, seed=2026)
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
novel = np.load(CACHE / "novel_mx_seed2026.npy") < 0.5 - 1e-9
Yn, gn = Y[novel], Y[novel].sum(1)


def f1n(S):
    top = np.argsort(-S[novel].astype(np.float32), axis=1, kind="stable")[:, :5]
    return float((2 * np.take_along_axis(Yn, top, 1).sum(1) / (5 + gn)).mean())


pure = sorted(f1n(np.load(CACHE / f"sweepA_{n}.npy")) for n in MLP_FAMILY if (CACHE / f"sweepA_{n}.npy").exists())
fig, ax = plt.subplots(figsize=(7.6, 3.7))
xs = np.arange(len(pure))
band = ax.fill_between([-1, len(pure)], 0.1892 - 0.002, 0.1892 + 0.002, color=GREY, alpha=0.2, lw=0)
dots = ax.scatter(xs, pure, s=26, color=BLUE, zorder=3)
h1 = ax.axhline(0.1892, color=BROWN, lw=1.4, ls="--")
h2 = ax.axhline(0.1909, color=GREEN, lw=1.4, ls="--")
ax.axhline(0.19119, color=RED, lw=1.2, ls=":")
ax.axhline(0.19185, color=RED, lw=1.2, ls=":")
h3 = Line2D([0], [0], color=RED, lw=1.2, ls=":")
ax.legend([dots, band, h1, h2, h3], [
    "28 个结构/正则配置的单模型（划分 A，固定 60 轮）", "线上配置 ± 0.002（同配置换种子的本地波动）",
    "线上配置（4 组种子均值）0.1892", "28 成员集成 0.1909", "平台实测 0.1912 / 0.1919"],
    frameon=True, facecolor="white", edgecolor="none", framealpha=0.96, fontsize=7.6, loc="upper left")
ax.set_xlim(-1, len(pure))
ax.set_ylim(0.1635, 0.1945)
ax.set_xticks([])
ax.set_ylabel("新方子协议 F1@5")
ax.set_xlabel("按分数排序的配置编号")
ax.grid(axis="y", alpha=0.3)
save(fig, "fig5-1_band.png")

# ---------- 图5-2 上界 ----------
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
names = ["全局高频\nTop-5", "留一预言机\n精确症状组合", "留一预言机\n主症", "本方案模型\n(纯 symdrop30)"]
vals = [0.1576, 0.1698, 0.1727, 0.1870]
bars = ax.bar(names, vals, color=[GREY, "#9DBEC8", BLUE, BROWN], width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.003, "%.4f" % v, ha="center", fontsize=8.5)
ax.set_ylim(0, 0.215)
ax.set_ylabel("F1@5")
ax.set_title("(a) 留一预言机（无近重复记录总体）与模型（新方子验证记录）", fontsize=9)
ax.tick_params(axis="x", labelsize=8.3)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
x = np.arange(2)
ax.bar(x - 0.19, [0.1688, 0.1806], 0.36, color=BLUE, label="留一预言机（主症条件）")
ax.bar(x + 0.19, [0.1763, 0.2100], 0.36, color=BROWN, label="本方案模型（纯 symdrop30，4 组种子均值）")
for xi, v in zip(x - 0.19, [0.1688, 0.1806]):
    ax.text(xi, v + 0.003, "%.4f" % v, ha="center", fontsize=8.5)
for xi, v in zip(x + 0.19, [0.1763, 0.2100]):
    ax.text(xi, v + 0.003, "%.4f" % v, ha="center", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(["单症状记录\n(67.4%)", "多症状记录\n(32.6%)"], fontsize=8.8)
ax.set_ylim(0, 0.275)
ax.set_title("(b) 分单症状 / 多症状记录", fontsize=9.5)
ax.legend(frameon=False, fontsize=7.6, loc="upper left")
ax.grid(axis="y", alpha=0.3)
save(fig, "fig5-2_ceiling.png")
