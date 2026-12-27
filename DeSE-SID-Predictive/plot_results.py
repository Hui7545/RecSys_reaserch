"""Plot validation sensitivity and paired test differences for the SID experiment."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from beauty_data import DIAGNOSTICS

sys.path.append(str(DIAGNOSTICS))
from plot import chinese_fonts


TEAL = "#00776F"
INK = "#173749"
MUTED = "#586B79"
BLUE = "#476DA1"
CONTROLS = [("base", "原 DeSE-SID"), ("se", "相邻图纯结构熵"),
            ("window_se", "五步图纯结构熵"), ("adjacent", "单步预测目标")]


def validation_panel(ax, selection):
    for scope, name, color, marker in (("all", "单步历史", BLUE, "s"), ("history", "五步历史", TEAL, "o")):
        rows = [row for row in selection["validation"] if row["scope"] == scope]
        y = [row["mean_nll"] for row in rows]
        ax.plot(range(len(y)), y, lw=2.3, marker=marker, ms=6, label=name, color=color)
        ax.set_xticks(range(len(y)), [f"{row['lambda']:g}" for row in rows])
        if scope == "history":
            idx = int(np.argmin(y))
            ax.annotate(f"{y[idx]:.4f}", (idx, y[idx]), xytext=(0, -16), textcoords="offset points",
                        ha="center", va="top", color=TEAL, fontweight="bold")
    ax.set_title("验证集商品码长（bit）", loc="left", pad=13, fontweight="bold")
    ax.set_xlabel("预测项权重 λ", labelpad=7)
    ax.set_ylim(12.14, 12.30)
    ax.set_yticks([12.15, 12.18, 12.21, 12.24, 12.27, 12.30])
    ax.grid(axis="y", color="#DFE7EB", lw=0.8)
    ax.legend(loc="upper left", frameon=False, fontsize=10)


def difference_panel(ax, report, key, title, label, scale, limits):
    for i, (name, _) in enumerate(CONTROLS):
        row = report["paired"][f"history_minus_{name}"]["all"][key]
        mean = scale * row["difference"]
        lo, hi = sorted(scale * v for v in row["ci95"])
        color = TEAL if lo > 0 else MUTED
        ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], color=color, capsize=4,
                    elinewidth=1.9, capthick=1.5, marker="o", ms=6, zorder=3)
        ax.text(mean, i - .19, f"{mean:+.4f}", va="bottom", ha="center", color=color, fontsize=10)
    ax.set_yticks(range(len(CONTROLS)), [name for _, name in CONTROLS])
    ax.set_ylim(len(CONTROLS) - .55, -.72)
    ax.set_title(title, loc="left", pad=13, fontweight="bold")
    ax.set_xlabel(label, labelpad=7)
    ax.set_xlim(*limits)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="x", color="#DFE7EB", lw=0.8)
    ax.axvline(0, color="#8195A2", ls="--", lw=1.1)


def draw(directory):
    selection = json.loads((directory / "selection.json").read_text())
    report = json.loads((directory / "test.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.3))
    fig.subplots_adjust(left=.062, right=.982, bottom=.22, top=.73, wspace=.56)
    fig.text(.062, .91, "五步历史预测目标对 SID 码本的影响", fontsize=21, weight="bold", color=INK)
    fig.text(.062, .838, "Beauty 5-core   /   三个初始化种子   /   22,363 名测试用户   /   固定五层条件概率探针",
             fontsize=11.5, color=MUTED)
    for axis in axes:
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.spines["bottom"].set_color("#A9B9C1")
        axis.tick_params(length=0, pad=6, labelcolor=MUTED)
        axis.set_axisbelow(True)
    validation_panel(axes[0], selection)
    difference_panel(axes[1], report, "nll", "测试集节省的码长", "对照减去新目标（bit）", -1, (-.005, .075))
    difference_panel(axes[2], report, "ndcg10", "测试集 NDCG@10 变化", "新目标减去对照（百分点）", 100, (-.014, .17))
    fig.text(.062, .05, "中、右图的横线为用户配对 95% 区间。先在同一用户内平均三个种子，再计算差值和标准误。",
             color=MUTED, fontsize=10)
    fig.savefig(directory / "results.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs/Beauty")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        fonts = chinese_fonts(Path(tmp))
        with plt.rc_context({"font.family": fonts, "font.size": 10.5, "axes.titlesize": 13,
                             "text.color": INK, "axes.labelcolor": MUTED}):
            draw(args.output)
