"""Render the Beauty decoding comparison and support-stratum contributions."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "DeSE-SID-MI" / "diagnostics"))
from plot import chinese_fonts


INK = "#202A36"
MUTED = "#526174"
GRID = "#E6EBF1"
NEUTRAL = "#5F6E80"
BLUE = "#326CB0"
TEAL = "#087F75"
ORANGE = "#AB4E2F"
MODELS = (("rq", "RQ-VAE"), ("text", "纯文本 DeSE"), ("dese", "DeSE"),
          ("predictive", "五步预测"), ("rank", "Rank"))
POLICIES = (("none", "目录约束 T5", NEUTRAL, "o"), ("rerank", "仅重排", BLUE, "s"),
            ("flat", "全程融合", TEAL, "D"))
STRATA = (("lag_1", "1 步"), ("lag_2_to_5", "2–5 步"),
          ("lag_6_to_16", "6–16 步"), ("no_direct_edge", "无直接转移"))


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def style_axis(ax):
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#A9B5C1")
    ax.tick_params(axis="x", color="#A9B5C1", labelcolor=MUTED, pad=6, length=3)
    ax.tick_params(axis="y", length=0, pad=12, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.85)
    ax.set_axisbelow(True)


def plot_codebooks(ax, runs):
    positions = list(range(len(MODELS)))[::-1]
    for row, (name, _) in zip(positions, MODELS, strict=True):
        scores = [100 * runs[name]["methods"][mode]["ndcg@10"] for mode, _, _, _ in POLICIES]
        ax.hlines(row, min(scores), max(scores), linewidth=2.4, color="#CCD7E1", zorder=2)
        for (_, _, color, marker), value in zip(POLICIES, scores, strict=True):
            ax.scatter(value, row, s=68, c=color, marker=marker, edgecolors="white", linewidths=0.85, zorder=3)
            ax.annotate(f"{value:.3f}", (value, row), xytext=(0, 10), textcoords="offset points",
                        ha="center", va="bottom", color=color, fontsize=11, fontweight="bold")
    ax.set_yticks(positions, [label for _, label in MODELS])
    ax.set_ylim(-0.48, 4.62)
    ax.set_xlim(3.4, 6.43)
    ax.set_xticks([3.5, 4.0, 4.5, 5.0, 5.5, 6.0])
    ax.set_xlabel("测试 NDCG@10（%）", color=MUTED, labelpad=10)
    style_axis(ax)


def plot_contributions(ax, strata):
    positions = list(range(len(STRATA)))[::-1]
    labels = []
    for row, (name, label) in zip(positions, STRATA, strict=True):
        group = strata[name]
        gain = group["paired"]["flat_minus_none"]["ndcg@10"]["contribution_to_all_users"] * 100
        labels.append(f'{label} · {group["users"]:,} 人')
        color = TEAL if gain >= 0 else ORANGE
        ax.barh(row, gain, height=0.46, color=color, zorder=2)
        offset, align = (7, "left") if gain >= 0 else (-7, "right")
        ax.annotate(signed(gain), (gain, row), xytext=(offset, 0), textcoords="offset points",
                    ha=align, va="center", color=color, fontsize=11, fontweight="bold")
    ax.axvline(0, color="#7F8D9F", linewidth=1.05, zorder=1)
    ax.set_yticks(positions, labels)
    ax.set_ylim(-0.55, 3.55)
    ax.set_xlim(-0.92, 2.78)
    ax.set_xticks([-0.5, 0, 0.5, 1, 1.5, 2, 2.5], ["−0.5", "0", "0.5", "1.0", "1.5", "2.0", "2.5"])
    ax.set_xlabel("对整体 NDCG@10 增益的贡献（百分点）", color=MUTED, labelpad=10)
    style_axis(ax)


def draw(test, output):
    figure = plt.figure(figsize=(15.0, 7.1), facecolor="white")
    left = figure.add_axes((0.133, 0.222, 0.399, 0.480))
    right = figure.add_axes((0.699, 0.222, 0.264, 0.480))
    plot_codebooks(left, test["codebooks"])
    plot_contributions(right, test["dese_history_support"])

    figure.text(0.060, 0.947, "协同过滤在 Beauty 测试集上的增益", fontsize=25, fontweight="bold", va="top")
    figure.text(0.061, 0.866,
                f'测试用户 {test["users"]:,} 人 · 统一商品目录与历史过滤 · 束宽 20',
                fontsize=12, color=MUTED, va="top")
    figure.text(0.060, 0.793, "五套码本的解码表现", fontsize=16, fontweight="bold", va="center")
    figure.text(0.550, 0.793, "原始 DeSE 的分组贡献", fontsize=16, fontweight="bold", va="center")

    handles = [Line2D([], [], color=color, marker=marker, markersize=7.2, linestyle="none", label=label)
               for _, label, color, marker in POLICIES]
    figure.legend(handles=handles, loc="center left", bbox_to_anchor=(0.058, 0.736),
                  frameon=False, borderpad=0, ncols=3, fontsize=11, columnspacing=1.4, handletextpad=0.4)
    gain = test["codebooks"]["dese"]["paired"]["flat_minus_none"]["ndcg@10"]["delta"] * 100
    figure.text(0.551, 0.736, f"全程融合较目录约束 T5 净增 {signed(gain)} 个百分点",
                fontsize=11, color=MUTED, va="center")

    figure.add_artist(Line2D((0.060, 0.963), (0.136, 0.136), transform=figure.transFigure, color=GRID, linewidth=0.9))
    figure.text(0.060, 0.102, "右图按目标与最近 20 件历史商品的最短训练距离分组，距离为训练序列中双向直接转移的步数。",
                fontsize=10.5, color=MUTED, va="center")
    figure.text(0.060, 0.068, "无直接转移表示训练中未出现 16 步内的转移。分组使用真实目标，用于事后分析。",
                fontsize=10.5, color=MUTED, va="center")
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "outputs" / "comparison.json")
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "comparison.png")
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="beauty-study-fonts-") as directory:
        families = chinese_fonts(Path(directory))
        with plt.rc_context({"font.family": families, "font.size": 11, "text.color": INK}):
            draw(report["splits"]["test"], args.output)


if __name__ == "__main__":
    main()
