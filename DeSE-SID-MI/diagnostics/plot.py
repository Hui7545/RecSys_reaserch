"""Plot the observed codebook training trajectories for the Beauty diagnosis."""

import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from fontTools.ttLib import TTFont


RESULTS = Path(__file__).resolve().parent / "results"
VARIANTS = {
    "base": ("基线", "#4A5260", "o", "-"),
    "mi": ("改进三", "#087A73", "s", "-"),
    "shuffled": ("置乱对照", "#A15C29", "^", "--"),
}
PANELS = (
    ("real_mi", "软前缀互信息", True),
    ("hard_mi", "硬前缀互信息", True),
    ("assignment_entropy", "商品分配熵", False),
)


def chinese_fonts(directory):
    installed = set(font_manager.get_font_names())
    for family in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "PingFang SC"):
        if family in installed:
            return [family, "DejaVu Sans"]

    # Matplotlib normally registers only the first face in a font collection.
    # Ask Fontconfig for the simplified Chinese face and select it explicitly.
    if fc_match := shutil.which("fc-match"):
        for style in ("Regular", "Bold"):
            file, index, family = subprocess.check_output(
                [fc_match, "-f", "%{file}\n%{index}\n%{family}", f"Noto Sans CJK SC:style={style}"],
                text=True,
            ).splitlines()
            if "Noto Sans CJK SC" not in family.split(","):
                break
            with TTFont(file, fontNumber=int(index)) as font:
                local_font = directory / f"chinese-{style}.otf"
                font.save(local_font)
            font_manager.fontManager.addfont(local_font)
        else:
            return ["Noto Sans CJK SC", "DejaVu Sans"]

    for family in ("Noto Sans CJK JP", "Droid Sans Fallback"):
        if family in installed:
            return [family, "DejaVu Sans"]
    raise RuntimeError("Install a CJK font to render the Chinese labels.")


def read_trajectories():
    trajectories = {}
    for variant in VARIANTS:
        records = json.loads((RESULTS / f"trajectory-{variant}.json").read_text(encoding="utf-8"))
        trajectories[variant] = {
            row["step"]: {key: math.fsum(row[key]) for key, _, _ in PANELS}
            for row in records if isinstance(row["step"], int)
        }
    epochs = sorted(trajectories["base"])
    if any(sorted(records) != epochs for records in trajectories.values()):
        raise ValueError("The three trajectories must have the same observed epochs.")
    return epochs, trajectories


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def draw(epochs, trajectories):
    color = "#202832"
    muted = "#59636F"
    figure, axes = plt.subplots(ncols=3, figsize=(13.2, 5.3))
    figure.subplots_adjust(left=0.079, right=0.975, bottom=0.285, top=0.705, wspace=0.42)
    figure.text(0.079, 0.946, "前缀互信息与分配熵的训练轨迹", fontsize=21,
                fontweight="bold", color=color, va="center")
    figure.text(0.079, 0.862, "Beauty · 种子 42 · 互信息统一按真实训练转移统计",
                fontsize=12, color=muted, va="center")

    for axis, (metric, title, relative) in zip(axes, PANELS):
        axis.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=12)
        axis.set_ylabel("四级合计相对基线的差值（bit）" if relative else "四级合计（bit）", labelpad=8)
        axis.set_xlim(-13, max(epochs) + 16)
        axis.set_xticks([1, 100, 200, 400, 600])
        axis.set_xlabel("训练轮次", color=muted, labelpad=6)
        axis.grid(axis="y", color="#E1E5E8", linewidth=0.8)
        axis.axvline(100, color="#A6AFB7", linewidth=0.9, linestyle=":", zorder=1)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#A9B2BA")
        axis.tick_params(length=3, color="#A9B2BA", labelcolor=color)
        axis.set_axisbelow(True)
        values = {}
        for variant, (name, ink, marker, style) in VARIANTS.items():
            values[variant] = {
                epoch: trajectories[variant][epoch][metric]
                - (trajectories["base"][epoch][metric] if relative else 0)
                for epoch in epochs
            }
            mark = None if relative and variant == "base" else marker
            axis.plot(epochs, list(values[variant].values()), color=ink, label=name,
                      linewidth=1.8, linestyle=style, marker=mark, markersize=4)
            if mark is not None:
                axis.scatter(100, values[variant][100], color=ink, marker=mark,
                             s=36, edgecolor="white", linewidth=0.6, zorder=4)
        if not relative:
            axis.set_ylim(bottom=-0.06)

        for epoch, position in ((100, -0.36), (600, -0.49)):
            base, mi, shuffled = (values[key][epoch] for key in VARIANTS)
            summary = (f"改进三 {signed(mi)}   置乱 {signed(shuffled)}" if relative else
                       f"基线 {base:.3f}   改进三 {mi:.3f}   置乱 {shuffled:.3f}")
            axis.text(0, position, f"第 {epoch} 轮", transform=axis.transAxes,
                      fontsize=10.5, color=muted, va="center")
            axis.text(0.25, position, summary, transform=axis.transAxes,
                      fontsize=10.5, color=color, va="center")

    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=3, loc="center right", bbox_to_anchor=(0.976, 0.862),
                  frameon=False, fontsize=11, borderaxespad=0)
    figure.text(0.079, 0.035, "实点为记录的训练轮次。商品分配熵按目标商品的训练出现频次加权。",
                fontsize=9.5, color=muted)
    figure.savefig(RESULTS / "trajectory.png", dpi=210, facecolor="white")
    plt.close(figure)


def main():
    with TemporaryDirectory(prefix="trajectory-font-") as font_directory:
        fonts = chinese_fonts(Path(font_directory))
        with plt.rc_context({"font.family": fonts, "font.size": 11, "text.color": "#202832"}):
            draw(*read_trajectories())


if __name__ == "__main__":
    main()
