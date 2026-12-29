"""Plot aggregate scores only. All question references and page content stay local."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "artifacts/hardmine"
NAVY = "#153752"
TEAL = "#007769"
ORANGE = "#b74c25"
GRAY = "#708699"
font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
plt.rcParams.update(
    {
        "font.family": [
            FontProperties(fname=font).get_name()
            if font.exists()
            else "Noto Sans CJK SC",
            "DejaVu Sans",
        ],
        "font.size": 10,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": GRAY,
        "ytick.color": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "grid.color": "#dae3ea",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def read(name):
    return json.loads((BASE / name).read_text())


def curve(name):
    pairs = np.array(
        [item for row in read("test-" + name + "-rows.json") for item in row["ap"][0]]
    )
    tp = pairs[np.argsort(-pairs[:, 0], kind="stable"), 1].cumsum()
    return tp / 964, tp / np.arange(1, len(tp) + 1)


def pr():
    te = read("test.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.55))
    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.19, top=0.78, wspace=0.18)
    fig.text(
        0.06,
        0.905,
        "相同召回率下，两条路线的题目精确率均提高",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.835,
        "120 页数学卷   /   964 道题   /   原始全局排序   /   虚线处取首次达到 65% 召回率的点",
        color=GRAY,
    )
    for ax, old, new, title in zip(
        axes,
        ["free", "one"],
        ["independent", "assisted"],
        ["无 YOLO", "含 YOLO"],
        strict=True,
    ):
        ax.grid(axis="y")
        ax.set(xlim=(0.3, 0.855), ylim=(0.25, 0.96))
        ax.axvline(0.65, color="#bac7d1", ls="--", lw=1.5)
        for name, color, label in [(old, GRAY, "上一轮"), (new, TEAL, "本轮")]:
            x, y = curve(name)
            ax.plot(
                x,
                y,
                color=color,
                lw=1.6,
                label=label + "   %.2f%%" % (te[name]["precision_at_0.65"] * 100),
            )
            ax.scatter(
                [0.65],
                [te[name]["precision_at_0.65"]],
                s=33,
                edgecolors="white",
                linewidth=1,
                color=color,
                zorder=4,
            )
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("题目召回率")
        ax.set_title(title, loc="left", fontsize=12)
        ax.legend(frameon=False, loc="lower left")
    axes[0].set_ylabel("题目精确率")
    fig.savefig(HERE / "hardmine-pr.png", dpi=170)
    plt.close(fig)


def gap():
    te = read("test.json")
    val = read("val.json")
    train = read("full.json")
    names = [
        "one",
        "assisted",
        "edges-verified-hard-recover",
        "free",
        "independent",
        "two",
    ]
    labels = [
        "上一轮预选",
        "本轮预选",
        "回收数学页对照",
        "上一轮独立",
        "本轮独立",
        "独立双检测器",
    ]
    fig, ax = plt.subplots(figsize=(10.8, 4.55))
    fig.subplots_adjust(left=0.177, right=0.947, bottom=0.13, top=0.77)
    fig.text(0.048, 0.89, "训练与测试仍存在明显差距", fontsize=16, fontweight="bold")
    fig.text(
        0.048,
        0.813,
        "三类 mAP50    /    单尺度 1280    /    前三项含 YOLO，后三项独立生成",
        color=GRAY,
    )
    ax.set(xlim=(0.52, 1.01), ylim=(-0.5, 5.6))
    ax.set_yticks(range(6), labels[::-1])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x")
    ax.axvline(0.80, lw=1.25, color=ORANGE, ls="--")
    ax.text(0.80, 5.48, "80% 目标", color=ORANGE, ha="center")
    for y, n in enumerate(reversed(names)):
        a, b, c = [s[n]["mAP50"] for s in [train, val, te]]
        ax.plot([c, a], [y, y], color="#d3e0e5", lw=3)
        for k, t, m, color in [
            (a, "训练", "o", GRAY),
            (b, "验证", "|", ORANGE),
            (c, "测试", "o", TEAL),
        ]:
            ax.scatter(
                [k],
                [y],
                s=70 if m == "o" else 130,
                color=color,
                marker=m,
                zorder=4,
                label=t if y == 0 else None,
            )
        ax.text(
            c - 0.008,
            y,
            f"{c:.2%}",
            ha="right",
            va="center",
            color=TEAL,
            fontweight="bold",
        )
        ax.text(a + 0.009, y, f"{a:.2%}", ha="left", va="center", color=GRAY)
    fig.legend(loc="upper right", bbox_to_anchor=(0.95, 0.945), ncol=3, frameon=False)
    fig.savefig(HERE / "hardmine-gap.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    pr()
    if (BASE / "full.json").exists():
        gap()
