"""Fixed-scale results plotted separately for the two different annotation contracts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "artifacts/unify"


def load(name):
    return json.loads((BASE / f"{name}.json").read_text())


NAVY = "#142f49"
TEAL = "#007b78"
SAFFRON = "#b54918"
GRAY = "#587087"
font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
plt.rcParams.update(
    {
        "font.family": [
            FontProperties(fname=font).get_name()
            if font.exists()
            else "Noto Sans CJK SC",
            "DejaVu Sans",
        ],
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": GRAY,
        "ytick.color": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.unicode_minus": False,
    }
)


def panel(ax, names, labels, a, b, heading, legend):
    x = np.arange(len(names)) * 1.15
    for j, (d, color) in enumerate([(a, "#9fb4c4"), (b, TEAL)]):
        bars = ax.barh(
            x + (j - 0.5) * 0.35,
            [d[k] * 100 for k in names],
            height=0.305,
            color=color,
            label=legend[j],
        )
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=10, color=NAVY)
    ax.set_xlim(0, 106)
    ax.set_yticks(x, labels)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.16)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8)
    ax.set_title(heading, loc="left", fontsize=14, pad=18, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.44, -0.08), frameon=False, ncol=2)


def results():
    test = load("test-metrics")
    dev = load("val-metrics")
    other = load("test-print")
    old = load("validation")["print"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.subplots_adjust(top=0.78, bottom=0.19, left=0.116, right=0.98, wspace=0.39)
    fig.text(
        0.035, 0.933, "相同输入尺度下，两套试卷分别计分", fontsize=19, fontweight="bold"
    )
    panel(
        axes[0],
        ["assisted", "primary", "independent", "free"],
        ["上轮含 YOLO", "本轮含 YOLO", "上轮独立", "本轮独立"],
        {k: v["mAP50"] for k, v in dev.items()},
        {k: v["mAP50"] for k, v in test.items()},
        "原试卷   /   三类 mAP50 (%)",
        ["验证 80 页", "测试 120 页"],
    )
    panel(
        axes[1],
        ["repeat", "mix", "unified", "hierarchy"],
        ["重复旧卷", "直接混训", "统一标注", "分层监督"],
        {k: v["question"] for k, v in old.items()},
        {k: v["question"] for k, v in other.items()},
        "新来源   /   整题 AP50 (%)",
        ["验证 15 页", "测试 14 页"],
    )
    fig.savefig(HERE / "unify-results.png", dpi=172)
    plt.close(fig)


def curves():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.7))
    fig.subplots_adjust(top=0.755, bottom=0.19, left=0.07, right=0.98, wspace=0.17)
    fig.text(
        0.035, 0.916, "统一标注与等步数对照的验证曲线", fontsize=18, fontweight="bold"
    )
    for i, (prefix, n, heading) in enumerate(
        [
            ("", 18, "第一阶段   /   视觉检测"),
            ("tuned-", 24, "第二阶段   /   加入 OCR 后微调"),
        ]
    ):
        for tag, c, name in [
            ("repeat", GRAY, "旧卷重复"),
            ("unified", TEAL, "新增数学卷并统一标注"),
        ]:
            vals = np.array([v["mAP50"] * 100 for v in load(prefix + tag + "/history")])
            ax[i].plot(np.arange(1, n + 1), vals, lw=2, color=c, label=name)
            ix = np.argmax(vals)
            ax[i].scatter(ix + 1, vals[ix], color=c, s=35)
        ax[i].set_title(heading, loc="left", fontsize=14, fontweight="bold", pad=13)
        ax[i].set_ylim(0 if i == 0 else 28, 52 if i else 42)
        ax[i].set_xlim(0.5, n + 0.5)
        ax[i].grid(alpha=0.18)
        ax[i].set_xticks([1, *range(4, n, 4), n])
        ax[i].tick_params(length=0)
        ax[i].set_xlabel("训练轮次")
        ax[i].set_ylabel("三类 mAP50 (%)")
        ax[i].legend(frameon=False, loc="lower right")
    fig.savefig(HERE / "unify-curves.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    curves()
    results()
