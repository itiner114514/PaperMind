"""Recreate plots from aggregate metrics. Does not use exam content."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "artifacts/crossfit"
font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
family = FontProperties(fname=font).get_name() if font.exists() else "Noto Sans CJK SC"
navy = "#29465c"
teal = "#007d70"
grey = "#6a8397"
gold = "#bb5919"
plt.rcParams.update(
    {
        "font.family": [family, "DejaVu Sans"],
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titlesize": 12,
        "xtick.color": grey,
        "ytick.color": navy,
        "grid.color": "#e2e9ef",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def read(name):
    return json.loads((DATA / name).read_text())


def base(title, caption):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.7, 5.1))
    fig.subplots_adjust(left=0.133, right=0.973, top=0.673, bottom=0.137, wspace=0.46)
    fig.text(0.04, 0.898, title, weight="bold", fontsize=18)
    fig.text(0.04, 0.811, caption, color=grey)
    return fig, a, b


def pairs(ax, labels, a, b, s1, s2, limit):
    y = np.arange(len(labels))[::-1]
    for values, offset, c, label in [(a, 0.16, grey, s1), (b, -0.16, teal, s2)]:
        bars = ax.barh(
            y + offset, np.array(values) * 100, height=0.275, color=c, label=label
        )
        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            color=c,
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
        )
    ax.set_yticks(y, labels)
    ax.set_xlim(0, limit)
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.091), ncol=2, frameon=False)


def figures():
    with (DATA / "metrics.csv").open() as handle:
        scores = {r["method"]: r for r in csv.DictReader(handle)}
    fold = read("fold-quality.json")
    intervals = read("intervals.json")
    fig, a, b = base(
        "同一批页面上的三折对照",
        "左图检查候选质量。右图只改变第二阶段训练时用的候选，点为测试差值，横线为按页配对的 95% 区间。",
    )
    a.set_title("第一阶段在 336 页上的 mAP50 (%)", loc="left", pad=13)
    pairs(
        a,
        ["文字行", "图像网格", "YOLO"],
        *[
            [fold[m][n]["mAP50"] for n in ("pointer", "grid", "yolo")]
            for m in ["seen", "held"]
        ],
        "已见页预测",
        "折外预测",
        105,
    )
    b.set_title("折外训练减已见页训练，百分点", loc="left", pad=13)
    names = ["independent", "ink", "detector", "single", "edges", "hybrid"]
    y = np.arange(len(names))[::-1]
    for i, n in zip(y, names, strict=True):
        delta = 100 * (
            float(scores[n + "-held"]["test"]) - float(scores[n + "-seen"]["test"])
        )
        lo, hi = np.array(intervals[n + "-held vs " + n + "-seen"]["mAP50"]) * 100
        color = teal if lo > 0 else (gold if hi < 0 else grey)
        b.hlines(i, lo, hi, lw=3, color=color)
        b.scatter(delta, i, color=color, s=51, zorder=4)
        b.text(hi + 0.15, i, f"{delta:+.2f}", va="center", fontsize=9, color=color)
    b.axvline(0, color=navy, lw=1, ls="--")
    b.set_yticks(
        y,
        [
            "文字行 + 网格",
            "再加笔画特征",
            "仅 YOLO 候选",
            "YOLO + 文字行",
            "再加笔画特征",
            "三路候选",
        ],
    )
    b.set_ylim(-0.6, 5.6)
    b.set_xlim(b.get_xlim()[0] - 0.2, b.get_xlim()[1] + 1.2)
    b.grid(axis="x")
    fig.savefig(OUT / "crossfit-folds.png", dpi=155)
    plt.close(fig)
    fig, a, b = base(
        "独立生成与辅助检测",
        "所有版面检测器均使用 1280 输入。双骨干方案每页执行两个视觉网络。题目框来源按修正前的候选归类。",
    )
    ns = ["previous", "free", "free_plus", "slot_only", "one", "edges-held"]
    labels = [
        "上一版单尺度",
        "无 YOLO 单骨干",
        "无 YOLO 双骨干",
        "YOLO 仅答题区",
        "单检测器预选",
        "笔画特征对照",
    ]
    a.set_title("训练与测试 mAP50 (%)", loc="left", pad=14)
    pairs(
        a,
        labels,
        *[[float(scores[n][m]) for n in ns] for m in ["train", "test"]],
        "训练",
        "测试",
        110,
    )
    a.axvline(80, ls="--", color=gold, lw=1, zorder=0)
    b.set_title("测试集 964 道题的命中来源", loc="left", pad=14)
    y = np.arange(len(ns) - 1)[::-1]
    start = np.zeros(len(y))
    for k, c, text in [
        ("pointer", teal, "文字行"),
        ("grid", "#67baab", "网格"),
        ("detail", "#d7ad64", "细粒度"),
        ("yolo", navy, "YOLO"),
    ]:
        x = np.array([int(scores[n][k]) for n in ns[1:]])
        b.barh(y, x, left=start, color=c, height=0.49, label=text)
        start += x
    for v, i in zip(start, y, strict=True):
        b.text(v + 11, i, str(int(v)), va="center", color=navy)
    b.set_yticks(y, labels[1:])
    b.set_xlim(0, 1000)
    b.grid(axis="x")
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.091),
        ncol=4,
        fontsize=9,
        frameon=False,
        handlelength=1.4,
    )
    fig.savefig(OUT / "crossfit-results.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    figures()
