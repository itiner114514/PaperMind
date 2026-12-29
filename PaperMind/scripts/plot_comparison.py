"""Generate compact plots from the saved numerical results, with no inference."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

from scripts.math_split import ROOT, RUN, read


def render():
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    family = (
        FontProperties(fname=font).get_name() if font.exists() else "Noto Sans CJK SC"
    )
    plt.rcParams.update(
        {
            "font.family": [family, "DejaVu Sans"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#334155",
            "text.color": "#122139",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    navy, teal = "#445b78", "#007b71"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    data = [read(RUN / b / "test.json") for b in ("cold", "full")]
    fig.subplots_adjust(left=0.055, right=0.99, top=0.75, bottom=0.18, wspace=0.28)
    fig.text(0.035, 0.905, "120 页锁定测试集上的四组对照", fontsize=17, weight="bold")
    for index, (ax, title, get) in enumerate(
        zip(
            axes,
            ["区域 mAP@0.5", "行归属 F1 · 弱标签", "纯文本整区命中率"],
            [
                lambda d: d["mAP50"],
                lambda d: d["attach"]["f1"],
                lambda d: d["plainRecall"],
            ],
            strict=True,
        )
    ):
        for i, key in enumerate(["V1", "C"]):
            heights = np.array([get(r[key]) for r in data]) * 100
            x = np.arange(2) + (i - 0.5) * 0.34
            bars = ax.bar(
                x,
                heights,
                width=0.31,
                color=[navy, teal][i],
                label=["原方法", "方案 C"][i],
            )
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=11)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20), [f"{p}%" for p in range(0, 101, 20)])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5ebf1")
        ax.set_xticks([0, 1], ["冷启动 30 页", "全量 336 页"])
        ax.set_title(title, pad=12, fontsize=13)
    axes[2].legend(ncol=2, frameon=False, bbox_to_anchor=(1, 1.35), loc="upper right")
    fig.text(
        0.035,
        0.04,
        "每个数据规模内使用同一套检测和识别权重。整区命中要求同类区域匹配成功，且规范化后全文一致。",
        fontsize=10,
        color="#536278",
    )
    fig.savefig(ROOT / "reports/comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, budget, title in zip(
        axes,
        ["layout", "comparison/layout"],
        ["冷启动检测器 · 原 8 页验证", "全量检测器 · 80 页验证"],
        strict=True,
    ):
        with (ROOT / f"artifacts/{budget}/results.csv").open() as f:
            rows = list(csv.DictReader(f))
        for key, label, color in [
            ("metrics/mAP50(B)", "mAP@0.5", teal),
            ("metrics/mAP50-95(B)", "mAP@0.5:0.95", navy),
        ]:
            x = [int(r["epoch"]) for r in rows]
            y = [float(r[key]) * 100 for r in rows]
            ax.plot(x, y, label=label, color=color, linewidth=2)
            ax.scatter(x[np.argmax(y)], max(y), color=color, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("训练轮次")
        ax.set_ylim(0, 80)
        ax.set_yticks(range(0, 81, 20), [f"{p}%" for p in range(0, 81, 20)])
        ax.grid(axis="y", color="#e5ebf1")
        ax.legend(loc="lower right", frameon=False)
    fig.savefig(ROOT / "reports/training.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    render()
