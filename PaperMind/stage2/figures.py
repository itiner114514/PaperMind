"""Plot the sealed metrics. Requires no model or page reads."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

root = Path(__file__).resolve().parents[1]
work = root / "artifacts/stage2"
out = root / "reports"
font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
family = FontProperties(fname=font).get_name() if font.exists() else "Noto Sans CJK SC"
plt.rcParams.update(
    {
        "font.family": [family, "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.grid.axis": "y",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e5eaf0",
        "text.color": "#182f46",
        "xtick.color": "#40566b",
        "ytick.color": "#60768a",
    }
)
navy = "#48627d"
green = "#008578"
gold = "#bf6b26"


def data(path):
    return json.loads(path.read_text())


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    fig.subplots_adjust(top=0.72, left=0.075, bottom=0.17, wspace=0.24, right=0.975)
    fig.text(0.04, 0.896, "两阶段检测训练记录", fontsize=18, weight="bold")
    for folder, name, color in [
        ("comparison/layout", "沿用冷启动权重", navy),
        ("stage2/official", "官方权重初始化", green),
    ]:
        with (root / "artifacts" / folder / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        y = [float(row["metrics/mAP50(B)"]) * 100 for row in rows]
        axes[0].plot(np.arange(1, len(y) + 1), y, "o-", ms=3, label=name, color=color)
    for group, name, color in [
        ("mixed", "混合候选", green),
        ("holdout", "306 页未见候选", navy),
        ("in_sample", "336 页已见候选", gold),
        ("geometry", "混合候选去掉 OCR", "#946aab"),
    ]:
        rows = data(work / group / "net42.json")
        axes[1].plot(
            [r["epoch"] for r in rows],
            [100 * r["mAP50"] for r in rows],
            "o-",
            ms=3,
            color=color,
            label=name,
        )
    for ax, title in zip(
        axes,
        ["YOLO11s  ·  训练器验证 mAP50", "第二阶段  ·  检测验证 mAP50 · 种子 42"],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12, pad=14)
        ax.set_xlabel("训练轮次")
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.set_xticks(np.arange(2, 17 if ax is axes[0] else 19, 2))
        ax.legend(
            loc="lower right",
            fontsize=9,
            frameon=True,
            framealpha=0.92,
            edgecolor="none",
            ncol=2 if ax is axes[1] else 1,
        )
    axes[1].set_ylim(62, 73)
    fig.savefig(out / "stage2-training.png", dpi=160)
    plt.close(fig)


def results():
    a, b, c = (data(work / f"{s}.json") for s in ("full", "val", "test"))
    labels = {
        "control": "全量 C",
        "official": "官方初始化 + C",
        "single": "单尺度新模型",
        "matched": "同视图对照",
        "primary": "新主模型",
    }
    with (work / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "method",
                "train_mAP50",
                "val_mAP50",
                "test_mAP50",
                "gap",
                "test_question",
                "test_instruction",
                "test_slot",
                "test_layoutF1",
                "test_attachF1",
                "test_plainRecall",
                "exact",
                "plain",
            ]
        )
        for name in labels:
            t = c[name]
            writer.writerow(
                [
                    name,
                    a[name]["mAP50"],
                    b[name]["mAP50"],
                    t["mAP50"],
                    a[name]["mAP50"] - t["mAP50"],
                    *t["AP50"].values(),
                    t["layout"]["f1"],
                    t["attach"]["f1"],
                    t["plainRecall"],
                    t["counts"]["exact"],
                    t["counts"]["plain"],
                ]
            )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    fig.subplots_adjust(left=0.061, right=0.987, top=0.72, bottom=0.13, wspace=0.18)
    fig.text(
        0.035, 0.898, "试卷检测与解析  /  全量模型对照", fontsize=18, weight="bold"
    )
    for i, (key, color) in enumerate(
        [("control", navy), ("single", gold), ("primary", green)]
    ):
        values = [
            [r[key]["mAP50"] for r in (a, b, c)],
            [c[key]["layout"]["f1"], c[key]["attach"]["f1"], c[key]["plainRecall"]],
        ]
        for ax, group in zip(axes, values, strict=True):
            bars = ax.bar(
                np.arange(3) + 0.27 * (i - 1),
                np.array(group) * 100,
                0.25,
                label=labels[key],
                color=color,
            )
            ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
    for ax, title, x in zip(
        axes,
        ["检测 mAP50", "120 页测试集的实际输出"],
        [
            ["训练 336 页", "验证 80 页", "测试 120 页"],
            ["区域 F1", "文字行归属 F1", "整区文字命中率"],
        ],
        strict=True,
    ):
        ax.set_xticks(np.arange(3), x)
        ax.set_title(title, loc="left", fontsize=13, pad=12)
        ax.set_ylim(0, 103)
        ax.yaxis.set_major_formatter("{x:.0f}%")
    axes[1].legend(
        frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1.02, 1.40)
    )
    fig.savefig(out / "stage2-results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    curves()
    results()
