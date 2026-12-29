"""Regenerate the single-pass comparison from the stored metrics and training logs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

out = Path(__file__).resolve().parent
root = out.parent / "artifacts/generalize"
font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
family = FontProperties(fname=font).get_name() if font.exists() else "Noto Sans CJK SC"
navy, teal, amber = "#425d78", "#007d71", "#c76b25"
plt.rcParams.update(
    {
        "font.family": [family, "DejaVu Sans"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": "#17344a",
        "xtick.color": navy,
        "ytick.color": navy,
        "grid.color": "#e1e9ee",
        "axes.labelcolor": navy,
    }
)


def csv_rows(path):
    with (root / path).open() as handle:
        return list(csv.DictReader(handle))


def curves():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.065, right=0.979, top=0.715, bottom=0.15, wspace=0.19)
    fig.text(0.035, 0.89, "三组检测器的续训曲线", fontsize=18, weight="bold")
    fig.text(
        0.035,
        0.807,
        "共同起点为 896 尺寸训练 16 轮的权重。空心圆标出各组验证集三类均值最高的轮次。",
        color=navy,
    )
    for name, label, color in [
        ("standard", "896 基础", navy),
        ("high", "1280 基础", teal),
        ("aug", "1280 增强", amber),
    ]:
        rows = csv_rows(name + "/results.csv")
        v = np.array([100 * float(r["ap50/primary"]) for r in rows])
        x = np.arange(1, len(v) + 1)
        best = v.argmax()
        ax.plot(x, v, linewidth=1.8, color=color, label=label)
        ax.scatter(
            x[best], v[best], facecolor="white", edgecolor=color, lw=2, s=44, zorder=5
        )
        bx.plot(
            x,
            [float(r["train/box_loss"]) for r in rows],
            lw=1.8,
            color=color,
            label=label,
        )
    for panel, title in [(ax, "训练器验证 mAP50 (%)"), (bx, "训练框回归损失")]:
        panel.grid(axis="y")
        panel.set_title(title, loc="left", fontsize=12, pad=9)
        panel.set_xticks([1, 4, 8, 12, 16, 20, 24])
        panel.set_xlabel("续训轮次")
    bx.legend(frameon=False, loc="upper right")
    fig.savefig(out / "generalize-training.png", dpi=155)
    plt.close(fig)


def scores():
    scores = {r["method"]: r for r in csv_rows("metrics.csv")}
    labels = [
        "上一版单尺度",
        "896 基础",
        "1280 基础",
        "1280 增强",
        "1280 权重平均",
        "本轮主模型",
    ]
    names = [
        "prior-single",
        "standard-fixed_graph",
        "high-fixed_graph",
        "aug-fixed_graph",
        "average-fixed_graph",
        "primary",
    ]
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [1.22, 1]}
    )
    fig.subplots_adjust(left=0.145, right=0.975, top=0.69, bottom=0.13, wspace=0.39)
    fig.text(0.033, 0.89, "单次版面检测的泛化表现", fontsize=18, weight="bold")
    fig.text(
        0.033,
        0.81,
        "中间四组使用相同的关系网络方案及输出阈值。主模型根据验证集选出。",
        color=navy,
    )
    x = np.arange(len(names))[::-1]
    test = np.array([100 * float(scores[n]["test_mAP50"]) for n in names])
    train = np.array([100 * float(scores[n]["train_mAP50"]) for n in names])
    ax.hlines(x, test, train, color="#ccdae3", lw=3)
    ax.scatter(train, x, s=55, color=navy, label="训练")
    ax.scatter(test, x, s=55, color=teal, label="测试")
    for i, t, r in zip(x, test, train, strict=True):
        ax.text(t - 0.7, i, f"{t:.2f}", va="center", ha="right", color=teal)
        ax.text(r + 0.7, i, f"{r:.2f}", va="center", color=navy)
    ax.axvline(80, color=amber, ls="--", lw=1.4)
    ax.text(80, 5.62, "80% 目标", color=amber, ha="center", fontsize=9)
    ax.set_yticks(x, labels)
    ax.set_xticks([65, 70, 75, 80, 85, 90, 95, 100])
    ax.set(xlim=(64, 100), ylim=(-0.65, 6.1))
    ax.grid(axis="x")
    ax.set_title("三类 mAP50 (%)", loc="left", fontsize=12)
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.04, 1.14))
    details = json.loads((root / "diagnostics.json").read_text())["test"]["primary"][
        "groups"
    ]
    for delta, k, c, label in [
        (0.17, "previous", navy, "上一版单尺度"),
        (-0.17, "shown", teal, "本轮主模型"),
    ]:
        rate = [
            100 * details[n][k] / details[n]["total"]
            for n in ["withFigure", "withoutFigure", "short", "tall"]
        ]
        b = bx.barh(np.arange(4)[::-1] + delta, rate, height=0.29, color=c, label=label)
        bx.bar_label(b, fmt="%.1f", padding=3, color=c, fontsize=9)
    bx.set_yticks(np.arange(4)[::-1], ["有配图", "无配图", "框高 ≤ 5%", "框高 > 5%"])
    bx.set(xlim=(0, 100), ylim=(-0.6, 3.7))
    bx.grid(axis="x")
    bx.legend(
        frameon=False,
        loc="lower right",
        ncol=2,
        bbox_to_anchor=(1.04, -0.24),
        fontsize=9,
    )
    bx.set_title("测试集题目召回率 (%)", loc="left", fontsize=12)
    fig.savefig(out / "generalize-scores.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    curves()
    scores()
