"""Regenerate the numeric tables and diagnostic chart from frozen runs."""

import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "artifacts/advance"
R = ROOT / "reports"


def load(f):
    return json.loads((D / f).read_text())


def fmt(x):
    return f"{x * 100:.2f}%"


def vector(r):
    return [r["mAP50"], *r["AP50"].values()]


def graph(results):
    colors = ["#245582", "#bf5718", "#007e73"]
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    plt.rcParams.update(
        {
            "font.family": [
                FontProperties(fname=font).get_name()
                if font.exists()
                else "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "text.color": "#193247",
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    fig, ax = plt.subplots(
        1, 2, figsize=(12.4, 5.1), gridspec_kw=dict(width_ratios=[1.05, 1])
    )
    fig.subplots_adjust(wspace=0.34, bottom=0.22, top=0.72, left=0.07, right=0.97)
    fig.text(0.04, 0.91, "新增试卷能否改善原任务？", fontsize=19, weight="bold")
    fig.text(
        0.04,
        0.84,
        "同一批 80 页验证卷选型  /  同一批 120 页原测试卷复核  /  检测长边 1280",
        fontsize=11,
        color="#516777",
    )
    names = ["重复旧卷", "新卷迁移", "新卷加伪标签"]
    for tag, c, name in zip(["repeat", "transfer", "pseudo"], colors, names):
        track = load(tag + "/history.json")
        ys = [t["dev"][0] * 100 for t in track]
        ax[0].plot(np.arange(len(ys)), ys, color=c, label=name, lw=2, marker="o", ms=5)
    ax[0].set_xticks(range(5), ["预适配", "微调 1", "微调 2", "微调 3", "微调 4"])
    ax[0].set_title("裸检测器的验证 mAP50（%）", loc="left", fontsize=12, pad=12)
    ax[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.33),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    tags = ["original", "repeat", "transfer", "pseudo", "primary"]
    for i, t in enumerate(tags):
        y = results["test"][t]["mAP50"] * 100
        c = "#007e73" if i == 4 else "#245582" if i == 0 else "#8099ac"
        ax[1].barh(4 - i, y - 60, height=0.56, left=60, color=c)
        ax[1].text(y + 0.23, 4 - i, f"{y:.2f}", va="center", fontsize=10)
    ax[1].set_yticks(range(4, -1, -1), ["原 V7", *names, "验证预选"])
    ax[1].set_xlim(60, 83)
    ax[1].set_xticks([60, 65, 70, 75, 80])
    ax[1].axvline(80, color="#bf5718", linestyle="--", lw=1.5)
    ax[1].set_title("完整流程的测试 mAP50（%）", loc="left", fontsize=12, pad=12)
    ax[1].text(
        80,
        1.035,
        "目标 80",
        ha="center",
        transform=ax[1].get_xaxis_transform(),
        color="#bf5718",
        fontsize=9,
    )
    for i, a in enumerate(ax):
        a.spines[:].set_visible(False)
        a.grid(axis="x" if i else "y", color="#e1e8ec")
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
    fig.savefig(R / "advance-results.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    pin = load("sealed.json")
    spec = pin["spec"]
    results = {s: load(s + "-metrics.json") for s in ["full", "val", "test"]}
    for tag in ["transfer", "repeat", "pseudo", "half", "average"]:
        obj = load(tag + "/dev.json")
        results["val"][tag] = obj["cascade"]
        results["val"]["raw-" + tag] = obj["raw"]
    with (D / "metrics.csv").open("w", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["split", "branch", "mAP50", "question", "instruction", "response_slot"]
        )
        for split, tab in results.items():
            for tag, row in tab.items():
                writer.writerow([split, tag, *vector(row)])
    graph(results)
    names = {
        "original": "V7 原模型",
        "repeat": "重复旧卷",
        "transfer": "882 页迁移",
        "pseudo": "迁移加伪标签",
        "half": "原权重与迁移平均",
        "average": "三组权重平均",
        "primary": "验证预选",
    }
    readers = {
        "layout": "版式和行上下文",
        "pair": "完整性训练",
        "zh": "中文语义",
        "both": "完整性加语义",
        "mix": "训练拼版",
        "tiny": "拼版加短题加权",
    }
    doc = [
        "# 单尺度迁移实验数据表",
        "",
        "[实验设计与复现](迁移与半监督实验协议.md) · [逐项 CSV](../artifacts/advance/metrics.csv) · [冻结配置](../artifacts/advance/sealed.json) · [区间](../artifacts/advance/intervals.json)",
        "",
        "![迁移和伪标签的贡献](advance-results.png)",
        "",
        "## 预选结果",
        "",
        "检测器为 `"
        + spec["detector"]
        + "`。题目、说明和答题区依次使用 "
        + "、".join("`" + v + "`" for v in spec["plan"])
        + "。v7 表示继续使用原融合头。显示阈值依次为 "
        + "、".join(f"{v:.3f}" for v in spec["cut"])
        + "。",
        "",
        "| 方案 | 训练均值 | 验证均值 | 测试均值 | 题目 | 说明 | 答题区 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in names:
        row = [names[tag]]
        for s in ("full", "val", "test"):
            r = results[s].get(tag)
            row.extend(
                map(fmt, vector(r) if s == "test" else vector(r)[:1])
            ) if r else row.extend(["—"] * (4 if s == "test" else 1))
        doc.append("| " + " | ".join(row) + " |")
    doc += [
        "",
        "最后三列均为测试集 AP50。横线表示本项未单独评测。训练集成绩只对原模型和最终预选模型计算。",
        "",
        "## 裸检测器与固定融合流程",
        "",
        "| 检测器 | 验证裸模型 | 验证完整流程 | 测试裸模型 | 测试完整流程 |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag, name in list(names.items())[:-1]:
        v = [name]
        for split in ("val", "test"):
            for p in ("raw-", ""):
                r = results[split].get(p + tag)
                v.append(fmt(r["mAP50"]) if r else "—")
        doc.append("| " + " | ".join(v) + " |")
    doc += [
        "",
        "## 同框重排对照",
        "",
        "各行使用验证选出的同一检测器。前三个数据列是各随机种子在验证集上的结果。三种子列对候选评分和回归量取均值后重新推理。测试集使用同样的三种子平均。",
        "",
        "| 重排 | 42 | 73 | 137 | 三种子验证 | 测试 | 测试题目 | 测试说明 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, name in readers.items():
        score = [
            load(spec["detector"] + f"/dev-matched-{s}.json")[a]["mAP50"]
            for s in [42, 73, 137, "mean"]
        ]
        v = [name, *map(fmt, score + vector(results["test"]["matched-" + a])[:3])]
        doc.append("| " + " | ".join(v) + " |")
    doc += [
        "",
        "## 原测试集上的配对差值",
        "",
        "正数表示前者较高。区间由整页配对抽样得到，单位为百分点。",
        "",
        "| 前者减后者 | 三类均值差 | 95% 区间 |",
        "|---|---:|---:|",
    ]
    for key, r in load("intervals.json").items():
        a, b = key.split(" vs ")
        delta = results["test"][a]["mAP50"] - results["test"][b]["mAP50"]
        low, high = r["mAP50"]
        label = lambda x: (
            "裸模型 " + names[x[4:]]
            if x.startswith("raw-")
            else readers[x[8:]]
            if x.startswith("matched-")
            else names[x]
        )
        doc.append(
            f"| {label(a)} − {label(b)} | {delta * 100:+.2f} | {low * 100:+.2f} 至 {high * 100:+.2f} |"
        )
    doc += [
        "",
        "## 候选覆盖筛查",
        "",
        "固定各自权重，统计验证集中至少有一个候选框满足 IoU ≥ 0.50 的标注占比。忽略类别和一对一约束。Faster R-CNN 取前 300 个 RPN 框，RT-DETR 取 300 个解码查询框。两者使用通用目标预训练参数。YOLO 已在试卷上训练。该筛查只衡量直接复用候选的可行性，无法评价另两个架构充分微调后的上限。",
        "",
        "| 候选来源 | 题目 | 说明 | 答题区 |",
        "|---|---:|---:|---:|",
    ]
    for t, name in [
        ("yolo", "原 YOLO"),
        ("faster", "Faster R-CNN"),
        ("rt", "RT-DETR-L"),
    ]:
        counts = np.array(load("probe/" + t + ".json")["counts"])
        doc.append("| " + " | ".join([name, *map(fmt, counts[2] / counts[0])]) + " |")
    (R / "单尺度迁移实验数据表.md").write_text("\n".join(doc) + "\n")


if __name__ == "__main__":
    main()
