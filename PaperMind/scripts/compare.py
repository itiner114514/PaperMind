"""Reconstruct and score geometry and learned variants on identical raw outputs."""

import argparse
import json
import time

import numpy as np
import torch

from papermind.document import digest, sha
from papermind.pipeline import HEAD, LAYOUT, MODELS
from papermind.structure import load_net, reconstruct
from scripts.math_split import LOCK, ROOT, RUN, annotations, keys, read
from scripts.score_math import aggregate, page_score
from scripts.train_structure import load_page


def files(budget):
    return {
        **MODELS,
        "layout": LAYOUT if budget == "cold" else RUN / "layout/weights/best.pt",
        "recognitionHead": HEAD if budget == "cold" else RUN / "rec/best.pdparams",
        "structure": RUN / budget / "structure.pt",
    }


def freeze():
    code = {
        str(p.relative_to(ROOT)): sha(p)
        for d in ["scripts", "papermind"]
        for p in (ROOT / d).glob("*.py")
    }
    cfg = {
        "code": code,
        "manifest": sha(LOCK),
        "policy": read(ROOT / "configs/comparison.json"),
        "models": {
            b: {k: sha(p) for k, p in files(b).items()} for b in ["cold", "full"]
        },
    }
    path = RUN / "lock.json"
    if path.exists() and digest(read(path)) != digest(cfg):
        raise ValueError("frozen configuration changed")
    if not path.exists():
        path.write_text(json.dumps(cfg, indent=2))
    return digest(cfg)


def confidence(rows):
    # Paired page bootstrap preserves shared page difficulty.
    mat = np.array(
        [
            [
                [
                    r["counts"].get(k, 0)
                    for k in (
                        "exact",
                        "plain",
                        "attach_tp",
                        "attach_gt",
                        "attach_pred",
                        "layout_tp",
                        "layout_gt",
                        "layout_pred",
                    )
                ]
                for r in run
            ]
            for run in rows
        ]
    )
    rng = np.random.default_rng(42)
    sums = mat[:, rng.integers(0, mat.shape[1], (2000, mat.shape[1])), :].sum(2)
    result = {}
    for title, i, j in [("plainRecall", 0, 1), ("attachF1", 2, 3), ("layoutF1", 5, 6)]:
        metric = sums[:, :, i] / np.maximum(
            1, sums[:, :, j] if i == 0 else 0.5 * (sums[:, :, j] + sums[:, :, j + 1])
        )
        result[title] = np.percentile(metric[1] - metric[0], [2.5, 97.5]).tolist()
    return result


def run(budget, split, setting):
    torch.set_num_threads(1)
    size = setting["size"]
    net = load_net(RUN / budget / "structure.pt")
    ids = keys("test" if split == "test" else "val")
    if split == "d0":
        ids = [k for k in ids if int(k) < 40]
    rows = [[], []]
    timings = []
    model = files(budget)
    yolo, ctc = sha(model["layout"]), sha(model["recognitionHead"])
    for k in ids:
        lines, boxes, w, h = load_page(budget, k, size)
        low = read(RUN / budget / f"boxes{size}" / f"{k}.json")
        decoded = read(RUN / budget / f"lines/{k}.json")
        if yolo != low["hash"] or ctc != decoded["head"]:
            raise ValueError("stale predictions")
        elapsed = []
        for i, method in enumerate([None, net]):
            start = time.perf_counter()
            nodes, edges = reconstruct(
                k, lines, boxes, w, h, method, setting["settings"]
            )
            elapsed.append((time.perf_counter() - start) * 1e3)
            row = page_score(annotations(k), lines, low["boxes"], nodes, edges, w, h)
            rows[i].append(dict(key=k, **row))
        timings.append(elapsed)
    report = {
        "budget": budget,
        "split": split,
        "settings": setting,
        "paired95": confidence(rows),
    }
    for index, name in enumerate(["V1", "C"]):
        summary = aggregate(rows[index])
        summary["fusionMsP50P95"] = np.percentile(
            np.asarray(timings)[1:, index], [50, 95]
        ).tolist()
        summary["modelBytes"] = sum(
            p.stat().st_size
            for label, p in model.items()
            if label != "structure" or index
        )
        print(
            budget,
            split,
            name,
            {
                key: round(summary[key], 4)
                for key in ["mAP50", "plainRecall", "singleOCR"]
            },
            summary["layout"],
            summary["attach"],
            summary["counts"],
            flush=True,
        )
        report[name] = summary
    return report, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["d0", "val", "test", "freeze"])
    p.add_argument("--budget", choices=["cold", "full"])
    args = p.parse_args()
    if args.split in ["freeze", "test"]:
        if args.budget:
            raise ValueError("freeze and test both budgets together")
        if args.split == "test" and not (RUN / "lock.json").exists():
            raise ValueError("freeze before test")
        print("frozen", freeze(), flush=True)
        if args.split == "freeze":
            raise SystemExit(0)
    for budget in [args.budget] if args.budget else ["cold", "full"]:
        setting = read(ROOT / "configs/comparison.json")[budget]
        report, rows = run(budget, args.split, setting)
        out = RUN / budget
        (out / f"{args.split}.json").write_text(json.dumps(report, indent=2))
        (out / f"{args.split}-rows.json").write_text(json.dumps(rows))
