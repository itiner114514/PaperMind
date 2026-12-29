"""Small predeclared validation matrix. Never iterate over held-out pages."""

import argparse
import json

import torch

from papermind.structure import classify, load_net, reconstruct
from scripts.math_split import ROOT, RUN, annotations, keys, read
from scripts.score_math import aggregate, page_score
from scripts.train_structure import load_page


def select(budget):
    if (RUN / "lock.json").exists():
        raise RuntimeError("models already frozen")
    torch.set_num_threads(1)
    cfg = ROOT / "configs/comparison.json"
    configs = read(cfg)
    size = configs[budget]["size"]
    net = load_net(RUN / budget / "structure.pt")
    ids = read(RUN / budget / "training.json")["valIds"]
    assert set(ids) <= set(keys("val"))
    settings = [
        {"role_min": r, "link_min": 0.62, "bind_min": b}
        for r in (0.58, 0.8)
        for b in (0.46, 0.58)
    ]
    results = [[] for _ in settings]
    for k in ids:
        lines, boxes, w, h = load_page(budget, k, size)
        outputs = classify(net, lines, boxes, w, h)
        for i, setting in enumerate(settings):
            nodes, edges = reconstruct(
                k, lines, boxes, w, h, settings=setting, outputs=outputs
            )
            results[i].append(
                page_score(annotations(k), lines, boxes, nodes, edges, w, h)
            )
    rows = []
    for setting, res in zip(settings, results, strict=True):
        metrics = aggregate(res)
        score = (
            0.45 * metrics["attach"]["f1"]
            + 0.30 * metrics["plainRecall"]
            + 0.25 * metrics["layout"]["f1"]
        )
        row = {
            "settings": setting,
            "plainRecall": metrics["plainRecall"],
            "layout": metrics["layout"],
            "attach": metrics["attach"],
            "score": score,
        }
        print(
            setting,
            metrics["plainRecall"],
            metrics["layout"]["f1"],
            metrics["attach"]["f1"],
            score,
        )
        rows.append(row)
    (RUN / budget / "validation-grid.json").write_text(json.dumps(rows, indent=2))
    configs[budget]["settings"] = max(rows, key=lambda x: x["score"])["settings"]
    cfg.write_text(json.dumps(configs, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("budget", choices=["cold", "full"])
    select(p.parse_args().budget)
