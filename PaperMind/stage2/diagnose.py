"""Additional localization and ranking diagnostics on sealed predictions."""

import numpy as np
import torch

from papermind.structure import KINDS, overlap
from scripts.math_split import keys, read
from scripts.score_math import ap50, match
from stage2.evaluate import POLICY, WORK, check_lock, save
from stage2.runtime import analyze, assemble, networks, structure
from stage2.train import page, truth


def diagnose(split, policy):
    cfg = read(POLICY)[policy]
    nets = networks(WORK, cfg)
    net = structure(WORK)
    n = 0
    hits = 0
    covered = 0
    high = 0
    ap75 = []
    count = 0
    examples = []
    for key in keys(split):
        parts = {}
        for v in cfg["views"]:
            tag, size = v.split(":")
            b, lines, w, h = page(key, tag, int(size))
            parts[v] = analyze(nets, b, lines, w, h)
        raw, nodes, _ = assemble(key, parts, lines, w, h, net, cfg)
        extra = [
            [*r.bbox, r.confidence, KINDS.index(r.kind)]
            for r in nodes
            if r.producer == "structure-v3"
        ]
        g = truth(key)
        g = g[g[:, 4] == 0]
        arr = np.asarray([v for v in raw + extra if v[5] == 0]).reshape(-1, 6)
        arr[:, :4] /= [w, h, w, h]
        arr = arr[np.argsort(-arr[:, 4], kind="stable")]
        m = overlap(arr[:, :4], g[:, :4])
        n += len(g)
        count += len(arr)
        if len(g):
            hits += len(match(arr[: len(g)], g))
            covered += len(match(arr, g))
            high += int((m.max(axis=0, initial=0) >= 0.75).sum())
            if key in ("037", "340", "971"):
                shown = np.asarray(
                    [[*r.bbox, r.confidence, 0] for r in nodes if r.kind == "question"]
                ).reshape(-1, 6)
                shown[:, :4] /= [w, h, w, h]
                for j, gt in enumerate(g):
                    left, top = {
                        "037": (0.021, 0.265),
                        "340": (0.204, 0.742),
                        "971": (0.008, 0.774),
                    }[key]
                    if np.abs(gt[:2] - [left, top]).max() < 0.003:
                        q = overlap(shown[:, :4], g[j : j + 1, :4]).ravel()
                        examples.append(
                            {
                                "key": key,
                                "iou": float(q.max(initial=0)),
                                "hit": j in match(shown, g).values(),
                            }
                        )
        for row, score in zip(m, arr[:, 4], strict=True):
            good = row.max(initial=0) >= 0.75
            if good:
                m[:, row.argmax()] = 0
            ap75.append((score, int(good)))
    return {
        "questions": n,
        "candidates": count,
        "topNRecall": hits / n,
        "recall": covered / n,
        "coverage75": high / n,
        "AP75": ap50(ap75, n),
        "examples": examples,
    }


if __name__ == "__main__":
    check_lock()
    torch.set_num_threads(1)
    report = {}
    for split in ("val", "test"):
        report[split] = {}
        for name in ("control", "single", "primary"):
            result = diagnose(split, name)
            report[split][name] = result
            print(split, name, result, flush=True)
    save(WORK / "diagnose.json", report)
