"""Locked diagnostic strata. No search or adjustments on held pages."""

from collections import Counter, defaultdict

import numpy as np

from crossfit.sources import inputs
from hardmine.stress import score
from papermind.structure import area, intersection, line_boxes, overlap
from scripts.math_split import keys, read
from scripts.score_math import ap50, match
from stage2.evaluate import save
from stage2.train import truth
from unify import BASE
from unify.evaluate import check
from unify.observe import TAGS, load, options
from unify.runtime import combine, resolve


def coverage(a, g):
    if not len(a):
        return np.zeros(len(g), bool)
    return overlap(a[:, :4], g[:, :4]).max(0) >= 0.5


def run():
    decision = check()
    simple = options(TAGS)
    stats = defaultdict(Counter)
    for k in keys("test"):
        vals = load(k, TAGS)
        gt = truth(k)
        pred, text, w, h = inputs(k, "final", ["yolo"])
        g = gt[gt[:, 4] == 0]
        yolo = pred["yolo"]
        raw = coverage(yolo[yolo[:, 5] == 0], g)
        q = line_boxes(text, w, h)
        blank = ((intersection(g[:, :4], q) / area(q)[None, :]) >= 0.5).sum(1) == 0
        short = (g[:, 2] - g[:, 0] < 0.30) & (g[:, 3] - g[:, 1] < 0.04)
        masks = {
            "all": np.ones(len(g), bool),
            "short": short,
            "no_line": blank,
            "no_yolo": ~raw,
            "crowded": np.full(len(g), len(g) >= 14),
        }
        for name in ["primary", "free", "assisted", "independent"]:
            b = (
                combine([resolve(vals, simple[t]) for t in decision["specs"][name]])[0]
                if name in decision["specs"]
                else vals[name][0]
            )
            a = b[b[:, 5] == 0]
            covered = coverage(a, g)
            cut = decision["cuts"][name][0]
            correct = np.zeros(len(g), bool)
            for i, j in match(a, g).items():
                correct[j] = a[i, 4] >= cut
            for label, mask in masks.items():
                stats[name + "-" + label].update(
                    {
                        "gt": int(mask.sum()),
                        "correct": int((mask & correct).sum()),
                        "covered": int((mask & covered).sum()),
                    }
                )
    save(BASE / "coverage.json", stats)
    group = defaultdict(list)
    tag = decision["printModel"]
    for r in read(BASE / "cc-test.json"):
        w, h = r["width"], r["height"]
        a = load(r["page_id"], [tag])[tag][0]
        g = np.asarray(r["bboxes"]) / [w, h, w, h]
        b = score(a[a[:, 5] == 0], g, decision["printCuts"][tag])
        group[r["split_group"]].append(b)
    out = []
    for rows in group.values():
        gt = sum(r["gt"] for r in rows)
        out.append(
            {
                "pages": len(rows),
                "gt": gt,
                "correct": sum(r["correct"] for r in rows),
                "pred": sum(r["pred"] for r in rows),
                "ap50": ap50([v for r in rows for v in r["ap"]], gt),
            }
        )
    save(BASE / "groups.json", out)
    print(dict(stats), out)


if __name__ == "__main__":
    run()
