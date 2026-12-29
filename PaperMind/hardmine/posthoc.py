"""Independent replay of locked deployment choices with the original page-level scorer."""

from collections import Counter, defaultdict

import numpy as np
import torch

from crossfit import ink
from crossfit.sources import inputs
from hardmine import BASE
from hardmine.evaluate import check
from hardmine.runtime import Page, required
from papermind.structure import area, intersection, line_boxes, overlap
from scripts.math_split import annotations, keys, read
from scripts.score_math import aggregate, match, page_score
from stage2.evaluate import save
from stage2.train import truth


def run():
    specs = check()
    compared = ["free", "independent", "one", "assisted", "edges-verified-hard-recover"]
    names = required([b for t in compared for b in specs[t]["branches"]])
    scores = read(BASE / "test.json")
    stats = defaultdict(Counter)
    docs = defaultdict(list)
    for k in keys("test"):
        page = Page(*inputs(k, "final", names), raster=ink.read(k))
        g = truth(k)
        e = annotations(k)
        idx = np.flatnonzero(g[:, 4] == 0)
        l = line_boxes(page.text, page.w, page.h)
        has = (intersection(g[:, :4], l) / area(l)[None, :] > 0.5).any(1)
        raw = page.pred["yolo"]
        can = (overlap(g[:, :4], raw[raw[:, 5] == 0, :4]) >= 0.5).any(1)
        found = {}
        for name in compared:
            box, nodes, edges, shown, _ = page.document(k, specs[name])
            recorded = page_score(e, page.text, box, nodes, edges, page.w, page.h)
            docs[name].append(recorded)
            found[name] = set(match(shown, g).values())
        for i in idx:
            w, h = g[i, 2:4] - g[i, :2]
            tags = [
                "all",
                "line" if has[i] else "no_line",
                "dense" if len(idx) >= 14 else "normal",
                "short" if w < 0.3 and h < 0.04 else "other",
                "covered_yolo" if can[i] else "uncovered_yolo",
            ]
            for tag in tags:
                c = stats[tag]
                c["n"] += 1
                for label in compared:
                    c[label] += int(i in found[label])
                for left, right in [("independent", "free"), ("assisted", "one")]:
                    c[left + "_won"] += int(i in found[left] - found[right])
                    c[left + "_lost"] += int(i in found[right] - found[left])
    for n in compared:
        report = aggregate(docs[n])
        assert (
            report["AP50"] == scores[n]["AP50"]
            and report["question"] == scores[n]["question"]
        )
        print(n, report["mAP50"], report["plainRecall"], flush=True)
    save(BASE / "test-strata.json", stats)
    save(BASE / "replay.json", {n: aggregate(docs[n]) for n in compared})


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
