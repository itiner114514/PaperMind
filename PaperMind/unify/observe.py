"""Inspect only development pages until the policy and model files are locked."""

from functools import lru_cache

import numpy as np
import torch

from hardmine.evaluate import report, row
from scripts.math_split import keys, read
from scripts.score_math import ap50, match, rate
from stage2.train import truth
from unify import BASE
from unify.adapt import TUNED
from unify.model import MODES
from unify.precompute import OLD
from unify.runtime import combine, resolve, schemes

GRAPHS = ["g-repeat", "g-transfer", "g-original"]
TAGS = ["old", *GRAPHS, "short", *MODES, *TUNED]


def load(key, tags):
    result = {}
    for tag in tags:
        with np.load(BASE / f"pred/{tag}/{key}.npz") as z:
            for k in z.files:
                x = z[k]
                result[k] = (x[:, :6], x[:, 6].astype(int))
    return result


@lru_cache
def native(key):
    return truth(key)


def options(tags):
    result = {k: k for k in OLD} if "old" in tags else {}
    for tag in tags:
        if tag == "old":
            continue
        result[tag] = tag
        if tag.startswith("g-"):
            for m in ["edges", "ink"]:
                result[m + "-" + tag] = m + "-" + tag
        if tag == "hierarchy":
            result["whole-hierarchy"] = "whole-hierarchy"
    if {"old", "short", "g-transfer", "hierarchy", "unified"}.issubset(tags):
        for family in ["assisted", "independent"]:
            result.update(
                {
                    k: v
                    for k, v in schemes(family).items()
                    if "tuned" not in k or "tuned-unified" in tags
                }
            )
    return result


def display(name, rep):
    print(
        name,
        *(round(v * 100, 2) for v in [rep["mAP50"], *rep["AP50"].values()]),
        flush=True,
    )


def scores(split, tags, specs=None, cut=None, verbose=True):
    if split == "test":
        from unify.evaluate import check

        check()
    simple = options(tags)
    rows = {name: [] for name in [*simple, *(specs or {})]}
    for k in keys(split):
        cache = load(k, tags)
        pred = {name: resolve(cache, op) for name, op in simple.items()}
        for name, parts in (specs or {}).items():
            pred[name] = combine([pred[t] for t in parts])
        gt = native(k)
        for name, (a, s) in pred.items():
            rows[name].append(row(k, a, s, gt, cut[name] if cut else None))
    result = {}
    for name, rr in rows.items():
        result[name] = report(rr, not cut)
        if verbose:
            display(name, result[name])
    return result, rows


def external(split, cuts=None):
    if split == "test":
        from unify.evaluate import check

        check()
    result = {}
    for tag in MODES:
        rows = []
        n = 0
        for r in read(BASE / f"cc-{split}.json"):
            key = r["page_id"]
            w, h = r["width"], r["height"]
            b = np.array(r["bboxes"]) / [w, h, w, h]
            g = np.c_[b, np.zeros(len(b))]
            a = load(key, [tag])[tag][0]
            a = a[a[:, 5] == 0]
            hits = match(a, g)
            rows.append(
                (key, len(g), [[float(x[4]), int(i in hits)] for i, x in enumerate(a)])
            )
            n += len(g)
        pairs = [p for k, n2, b in rows for p in b]
        pred = np.array(pairs).reshape(-1, 2)
        grid = np.arange(0.025, 0.976, 0.025)
        mask = pred[:, 0, None] >= grid
        f = 2 * (mask * pred[:, 1, None]).sum(0) / (n + mask.sum(0))
        threshold = float(grid[f.argmax()]) if cuts is None else cuts[tag]
        active = pred[:, 0] >= threshold
        result[tag] = {
            "question": ap50(pairs, n),
            "threshold": threshold,
            "rate": rate(int(pred[active, 1].sum()), int(active.sum()), n),
            "pages": len(rows),
        }
        print("external", tag, result[tag], flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    tags = [t for t in TAGS if (BASE / f"pred/{t}/{keys('val')[-1]}.npz").exists()]
    scores("val", tags)
