"""Training-only sensitivity analysis for inconsistent inclusion of answer areas."""

import csv
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import torch

from hardmine import BASE
from papermind.structure import area, intersection, overlap
from scripts.math_split import annotations, keys
from stage2.evaluate import save


@lru_cache
def conflicts():
    with (BASE / "copies.csv").open() as f:
        return {
            (r["reference"], r["id1"])
            for r in csv.DictReader(f)
            if float(r["iou"]) < 0.5
        }


def options(q, s):
    # A possible alternative boundary, never substituted for the official target.
    z = np.asarray(s)
    cover = intersection(q[None], z)[0] / area(z)
    if cover.max() < 0.35:
        merged = np.r_[
            np.minimum(z[:, :2].min(0), q[:2]), np.maximum(z[:, 2:].max(0), q[2:])
        ]
        if area(merged[None])[0] <= area(q[None])[0] * 5:
            return merged
    if cover.min() > 0.7:
        x, y, r, d = q
        a, t = z[:, :2].min(0)
        if y + 0.18 * (d - y) < t < y + 0.69 * (d - y):
            return np.array([x, y, r, t])
        if x + 0.3 * (r - x) < a < x + 0.75 * (r - x) and len(z) == 1:
            return np.array([x, y, a, d])
    return None


def weights(k, b, g):
    assert k in keys("full")
    elems = annotations(k)
    slots = defaultdict(list)
    for e in elems:
        if e["element_type"] == "ResponseSlot":
            slots[e["parent_id"]].append(np.asarray(e["bbox"]) / 1000)
    w = np.ones(len(b), np.float32)
    iou = overlap(b[:, :4], g[:, :4]) * (b[:, 5, None] == g[None, :, 4])
    for j, e in enumerate(elems):
        name = e["element_id"]
        c = g[j, 4]
        if (k, name) in conflicts():
            w[iou[:, j] > 0.15] = 0.25
        if c != 0 or not slots[name]:
            continue
        alt = options(g[j, :4], slots[name])
        if alt is None:
            continue
        v = overlap(b[:, :4], alt[None])[:, 0]
        change = (b[:, 5] == 0) & (v >= 0.5) & (iou.max(1) < 0.5)
        w[change] = 0.25
    return torch.from_numpy(w)


def coverage(k):
    a = annotations(k)
    out = {}
    for e in a:
        if e["element_type"] != "Question":
            continue
        z = np.asarray([v["bbox"] for v in a if v["parent_id"] == e["element_id"]])
        if len(z):
            score = intersection(np.asarray(e["bbox"])[None, :], z)[0] / area(z)
            out[e["element_id"]] = float(score.mean())
    return out


def flips():
    data = Counter()
    rows = []
    with (BASE / "copies.csv").open() as f:
        for r in csv.DictReader(f):
            if r["type"] != "Question":
                continue
            a = coverage(r["reference"]).get(r["id1"])
            b = coverage(r["copy"]).get(r["id2"])
            if a is None or b is None:
                continue
            change = "changed" if (a > 0.5) != (b > 0.5) else "stable"
            data[change] += 1
            if float(r["iou"]) < 0.5:
                data[change + "_below50"] += 1
            rows.append({**r, "firstCoverage": a, "copyCoverage": b})
    save(BASE / "slot-shifts.json", {"counts": data, "pairs": rows})
    print(data)


if __name__ == "__main__":
    flips()
