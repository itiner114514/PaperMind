"""Validation-only calibration and locked evaluation. AP uses candidate scores before display."""

import argparse
from collections import Counter

import numpy as np
import torch

from crossfit import ink
from crossfit.folds import OUT, PLAN
from crossfit.runtime import PRESETS, RAW, Page, policies, required
from crossfit.sources import MODES, inputs
from crossfit.vision import DIGEST, WEIGHT
from generalize.evaluate import PIN as PREV
from generalize.evaluate import check as previous_check
from papermind.document import sha
from papermind.structure import KINDS, overlap
from scripts.math_split import LOCK, ROOT, annotations, keys, read
from scripts.score_math import aggregate, ap50, match, page_score
from stage2.evaluate import save
from stage2.train import truth

PIN = OUT / "sealed.json"
GRID = np.arange(1, 39) / 40


def dev():
    branches = [
        *RAW,
        *[
            f"{mode}-{how}-{v}"
            for mode in MODES
            for how in ["held", "seen"]
            for v in PRESETS
        ],
    ]
    scores = {br: [[] for _ in KINDS] for br in branches}
    n = np.zeros(3, dtype=int)
    for k in keys("val"):
        sample = Page(*inputs(k, "final", RAW), raster=ink.read(k))
        g = truth(k)
        n += np.bincount(g[:, 4].astype(int), minlength=3)
        for branch in branches:
            b, _ = sample.get(branch)
            hits = match(b, g)
            for i, r in enumerate(b):
                scores[branch][int(r[5])].append((float(r[4]), int(i in hits)))
    result = {}
    for name, parts in scores.items():
        vals = []
        for c, pairs in enumerate(parts):
            arr = np.array(pairs).reshape(-1, 2)
            pred = arr[:, 0, None] >= GRID
            tp = (pred * arr[:, 1, None]).sum(0)
            recall = tp / n[c]
            f1 = 2 * tp / (pred.sum(0) + n[c])
            if c == 0 and max(recall) >= 0.70:
                f1[recall < 0.70] = -1
            idx = int(f1.argmax())
            vals.append(
                {
                    "AP50": ap50(pairs, n[c]),
                    "f1": float(f1[idx]),
                    "recall": float(recall[idx]),
                    "threshold": float(GRID[idx]),
                }
            )
        result[name] = vals
        print(name, *(round(v["AP50"] * 100, 2) for v in vals), flush=True)
    return result


def select(result):
    cfg = policies()

    def best(names, c):
        pool = [
            n
            for n in result
            if n in names or any(n.startswith(m + "-held-") for m in names)
        ]
        return max(pool, key=lambda n: result[n][c]["AP50"])

    for tag, names in [
        ("free", ["pointer", "grid", "independent", "ink"]),
        ("light", ["pointer", "detail"]),
        ("free_plus", ["pointer", "detail", "grid", "independent", "ink"]),
        ("one", ["pointer", "yolo", "detector", "single", "edges"]),
        ("all", ["pointer", "grid", "yolo", *MODES]),
    ]:
        cfg[tag] = [best(names, c) for c in range(3)]
    cfg["slot_only"] = [*cfg["free"][:2], "yolo"]
    return {
        name: {
            "branches": spec,
            "threshold": [result[s][i]["threshold"] for i, s in enumerate(spec)],
        }
        for name, spec in cfg.items()
    }


def hashes():
    previous_check()
    assert sha(WEIGHT) == DIGEST
    files = [
        ROOT / "artifacts/generalize/average/weights/best.pt",
        *[
            ROOT / k
            for k in read(ROOT / "artifacts/comparison/lock.json")["code"]
            if k.startswith(("papermind/", "scripts/"))
        ],
        *[
            ROOT / k
            for k in read(ROOT / "artifacts/stage2/sealed.json")["hashes"]
            if k.startswith(("vendor/", "stage2/", "models/PP-OCR"))
        ],
        *sorted((ROOT / "generalize").glob("*.py")),
        LOCK,
        PREV,
        PLAN,
        OUT / "selection.json",
        ROOT / "models/PP-OCRv5_mobile_rec_pretrained.pdparams",
        *sorted((ROOT / "crossfit").glob("*.py")),
        *sorted(OUT.glob("*/best.pt")),
        *sorted(OUT.glob("*-*/net*.pt")),
        *sorted(OUT.glob("*/done.json")),
        *sorted(OUT.glob("yolo*/weights/best.pt")),
        *sorted(OUT.glob("yolo*/results.csv")),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def check():
    sealed = read(PIN)
    if (
        sealed["hashes"] != hashes()
        or sealed["policies"] != select(read(OUT / "selection.json"))
        or sealed["encoder"] != DIGEST
    ):
        raise ValueError("Sealed experiment changed")
    return sealed["policies"]


def lock():
    if PIN.exists():
        raise FileExistsError(PIN)
    from crossfit.audit import folds

    folds()
    result = dev()
    cfg = select(result)
    save(OUT / "selection.json", result)
    save(PIN, {"policies": cfg, "hashes": hashes(), "encoder": DIGEST})
    print("Sealed", cfg["free"], cfg["one"], cfg["all"], sha(PIN), flush=True)


def details(shown, origin, g, detector, entries):
    accept = match(shown, g)
    raw = detector[detector[:, 5] == 0]
    q = g[g[:, 4] == 0]
    matchable = overlap(raw[:, :4], q[:, :4]).max(0, initial=0) >= 0.5
    indices = np.flatnonzero(g[:, 4] == 0)
    figs = {e.get("parent_id") for e in entries if e["element_type"] == "Figure"}
    art = np.array(
        [e["element_id"] in figs for e in entries if e["element_type"] == "Question"],
        dtype=bool,
    )
    assert len(art) == len(q)
    r = Counter(
        questions=len(q),
        illustrated=int(art.sum()),
        missingYOLO=int((~matchable).sum()),
    )
    for i, j in accept.items():
        c = int(g[j, 4])
        r[f"{KINDS[c]}_{int(origin[i])}"] += 1
        if not c:
            t = np.searchsorted(indices, j)
            r["artHits"] += int(art[t])
            r["unique"] += int(not matchable[t])
    return dict(r)


def score(split):
    from generalize.learn import annotations as complete

    specs = check()
    assert {n for cfg in specs.values() for n in required(cfg["branches"])} == set(RAW)
    rows = {n: [] for n in specs}
    stats = {n: Counter() for n in specs}
    for k in keys(split):
        sample = Page(*inputs(k, "final", RAW), raster=ink.read(k))
        gt = annotations(k)
        g = truth(k)
        entries = complete(k)
        for name, cfg in specs.items():
            raw, nodes, edges, shown, origin = sample.document(k, cfg)
            info = details(shown, origin, g, sample.pred["yolo"], entries)
            row = page_score(gt, sample.text, raw, nodes, edges, sample.w, sample.h)
            rows[name].append({"key": k, **row, "details": info})
            stats[name].update(info)
    report = {}
    for name, items in rows.items():
        summary = aggregate(items)
        for c in KINDS:
            assert summary[c]["correct"] == sum(
                stats[name][f"{c}_{j}"] for j in range(4)
            )
        report[name] = {**summary, "details": dict(stats[name])}
        save(OUT / f"{split}-{name}-rows.json", items)
        print(
            split,
            name,
            *(
                round(x * 100, 2)
                for x in [
                    summary["mAP50"],
                    *summary["AP50"].values(),
                    summary["question"]["recall"],
                    summary["layout"]["f1"],
                ]
            ),
            flush=True,
        )
    check()
    save(OUT / f"{split}.json", report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["lock", "full", "val", "test"])
    action = parser.parse_args().action
    if action == "lock":
        lock()
    else:
        if (OUT / f"{action}.json").exists():
            raise FileExistsError(action)
        score(action)
