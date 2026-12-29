"""Freeze model choices on validation. Raw ranked predictions determine AP, never the display cutoff."""

import argparse
from collections import Counter

import numpy as np
import torch

from crossfit import ink
from crossfit.evaluate import GRID
from crossfit.evaluate import PIN as OLD
from crossfit.evaluate import check as check_old
from crossfit.sources import inputs
from hardmine import BASE
from hardmine.audit import error_type
from hardmine.runtime import ARMS, Page, required
from papermind.document import sha
from papermind.structure import KINDS
from scripts.math_split import LOCK, ROOT, keys, read
from scripts.score_math import ap50, match, rate
from stage2.evaluate import save
from stage2.train import truth

PIN = BASE / "sealed.json"
OLD_NAMES = ["free", "free_plus", "one", "edges-held"]
STATIC = {
    "line-base": "pointer",
    **{"line-" + v: "line:" + v for v in ARMS},
    **{"swap-" + v: "ink:" + v for v in ARMS},
    **{
        mode + "-" + kind: mode + ":" + kind
        for mode in ["ink", "edges"]
        for kind in ["mine", "plus", "blend", "blend-rank", "robust"]
    },
    **{
        mode + "-verified-" + v: mode + ":verified-" + v
        for mode in ["ink", "edges"]
        for v in ARMS
        if v != "hard"
    },
    "ink-context": "ink:context",
}


def options():
    fixed = {k: read(OLD)["policies"][k]["branches"] for k in OLD_NAMES}
    fixed.update({k: [v] * 3 for k, v in STATIC.items()})
    return fixed


def row(k, a, s, g, cut=None):
    hits = match(a, g)
    ap = [[] for _ in KINDS]
    n = np.bincount(g[:, 4].astype(int), minlength=3)
    for j, v in enumerate(a):
        ap[int(v[5])].append([float(v[4]), int(j in hits)])
    counts = {f"{c}_gt": int(n[i]) for i, c in enumerate(KINDS)}
    info = Counter()
    if cut is not None:
        keep = a[:, 4] >= np.asarray(cut)[a[:, 5].astype(int)]
        for j in np.flatnonzero(keep):
            c = KINDS[int(a[j, 5])]
            info[c + "_pred"] += 1
            if j in hits:
                info[c + "_tp"] += 1
                info[c + "_origin_" + str(int(s[j]))] += 1
        wrong = [j for j in np.flatnonzero(keep & (a[:, 5] == 0)) if j not in hits]
        info.update(error_type(a[wrong], g))
    return {"key": k, "ap": ap, "counts": {**counts, **info}}


def report(rows, select=False):
    cnt = Counter()
    for r in rows:
        cnt.update(r["counts"])
    scores = {}
    thresholds = []
    more = {}
    for i, c in enumerate(KINDS):
        pairs = [v for r in rows for v in r["ap"][i]]
        n = cnt[c + "_gt"]
        scores[c] = ap50(pairs, n)
        if select:
            arr = np.asarray(pairs).reshape(-1, 2)
            shown = arr[:, 0, None] >= GRID
            tp = (shown * arr[:, 1, None]).sum(0)
            recall = tp / n
            f1 = 2 * tp / (shown.sum(0) + n)
            if i == 0 and recall.max() >= 0.70:
                f1[recall < 0.70] = -1
            thresholds.append(float(GRID[f1.argmax()]))
        else:
            more[c] = rate(cnt[c + "_tp"], cnt[c + "_pred"], n)
        if i == 0:
            # Precision at a fixed recall is descriptive only. The operating point stays frozen.
            hits = np.asarray(
                [v[1] for v in sorted(pairs, key=lambda v: -v[0])]
            ).cumsum()
            for level in [0.5, 0.6, 0.65, 0.7]:
                z = int(np.searchsorted(hits, n * level))
                more[f"precision_at_{level}"] = (
                    float(hits[z] / (z + 1)) if z < len(hits) else None
                )
    return dict(
        pages=len(rows),
        mAP50=float(np.mean(list(scores.values()))),
        AP50=scores,
        threshold=thresholds,
        counts=dict(cnt),
        **more,
    )


def observe(split, specs, select=False):
    cache = {name: [] for name in specs}
    names = required([b for v in specs.values() for b in v["branches"]])
    for i, k in enumerate(keys(split)):
        sample = Page(*inputs(k, "final", names), raster=ink.read(k))
        g = truth(k)
        for name, cfg in specs.items():
            a, s = sample.combine(cfg["branches"])
            cache[name].append(row(k, a, s, g, None if select else cfg["threshold"]))
        if (i + 1) % 40 == 0:
            print("observed", split, i + 1, flush=True)
    result = {}
    for name, rows in cache.items():
        stats = report(rows, select)
        result[name] = stats
        if not select:
            save(BASE / f"{split}-{name}-rows.json", rows)
        print(
            split,
            name,
            *[round(v * 100, 3) for v in [stats["mAP50"], *stats["AP50"].values()]],
            flush=True,
        )
    return result


def choose(result):
    branches = options()
    specs = {
        n: {"branches": b, "threshold": result[n]["threshold"]}
        for n, b in branches.items()
    }

    def top(names, i):
        return max(names, key=lambda tag: result[tag]["AP50"][KINDS[i]])

    for label, names in [
        (
            "independent",
            [
                "free",
                "ink-mine",
                "ink-context",
                "ink-plus",
                "ink-robust",
                "ink-blend",
                "ink-blend-rank",
                *["ink-verified-" + v for v in ARMS if v != "hard"],
                *["swap-" + v for v in ARMS],
            ],
        ),
        (
            "assisted",
            [
                "one",
                "edges-held",
                "edges-mine",
                "edges-plus",
                "edges-robust",
                "edges-blend",
                "edges-blend-rank",
                *["edges-verified-" + v for v in ARMS if v != "hard"],
            ],
        ),
    ]:
        chosen = [top(names, i) for i in range(3)]
        specs[label] = {
            "branches": [branches[n][i] for i, n in enumerate(chosen)],
            "threshold": [result[n]["threshold"][i] for i, n in enumerate(chosen)],
            "selected": chosen,
        }
    specs["two"] = {
        "branches": [*specs["independent"]["branches"][:2], "detail"],
        "threshold": [
            *specs["independent"]["threshold"][:2],
            specs["free_plus"]["threshold"][2],
        ],
    }
    return specs


def hashes():
    check_old()
    files = [
        OLD,
        LOCK,
        BASE / "pool.json",
        BASE / "copies.csv",
        BASE / "validation.json",
        *sorted(BASE.glob("*/*.pt")),
        *sorted(BASE.glob("*/done.json")),
    ]
    files += [
        ROOT / f"hardmine/{n}.py"
        for n in [
            "__init__",
            "evaluate",
            "context",
            "audit",
            "pointer",
            "rank",
            "runtime",
            "prepare",
            "fetch",
            "noise",
            "consistency",
            "parse",
            "stress",
        ]
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def check():
    pin = read(PIN)
    if (
        pin["policies"] != choose(read(BASE / "validation.json"))
        or pin["hashes"] != hashes()
    ):
        raise ValueError("changed after selection")
    return pin["policies"]


def validate_sources():
    ids = keys("full")
    plan = read(LOCK)["pages"]
    pool = read(BASE / "pool.json")
    assert set(ids).isdisjoint(keys("val") + keys("test"))
    assert set(pool["transfer"]).isdisjoint(r["key"] for r in plan)
    groups = {r["group"] for r in plan if r["key"] in pool["recover"]}
    assert len(groups) == len(pool["recover"]) and all(
        r["split"] == "quarantine" for r in plan if r["group"] in groups
    )
    for arm in ARMS:
        run = read(BASE / f"{arm}-42/done.json")
        assert run["train"] == ids and run["epochs"] == 32
        expected = {
            "hard": [],
            "hard-repeat": ids,
            "hard-recover": pool["recover"],
            "hard-transfer": pool["transfer"],
        }
        assert run["supplement"] == expected[arm]
    for name in [
        "ink-mine",
        "edges-mine",
        "ink-context",
        "ink-plus",
        "edges-plus",
        "ink-robust",
        "edges-robust",
    ]:
        d = read(BASE / name / "done.json")
        assert d["train"] == ids and d["val"] == keys("val")
    if PIN.exists():
        for tag in ["independent", "two"]:
            assert "yolo" not in required(read(PIN)["policies"][tag]["branches"])


def lock():
    if PIN.exists():
        raise FileExistsError(PIN)
    validate_sources()
    check_old()
    result = observe("val", {n: {"branches": v} for n, v in options().items()}, True)
    save(BASE / "validation.json", result)
    for name in OLD_NAMES:
        assert (
            abs(result[name]["mAP50"] - read(OLD.parent / "val.json")[name]["mAP50"])
            < 1e-10
        )
        assert result[name]["threshold"] == read(OLD)["policies"][name]["threshold"]
    cfg = choose(result)
    assert all(
        "yolo" not in required(cfg[n]["branches"]) for n in ["independent", "two"]
    )
    save(
        PIN,
        {
            "policies": cfg,
            "hashes": hashes(),
            "primary": "assisted",
            "independent": "independent",
            "side": 1280,
            "tta": False,
        },
    )
    print("sealed", sha(PIN), cfg["independent"], cfg["assisted"], flush=True)


def score(split):
    specs = check()
    validate_sources()
    report = observe(split, specs)
    for n in OLD_NAMES:
        old = read(OLD.parent / f"{split}.json")[n]
        assert abs(old["mAP50"] - report[n]["mAP50"]) < 1e-10
        assert old["question"] == report[n]["question"]
    save(BASE / f"{split}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=["lock", "val", "full", "test"])
    torch.set_num_threads(2)
    for name in parser.parse_args().stages:
        if name == "lock":
            lock()
        else:
            score(name)
