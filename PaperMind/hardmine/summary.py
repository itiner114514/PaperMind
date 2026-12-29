"""Recompute mAP and paired intervals using the original per-page protocol."""

import argparse
import csv

import numpy as np

from hardmine import BASE
from hardmine.evaluate import check, report
from papermind.structure import KINDS
from scripts.math_split import keys, read
from stage2.audit import bootstrap
from stage2.evaluate import save

PAIRS = [
    ("assisted", "one"),
    ("assisted", "edges-held"),
    ("independent", "free"),
    ("two", "free_plus"),
    ("line-hard", "line-base"),
    ("line-hard-recover", "line-hard-repeat"),
    ("line-hard-transfer", "line-hard-repeat"),
    ("swap-hard", "free"),
    ("swap-hard-recover", "swap-hard-repeat"),
    ("swap-hard-transfer", "swap-hard-repeat"),
    ("ink-mine", "free"),
    ("edges-mine", "edges-held"),
    ("ink-plus", "ink-context"),
    ("ink-robust", "ink-plus"),
    ("edges-robust", "edges-plus"),
    ("ink-blend", "free"),
    ("edges-blend", "edges-held"),
    ("ink-verified-hard-recover", "ink-verified-hard-repeat"),
    ("ink-verified-hard-transfer", "ink-verified-hard-repeat"),
    ("edges-verified-hard-recover", "edges-verified-hard-repeat"),
    ("edges-verified-hard-transfer", "edges-verified-hard-repeat"),
]


def intervals():
    check()
    scores = read(BASE / "test.json")
    draws = np.random.default_rng(42).integers(0, 120, (2000, 120))
    boots = {}
    for name in dict.fromkeys(t for pair in PAIRS for t in pair):
        r = read(BASE / f"test-{name}-rows.json")
        assert [v["key"] for v in r] == keys("test") and report(r) == scores[name]
        boots[name] = bootstrap(r, draws)
        print("resampled", name, flush=True)
    results = {}
    for left, right in PAIRS:
        d = boots[left] - boots[right]
        m = scores[left]["mAP50"] - scores[right]["mAP50"]
        entry = {"delta": m}
        for tag, arr in zip([*KINDS, "mAP50"], [*d, d.mean(0)], strict=True):
            entry[tag] = np.percentile(arr, [2.5, 97.5]).tolist()
        results[left + " vs " + right] = entry
    save(BASE / "intervals.json", results)


def table():
    cfg = check()
    scores = {s: read(BASE / f"{s}.json") for s in ["full", "val", "test"]}
    with (BASE / "metrics.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "name",
                "train",
                "val",
                "test",
                "gap",
                "question",
                "instruction",
                "response_slot",
                "Q_TP",
                "Q_FP",
                "Q_precision",
                "Q_recall",
                "Q_precision_at_R65",
                "Q_fragment",
                "Q_duplicate",
                "Q_reverse_TP",
                "Q_threshold",
                "question_branch",
                "instruction_branch",
                "slot_branch",
            ]
        )
        for n, v in cfg.items():
            a, b, c = [r[n]["mAP50"] for r in scores.values()]
            te = scores["test"][n]
            q = te["question"]
            cnt = te["counts"]
            writer.writerow(
                [
                    n,
                    a,
                    b,
                    c,
                    a - c,
                    *te["AP50"].values(),
                    q["correct"],
                    q["predicted"] - q["correct"],
                    q["precision"],
                    q["recall"],
                    te["precision_at_0.65"],
                    cnt.get("fragment", 0),
                    cnt.get("duplicate", 0),
                    cnt.get("question_origin_4", 0),
                    v["threshold"][0],
                    *v["branches"],
                ]
            )
            for s, r in scores.items():
                rows = read(BASE / f"{s}-{n}-rows.json")
                assert [e["key"] for e in rows] == keys(s)
                assert report(rows) == r[n]
    print("Verified", len(cfg), "policies on all three splits")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=["intervals", "table"])
    if arg.parse_args().action == "table":
        table()
    else:
        intervals()
