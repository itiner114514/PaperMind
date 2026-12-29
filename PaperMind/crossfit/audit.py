"""Verify fold provenance and recompute all page statistics and paired differences."""

import csv

import numpy as np
import yaml

from crossfit.evaluate import check
from crossfit.folds import EPOCHS, INIT, OUT, SIDE, jobs, plan
from crossfit.runtime import required
from crossfit.sources import FOLD_DIRS, FOLD_PREFIX, MODES, inputs
from generalize.detector import WORK as LAST
from papermind.document import sha
from scripts.math_split import keys, read
from scripts.score_math import aggregate
from stage2.audit import bootstrap
from stage2.evaluate import save
from stage2.train import measure, truth


def folds():
    plan()
    ids = keys("full")
    raw = {}
    for fold in range(3):
        tr, held, seen = jobs(fold)
        assert len(tr) == 224 and set(tr).isdisjoint(held) and set(seen) <= set(tr)
        assert [
            p.split("/")[-1][:-4]
            for p in (OUT / f"train{fold}.txt").read_text().splitlines()
        ] == tr
        for name, stem in FOLD_PREFIX.items():
            root = OUT / f"{stem}{fold}"
            d = read(root / "done.json")
            assert (tr, held, seen) == (d["train"], d["held"], d["seen"])
            if name == "yolo":
                assert d["init"] == sha(INIT) and d["hash"] == sha(
                    root / "weights/best.pt"
                )
                args = yaml.safe_load((root / "args.yaml").read_text())
                assert (
                    args["epochs"] == EPOCHS
                    and args["imgsz"] == SIDE
                    and args["model"] == str(INIT)
                )
                assert (
                    len((root / "results.csv").read_text().splitlines()) == EPOCHS + 1
                )
                assert read(root / "augmentation.json")["inputs"] == EPOCHS * 224
            else:
                assert len(read(root / "history.json")) == d["epochs"]
            for mode, group in [("held", held), ("seen", seen)]:
                for k in group:
                    assert (
                        read(OUT / FOLD_DIRS[name] / mode / f"{k}.json")["fold"] == fold
                    )
    for mode in ("seen", "held"):
        obs = {n: [] for n in FOLD_PREFIX}
        for k in ids:
            pred = inputs(k, mode, FOLD_PREFIX)[0]
            gt = truth(k)
            for n, b in pred.items():
                obs[n].append((b, gt))
        raw[mode] = {n: measure(obs[n]) for n in obs}
        for m in MODES:
            folder = OUT / f"{m}-{mode}"
            cfg = read(folder / "done.json")
            assert (
                cfg["ids"] == ids and cfg["val"] == keys("val") and cfg["epochs"] == 20
            )
            for s in cfg["seeds"]:
                assert len(read(folder / f"net{s}.json")) == 20
    for tag in ["compose", "plain", "dense", "detail"]:
        folder = OUT / tag
        d = read(folder / "done.json")
        assert d["train"] == ids and len(read(folder / "history.json")) == d["epochs"]
    print("Verified 3 x 112 matched held and seen pages per generator", raw, flush=True)
    save(OUT / "fold-quality.json", raw)


def audit():
    specs = check()
    selected = read(OUT / "selection.json")
    scores = {}
    alltest = {}
    for name in ["previous", *specs]:
        results = []
        base = LAST if name == "previous" else OUT
        key = "primary" if name == "previous" else name
        for split in ["full", "val", "test"]:
            stats = read(base / f"{split}.json")[key]
            rows = read(base / f"{split}-{key}-rows.json")
            assert [r["key"] for r in rows] == keys(split)
            for field, v in aggregate(rows).items():
                assert stats[field] == v
            if name != "previous" and split == "val":
                expected = [
                    selected[n][i]["AP50"]
                    for i, n in enumerate(specs[name]["branches"])
                ]
                assert np.allclose(expected, list(stats["AP50"].values()), atol=1e-7)
            if name != "previous" and ("yolo" not in required(specs[name]["branches"])):
                assert not sum(
                    stats["details"].get(kind + "_2", 0)
                    for kind in ["question", "instruction", "response_slot"]
                )
            results.append(stats)
        scores[name] = results
        alltest[name] = rows
    with (OUT / "metrics.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "method",
                "train",
                "val",
                "test",
                "gap",
                "question",
                "instruction",
                "slot",
                "regionF1",
                "questionRecall",
                "correct",
                "pointer",
                "grid",
                "yolo",
                "detail",
                "noYOLOmatch",
            ]
        )
        for n, (a, b, c) in scores.items():
            d = c.get("details", {})
            wr.writerow(
                [
                    n,
                    a["mAP50"],
                    b["mAP50"],
                    c["mAP50"],
                    a["mAP50"] - c["mAP50"],
                    *c["AP50"].values(),
                    c["layout"]["f1"],
                    c["question"]["recall"],
                    c["question"]["correct"],
                    *([d.get(f"question_{i}", 0) for i in range(4)] if d else [""] * 4),
                    d.get("unique", ""),
                ]
            )
    pairs = [(m + "-held", m + "-seen") for m in MODES] + [
        ("pointer", "plain"),
        ("free", "grid"),
        ("detail", "grid"),
        ("light", "previous"),
        ("free_plus", "free"),
        ("ink-held", "independent-held"),
        ("edges-held", "single-held"),
        ("free", "previous"),
        ("one", "previous"),
        ("all", "previous"),
        ("one", "detector-held"),
        ("hybrid-held", "detector-held"),
        ("slot_only", "previous"),
    ]
    rng = np.random.default_rng(42)
    draws = rng.integers(0, 120, (2000, 120))
    samples = {}
    for n in sorted({n for pair in pairs for n in pair}):
        samples[n] = bootstrap(alltest[n], draws)
    intervals = {}
    for a, b in pairs:
        delta = samples[a] - samples[b]
        intervals[a + " vs " + b] = {
            k: np.percentile(d, [2.5, 97.5]).tolist()
            for k, d in zip(
                ["question", "instruction", "slot", "mAP50"],
                [*delta, delta.mean(0)],
                strict=True,
            )
        }
    save(OUT / "intervals.json", intervals)
    print("Confirmed", len(scores), "pipelines", len(pairs), "paired comparisons")


if __name__ == "__main__":
    folds()
    audit()
