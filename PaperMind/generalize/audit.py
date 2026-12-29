"""Verify immutable page splits, comparable budgets and per-page scoring before reporting."""

import csv

import numpy as np
import yaml

from generalize.cache import fingerprint, location
from generalize.detector import DATA, SIZES, WORK
from generalize.evaluate import check, select
from papermind.document import sha
from scripts.math_split import LOCK, ROOT, keys, read
from scripts.score_math import aggregate
from stage2.audit import bootstrap
from stage2.evaluate import save


def verify():
    policies = check()
    assert select() == policies
    old = ROOT / "artifacts/stage2"
    meta = read(DATA / "inputs.json")
    assert meta["manifest"] == sha(LOCK)
    assert set(keys("full")).isdisjoint(keys("val") + keys("test"))
    plan = read(LOCK)["pages"]
    groups = [
        {r["group"] for r in plan if r["split"] == s} for s in ("full", "val", "test")
    ]
    assert sum(map(len, groups)) == len(set.union(*groups))
    settings = []
    for tag, size in SIZES.items():
        folder = WORK / tag
        if tag == "average":
            parents = read(folder / "done.json")["parents"]
            assert parents == {n: fingerprint(n) for n in ["high", "aug"]}
        else:
            args = yaml.safe_load((folder / "args.yaml").read_text())
            assert args["imgsz"] == size and args["epochs"] == 24 and args["nbs"] == 8
            assert read(folder / "done.json")["init"] == meta["init"]
            settings.append(
                {
                    k: v
                    for k, v in args.items()
                    if k not in ("imgsz", "save_dir", "name")
                }
            )
            with (folder / "results.csv").open() as f:
                curve = list(csv.DictReader(f))
            assert len(curve) == 24
            for row in curve:
                mean = np.mean(
                    [
                        float(row["ap50/" + name])
                        for name in ("question", "instruction", "response_slot")
                    ]
                )
                assert abs(mean - float(row["ap50/primary"])) < 0.00001
            print(
                tag,
                "best primary AP",
                max((float(row["ap50/primary"]), row["epoch"]) for row in curve),
            )
        train = read(WORK / f"graph-{tag}/config.json")
        assert train["full"] == keys("full")
        assert set(train["holdout"]) == set(keys("full")) - set(keys("cold"))
        assert train["dev"] == keys("val")
        assert len(read(WORK / f"graph-{tag}/net42.json")) == 18
        for split in ["full", "val", "test"]:
            for k in keys(split):
                rec = read(location(tag, k))
                assert rec["hash"] == fingerprint(tag) and rec["size"] == size
    assert settings[0] == settings[1] == settings[2]
    aug = read(WORK / "aug/augmentation.json")
    assert aug["inputs"] == 336 * 24 and min(aug.values()) > 0
    assert len(read(WORK / "anchors.json")) == 36
    with (WORK / "metrics.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "method",
                "side",
                "train_mAP50",
                "val_mAP50",
                "test_mAP50",
                "gap",
                "question",
                "instruction",
                "slot",
                "regionF1",
                "questionRecall",
                "attachF1",
                "plainRecall",
                "exact",
                "plain",
            ]
        )
        for name in ("prior-single", *policies):
            results = []
            for split in ("full", "val", "test"):
                basis = old if name == "prior-single" else WORK
                key = "single" if name == "prior-single" else name
                stats = read(basis / f"{split}.json")[key]
                rows = read(basis / f"{split}-{key}-rows.json")
                assert [r["key"] for r in rows] == keys(split)
                for k, v in aggregate(rows).items():
                    assert stats[k] == v, (split, name, k)
                results.append(stats)
            size = 896 if name == "prior-single" else SIZES[policies[name]["tag"]]
            t = results[2]
            out.writerow(
                [
                    name,
                    size,
                    *[r["mAP50"] for r in results],
                    results[0]["mAP50"] - t["mAP50"],
                    *t["AP50"].values(),
                    t["layout"]["f1"],
                    t["question"]["recall"],
                    t["attach"]["f1"],
                    t["plainRecall"],
                    t["counts"]["exact"],
                    t["counts"]["plain"],
                ]
            )
            print("Verified", name, flush=True)
    expected = read(WORK / (policies["primary"]["tag"] + "-dev.json"))["results"][
        policies["primary"]["method"]
    ]
    assert expected == read(WORK / "val.json")["primary"]


def ci():
    paired = {}
    prior = ROOT / "artifacts/stage2/test-single-rows.json"
    draws = np.random.default_rng(42).integers(0, 120, (2000, 120))
    results = {}
    for name in [
        "prior-single",
        "primary",
        "high-C",
        "standard-C",
        "aug-C",
        "high-fixed_graph",
        "standard-fixed_graph",
        "aug-fixed_graph",
        "high-old_head",
        "standard-old_head",
        "aug-old_head",
        "average-C",
        "average-old_head",
        "average-fixed_graph",
    ]:
        rows = read(
            prior if name == "prior-single" else WORK / f"test-{name}-rows.json"
        )
        results[name] = bootstrap(rows, draws)
        print("Resampled", name, flush=True)
    tag = check()["primary"]["tag"]
    pairs = [
        ("primary", "prior-single"),
        ("primary", tag + "-old_head"),
        ("primary", tag + "-fixed_graph"),
    ]
    for method in ("C", "fixed_graph", "old_head"):
        pairs.extend(
            [
                ("high-" + method, "standard-" + method),
                ("aug-" + method, "high-" + method),
                ("average-" + method, "high-" + method),
                ("average-" + method, "aug-" + method),
            ]
        )
    for tag in SIZES:
        pairs.append((tag + "-fixed_graph", tag + "-old_head"))
    for a, b in pairs:
        diff = results[a] - results[b]
        paired[a + " vs " + b] = {
            k: np.percentile(x, [2.5, 97.5]).tolist()
            for k, x in zip(
                ["question", "instruction", "slot", "mAP50"],
                [*diff, diff.mean(0)],
                strict=True,
            )
        }
    save(WORK / "intervals.json", paired)


if __name__ == "__main__":
    verify()
    ci()
