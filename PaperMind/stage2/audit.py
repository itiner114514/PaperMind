"""Read-only verification of data and weight pins, plus paired page resampling."""

import json

import numpy as np

from papermind.document import digest, sha
from papermind.structure import KINDS
from scripts.math_split import LOCK, RUN, SRC, keys, read
from scripts.score_math import aggregate
from stage2.cache import WEIGHTS
from stage2.evaluate import POLICY, WORK, check_lock, save


def audit():
    check_lock()
    train = set(keys("full"))
    dev = set(keys("val"))
    test = set(keys("test"))
    assert (len(train), len(dev), len(test)) == (336, 80, 120)
    assert len(train | dev | test) == 536
    for item in read(LOCK)["pages"]:
        k = item["key"]
        if k in train | dev | test:
            assert item["annotation"] == digest(read(SRC / f"{k}.json")["gt"])
            assert item["sha256"] == sha(SRC / f"{k}.jpg")
    for group in ("mixed", "holdout", "in_sample"):
        config = read(WORK / group / "config.json")
        assert config["manifest"] == sha(LOCK)
        assert config["validation"] == keys("val")
        for tag, ids in config["groups"].items():
            expect = train - set(keys("cold")) if tag == "cold" else train
            assert set(ids) == expect and len(set(ids)) == len(ids)
            assert config["weights"][tag] == sha(WEIGHTS[tag])
    for split in ["full", "val", "test"]:
        stats = read(WORK / f"{split}.json")
        for name in read(POLICY):
            rows = read(WORK / f"{split}-{name}-rows.json")
            assert [r["key"] for r in rows] == keys(split)
            for key, v in aggregate(rows).items():
                assert stats[name][key] == v, (split, name, key)
            if name == "control":
                baseline = (
                    read(RUN / "full" / f"{split}.json")["C"]
                    if split != "full"
                    else read(RUN.parent / "diagnosis/train_gap.json")["full-C"][
                        "train"
                    ]
                )
                assert stats[name]["mAP50"] == baseline["mAP50"]
                assert stats[name]["layout"] == baseline["layout"]
        print(split, len(stats), "verified", flush=True)


def bootstrap(rows, draws):
    # Rebuild the global ranking on each bootstrap replicate including repeated pages.
    result = []
    for i, c in enumerate(KINDS):
        gt = np.array([r["counts"][c + "_gt"] for r in rows])
        arrays = [np.asarray(r["ap"][i]).reshape(-1, 2) for r in rows]
        levels = np.linspace(0, 1, 101)

        def score(ids, arrays=arrays, gt=gt, levels=levels):
            pair = np.concatenate([arrays[j] for j in ids])
            if not len(pair) or not gt[ids].sum():
                return 0.0
            tp = pair[np.argsort(-pair[:, 0], kind="stable"), 1].cumsum()
            precision = tp / np.arange(1, len(tp) + 1)
            idx = np.searchsorted(tp / gt[ids].sum(), levels, side="left")
            return np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0][idx].mean()

        result.append([score(row) for row in draws])
    return np.asarray(result)


def intervals():
    draws = np.random.default_rng(42).integers(0, 120, (2000, 120))
    res = {}
    for name in read(POLICY):
        rows = read(WORK / f"test-{name}-rows.json")
        res[name] = bootstrap(rows, draws)
    report = {}
    for name, scores in res.items():
        diff = scores - res["control"]
        report[name] = {
            k: np.percentile(a, [2.5, 97.5]).tolist()
            for k, a in zip([*KINDS, "mAP50"], [*diff, diff.mean(0)], strict=True)
        }
    print(json.dumps(report, indent=2))
    save(WORK / "paired95.json", report)


if __name__ == "__main__":
    audit()
    intervals()
