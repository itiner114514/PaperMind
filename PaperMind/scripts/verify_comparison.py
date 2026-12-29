"""Recompute the aggregate table from per-page observations and audit split/weight pins."""

import csv
from collections import Counter

from papermind.document import digest, sha
from scripts.math_split import LOCK, ROOT, RUN, SRC, keys, read
from scripts.score_math import aggregate


def verify():
    lock = read(RUN / "lock.json")
    assert lock["manifest"] == sha(LOCK)
    for name, value in lock["code"].items():
        assert value == sha(ROOT / name), name
    assert lock["policy"] == read(ROOT / "configs/comparison.json")
    rows = read(LOCK)["pages"]
    for page in rows:
        k = page["key"]
        assert digest(read(SRC / f"{k}.json")["gt"]) == page["annotation"]
    labels = read(RUN / "rec/labels.json")
    assert {r["page"] for r in labels if r["split"] == "train"} <= set(keys("full"))
    assert {r["page"] for r in labels if r["split"] == "val"} <= set(keys("val"))
    assert read(RUN / "rec/history.json")["annotationHash"] == sha(
        RUN / "rec/labels.json"
    )
    from scripts.compare import files

    table = []
    for budget in ["cold", "full"]:
        assert lock["models"][budget] == {
            label: sha(p) for label, p in files(budget).items()
        }
        stats = read(RUN / budget / "training.json")
        assert stats["trainIds"] == keys(budget)
        assert set(stats["valIds"]) <= set(keys("val"))
        for split in ["val", "test"]:
            report = read(RUN / budget / f"{split}.json")
            observed = read(RUN / budget / f"{split}-rows.json")
            assert report["settings"] == lock["policy"][budget]
            for i, method in enumerate(["V1", "C"]):
                assert [r["key"] for r in observed[i]] == keys(split)
                summary = report[method]
                for k, v in aggregate(observed[i]).items():
                    assert v == summary[k], (budget, split, method, k)
                table.append(
                    {
                        "split": split,
                        "budget": budget,
                        "method": method,
                        "mAP50": summary["mAP50"],
                        "layoutF1": summary["layout"]["f1"],
                        "attachF1": summary["attach"]["f1"],
                        "acceptedCorrect": summary["attach"]["correct"],
                        "singleOCR": summary["singleOCR"],
                        "plainRecall": summary["plainRecall"],
                        "exact": summary["counts"]["exact"],
                        "plain": summary["counts"]["plain"],
                        "modelBytes": summary["modelBytes"],
                        "fusionMedianMS": summary["fusionMsP50P95"][0],
                    }
                )
            assert report["V1"]["singleOCR"] == report["C"]["singleOCR"]
    with (RUN / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print("verified", digest(lock), len(table), "rows")
    print(Counter(r["split"] for r in rows))


if __name__ == "__main__":
    verify()
