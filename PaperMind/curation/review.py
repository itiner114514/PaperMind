"""A second, strictly development-only label revision for non-informative artwork."""

import argparse
import csv
from pathlib import Path

import torch

from papermind.document import sha
from scripts.math_split import keys, read
from stage2.evaluate import save
from unify import BASE, train

WORK = BASE.parent / "curation"
# Manual training-page review. Keep all source relations. Decoration supplies no information needed to answer.
DECORATIVE = {
    "051": ["S003-Q001", "S003-Q002"],
    "072": ["S001-Q004"],
    "077": [f"S004-Q{i:03}" for i in range(1, 7)],
    "100": ["S001-Q002"],
    "122": ["S001-Q001", "S003-Q002"],
    "1290": ["S005-Q001"],
    "1313": ["S004-Q001"],
    "1925": [f"S005-Q{i:03}" for i in range(1, 9)],
}


def build():
    WORK.mkdir(exist_ok=True, mode=0o700)
    original = read(BASE / "train.json")
    assert original["version"] == "print-v1"
    fixed = []
    for p in original["rows"][:336]:
        if p["id"] not in DECORATIVE:
            continue
        assert p["id"] in keys("full")
        for item in p["items"]:
            if item["id"] not in DECORATIVE[p["id"]]:
                continue
            assert item["c"] == 0 and "include_graphic" in item["actions"]
            assert not set(item["actions"]) & {"printed_review", "remove_work"}
            fixed.append([p["id"], item["id"], item["box"], item["original"]])
            item["box"] = item["original"]
            item["actions"] = ["retain_text_exclude_decoration"]
            for g in item["graphics"]:
                g["included"] = False
                g["role"] = "decoration"
    assert len(fixed) == sum(map(len, DECORATIVE.values()))
    with (WORK / "decoration.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page", "item", "v1", "v2"])
        w.writerows(fixed)
    from collections import Counter

    original["version"] = "print-v2"
    original["counts"] = dict(
        Counter(
            v for r in original["rows"][:336] for i in r["items"] for v in i["actions"]
        )
    )
    original["changed"] = sum(
        i["box"] != i["original"] for r in original["rows"][:336] for i in r["items"]
    )
    original["parent"] = sha(BASE / "train.json")
    save(WORK / "train.json", original)
    for name in ["cc-val.json", "reduced"]:
        link = WORK / name
        if not link.exists():
            link.symlink_to(Path("../unify") / name)
        assert link.resolve() == (BASE / name).resolve()
    print(original["counts"], original["changed"], flush=True)


def run(device):
    build()
    # Only the path used in this training process changes. All selection rules, seed and schedules are identical.
    initial = train.BASE
    try:
        train.BASE = WORK
        train.fit("unified", device=device, seed=42)
    finally:
        train.BASE = initial
    a = read(BASE / "unified/done.json")
    b = read(WORK / "unified/done.json")
    for key in ["train", "extra", "visits", "projection", "seed", "epochs"]:
        assert a[key] == b[key]
    assert sha(WORK / "train.json") == b["labels"]
    print("Replayed 732 matched steps. No held evaluation.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.device)
