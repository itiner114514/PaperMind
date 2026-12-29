"""Preselect models on validation, freeze files and only then expose the two held splits."""

import argparse
import csv

import numpy as np
import torch

from hardmine import BASE as HM
from hardmine.evaluate import check as previous
from papermind.document import sha
from papermind.structure import KINDS
from scripts.math_split import LOCK, ROOT, keys, read
from stage2.evaluate import save
from unify import BASE
from unify.observe import GRAPHS, MODES, TAGS, TUNED, external, scores
from unify.project import PROJECTION
from unify.runtime import schemes

PIN = BASE / "sealed.json"


def verify_runs():
    previous()
    old = keys("full")
    cc = [r["page_id"] for r in read(BASE / "cc-train.json")]
    assert len(set(cc)) == 882 and len(old) == 336
    assert not set(old + cc) & set(keys("val") + keys("test"))
    groups = [
        {r["split_group"] for r in read(BASE / f"cc-{s}.json")}
        for s in ("train", "val", "test")
    ]
    assert list(map(len, groups)) == [318, 5, 4] and len(set.union(*groups)) == 327
    ledger = {}
    for tag in TAGS[1:]:
        log = read(BASE / tag / "done.json")
        history = read(BASE / tag / "history.json")
        assert (
            log["train"] == old
            and log["labels"] == sha(BASE / "train.json")
            and log["model"] == sha(BASE / tag / "best.pt")
        )
        additional = log.get("extra", [])
        if tag in GRAPHS + MODES:
            assert len(additional) == 882
            if tag in ["repeat", "g-repeat"]:
                assert set(additional) <= set(old)
            else:
                assert additional == cc
        if tag in MODES:
            assert log["projection"] == sha(PROJECTION) and set(log["visits"]) == {3}
            assert len(history) == 18 and sum(h["steps"] for h in history) == 732
            assert history[3]["seen"] == 882
        if tag in GRAPHS:
            assert log["steps"] == 1230 and log["epochs"] == [2, 24]
        if tag in TUNED:
            assert log["source"] == sha(BASE / tag.removeprefix("tuned-") / "best.pt")
            assert sum(h["steps"] for h in history) == 672
        if tag == "short":
            assert log["vocab"] == sha(BASE / "short/vocab.json")
        ledger[tag] = [len(old), len(set(additional) & set(cc)), len(history)]
    return ledger


def hashes():
    files = [
        LOCK,
        HM / "sealed.json",
        PROJECTION,
        *sorted((ROOT / "unify").glob("*.py")),
    ]
    files += [
        BASE / k
        for k in [
            "train.json",
            "checks.json",
            "similarity.json",
            "edits.csv",
            "short/vocab.json",
            "cc-train.json",
            "cc-val.json",
            "cc-test.json",
            "validation.json",
        ]
    ]
    for tag in TAGS[1:]:
        files.extend(BASE / tag / n for n in ["done.json", "history.json", "best.pt"])
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def select(validation):
    result = validation["native"]
    specs = {}
    for name, base in [("primary", "assisted"), ("free", "independent")]:
        branches = []
        for kind in KINDS:
            best = max(schemes(base), key=lambda tag: result[tag]["AP50"][kind])
            gain = result[best]["AP50"][kind] - result[base]["AP50"][kind]
            branches.append(best if gain >= 0.0025 else base)
        specs[name] = branches
    cuts = {k: v["threshold"] for k, v in result.items()}
    for name, parts in specs.items():
        cuts[name] = [cuts[tag][i] for i, tag in enumerate(parts)]
    ext = validation["print"]
    return {
        "specs": specs,
        "cuts": cuts,
        "printModel": max(MODES, key=lambda k: ext[k]["question"]),
        "printCuts": {k: v["threshold"] for k, v in ext.items()},
    }


def check():
    pin = read(PIN)
    if (
        hashes() != pin["hashes"]
        or select(read(BASE / "validation.json")) != pin["decision"]
    ):
        raise ValueError("selection or input files changed after validation")
    return pin["decision"]


def seal():
    if PIN.exists():
        return check()
    runs = verify_runs()
    val, _ = scores("val", TAGS)
    validation = {"native": val, "print": external("val")}
    save(BASE / "validation.json", validation)
    decision = select(validation)
    save(
        PIN,
        {
            "decision": decision,
            "runs": runs,
            "hashes": hashes(),
            "size": 1280,
            "tta": False,
        },
    )
    return check()


def score(split):
    d = check()
    result, rows = scores(split, TAGS, d["specs"], d["cuts"])
    save(BASE / f"{split}-metrics.json", result)
    if split == "test":
        save(BASE / "test-print.json", external(split, d["printCuts"]))
    if split != "full":
        for k in [
            "primary",
            "free",
            "assisted",
            "independent",
            "tuned-unified",
            "tuned-repeat",
            "edges-g-repeat",
            "edges-g-transfer",
            "ink-g-repeat",
            "ink-g-transfer",
            "unified",
            "repeat",
            "mix",
            "hierarchy",
            "g-transfer",
            "g-original",
        ]:
            save(BASE / f"{split}-{k}-rows.json", rows[k])


def table():
    sets = {s: read(BASE / f"{s}-metrics.json") for s in ["full", "val", "test"]}
    with (BASE / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "train", "val", "test", *KINDS, "gap"])
        for k, d in sets["test"].items():
            if k.startswith("whole-"):
                continue
            a, b, c = [r[k]["mAP50"] for r in sets.values()]
            writer.writerow([k, a, b, c, *d["AP50"].values(), a - c])


def intervals(n=2000):
    from stage2.audit import bootstrap

    draws = np.random.default_rng(42).integers(0, 120, (n, 120))
    out = {}
    cache = {}
    for a, b in [
        ("primary", "assisted"),
        ("free", "independent"),
        ("tuned-unified", "tuned-repeat"),
        ("edges-g-transfer", "edges-g-repeat"),
        ("ink-g-transfer", "ink-g-repeat"),
        ("unified", "repeat"),
        ("unified", "mix"),
        ("g-transfer", "g-original"),
    ]:
        for tag in [a, b]:
            if tag not in cache:
                cache[tag] = bootstrap(read(BASE / f"test-{tag}-rows.json"), draws)
        z = cache[a] - cache[b]
        out[a + " vs " + b] = {
            k: np.percentile(r, [2.5, 97.5]).tolist()
            for k, r in zip([*KINDS, "mAP50"], [*z, z.mean(0)], strict=True)
        }
        print(a, b, out[a + " vs " + b]["mAP50"], flush=True)
    save(BASE / "intervals.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "actions",
        nargs="+",
        choices=["seal", "val", "full", "test", "table", "intervals", "check"],
    )
    torch.set_num_threads(2)
    for action in p.parse_args().actions:
        if action == "seal":
            d = seal()
            print("selected", d["specs"], d["printModel"])
        elif action == "check":
            print(verify_runs(), check()["specs"])
        elif action == "table":
            table()
        elif action == "intervals":
            intervals()
        else:
            score(action)
