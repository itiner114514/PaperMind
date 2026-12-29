"""Independent split scoring, grouped selection and sealing of all final policies."""

import argparse

import numpy as np
import torch

from generalize.cache import location, page, weight
from generalize.detector import SIZES, WORK
from generalize.learn import ground
from generalize.runtime import Inference
from papermind.document import sha
from papermind.structure import KINDS
from scripts.math_split import LOCK, ROOT, annotations, keys, read
from scripts.score_math import aggregate, ap50, match, page_score
from stage2.evaluate import check_lock as prior_check
from stage2.evaluate import save
from stage2.train import page as old_page

PIN = WORK / "sealed.json"
METHODS = ("C", "S2", "rank", "graph", "context", "blend", "anchored", "line_graph")
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.46, 0.5, 0.55, 0.60, 0.65)


def policy(tag, method, threshold=None):
    if threshold is None:
        threshold = [0.25] * 3 if method == "C" else [0.46] * 3
    return {"tag": tag, "method": method, "threshold": threshold}


def inputs(tag, k):
    if tag == "previous":
        return old_page(k, "base", 1280)
    return page(tag, k)


def calibration(tag, ids):
    """Pick class-specific display thresholds using validation F1 and a question recall floor."""
    data = {m: np.zeros((len(THRESHOLDS), 3, 3)) for m in METHODS if m != "C"}
    raw = [[] for _ in KINDS]
    count = np.zeros(3, dtype=int)
    for k in ids:
        sample = Inference(tag, *inputs(tag, k))
        g = ground(annotations(k))
        gt = np.bincount(g[:, 4].astype(int), minlength=3)
        count += gt
        source = sample.b
        found = match(source, g)
        for j, v in enumerate(source):
            raw[int(v[5])].append((v[4], int(j in found)))
        for method, records in data.items():
            arr = sample.ranked(method)
            hits = match(arr, g)
            good = np.array([j in hits for j in range(len(arr))], dtype=bool)
            for i, threshold in enumerate(THRESHOLDS):
                mask = arr[:, 4] >= threshold
                records[i, :, 0] += np.bincount(
                    arr[mask & good, 5].astype(int), minlength=3
                )
                records[i, :, 1] += np.bincount(arr[mask, 5].astype(int), minlength=3)
                records[i, :, 2] += gt
    thresholds = {}
    for name, stats in data.items():
        f1 = 2 * stats[:, :, 0] / (stats[:, :, 1] + stats[:, :, 2]).clip(1)
        recall = stats[:, :, 0] / stats[:, :, 2].clip(1)
        if (recall[:, 0] >= 0.70).any():
            f1[recall[:, 0] < 0.70, 0] = -1
        thresholds[name] = [THRESHOLDS[i] for i in f1.argmax(0)]
    raw_ap = [ap50(p, n) for p, n in zip(raw, count, strict=True)]
    save(
        WORK / f"{tag}-calibration.json",
        {
            "grid": THRESHOLDS,
            "selected": thresholds,
            "rawAP": raw_ap,
            "rawMAP": float(np.mean(raw_ap)),
            "counts": {k: v.tolist() for k, v in data.items()},
        },
    )
    return thresholds


def score(split, policies, store=False):
    result = {}
    for tag in dict.fromkeys(c["tag"] for c in policies.values()):
        group = {k: c for k, c in policies.items() if c["tag"] == tag}
        rows = {name: [] for name in group}
        for k in keys(split):
            sample = Inference(tag, *inputs(tag, k))
            gt = annotations(k)
            for name, c in group.items():
                raw, nodes, edges = sample.document(k, c)
                if c["method"] == "C" and tag != "previous":
                    raw = [r for r in read(location(tag, k))["boxes"] if r[5] < 3]
                row = page_score(
                    gt, sample.lines, raw, nodes, edges, sample.w, sample.h
                )
                rows[name].append({"key": k, **row})
        for name, observations in rows.items():
            stats = aggregate(observations)
            result[name] = stats
            print(
                split,
                name,
                *(
                    round(v * 100, 2)
                    for v in [
                        stats["mAP50"],
                        *stats["AP50"].values(),
                        stats["question"]["recall"],
                        stats["layout"]["f1"],
                        stats["attach"]["f1"],
                        stats["plainRecall"],
                    ]
                ),
                flush=True,
            )
            if store:
                save(WORK / f"{split}-{name}-rows.json", observations)
    return result


def dev(tag):
    thresholds = calibration(tag, keys("val"))
    policies = {
        method: policy(tag, method, thresholds.get(method)) for method in METHODS
    }
    policies["old_head"] = policy(tag, "S2")
    policies["fixed_graph"] = policy(tag, "graph")
    results = score("val", policies)
    save(WORK / f"{tag}-dev.json", {"policies": policies, "results": results})


def select():
    trials = {tag: read(WORK / f"{tag}-dev.json") for tag in SIZES}
    # Scores from the same fixed method are comparable across all three training arms.
    configs = {}
    options = []
    for tag, t in trials.items():
        for m in ["C", "old_head", "fixed_graph"]:
            configs[f"{tag}-{m}"] = t["policies"][m]
        for m in METHODS:
            a = t["results"][m]
            if a["question"]["recall"] >= 0.68 and a["layout"]["f1"] >= 0.71:
                options.append((a["mAP50"], a["layout"]["f1"], tag, m))
    if not options:
        raise ValueError("No configuration meets validation guardrails")
    _, _, tag, m = max(options)
    configs["primary"] = trials[tag]["policies"][m]
    return configs


def manifest(policies):
    prior_check()
    files = [
        *sorted((ROOT / "generalize").glob("*.py")),
        WORK / "training/inputs.json",
        WORK / "anchors.pt",
        LOCK,
        ROOT / "artifacts/stage2/sealed.json",
    ]
    for name in SIZES:
        files.extend(
            [
                weight(name),
                WORK / name / "done.json",
                *([WORK / name / "results.csv"] if name != "average" else []),
                WORK / f"{name}-dev.json",
                WORK / f"{name}-calibration.json",
                WORK / f"graph-{name}/net42.pt",
                WORK / f"graph-{name}/config.json",
            ]
        )
    files.append(WORK / "aug/augmentation.json")
    return {
        "policies": policies,
        "hashes": {str(f.relative_to(ROOT)): sha(f) for f in files},
    }


def check():
    saved = read(PIN)
    if saved != manifest(saved["policies"]):
        raise ValueError("Sealed experiment changed")
    return saved["policies"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["dev", "lock", "val", "full", "test"])
    p.add_argument("--tag", choices=[*SIZES, "previous"])
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == "dev":
        dev(args.tag)
    elif args.command == "lock":
        if PIN.exists():
            raise FileExistsError(PIN)
        policies = select()
        save(PIN, manifest(policies))
        print("frozen", policies["primary"], sha(PIN))
    else:
        configs = check()
        dest = WORK / f"{args.command}.json"
        if dest.exists():
            raise FileExistsError(dest)
        result = score(args.command, configs, True)
        check()
        save(dest, result)
