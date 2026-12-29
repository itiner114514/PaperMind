"""Dev selection and sealed evaluation using the inherited PaperMind metrics."""

import argparse
import json
from pathlib import Path

import torch

from papermind.document import digest, sha
from scripts.compare import confidence, files
from scripts.math_split import LOCK, ROOT, RUN, annotations, keys, read
from scripts.score_math import aggregate, page_score
from stage2.cache import WEIGHTS, WORK, folder
from stage2.runtime import analyze, assemble, networks, structure
from stage2.train import page

PIN = WORK / "sealed.json"
POLICY = WORK / "policy.json"


def manifest():
    policy = read(POLICY)
    assert not set(keys("full")).intersection(keys("val") + keys("test"))
    old = read(RUN / "lock.json")
    assert old["manifest"] == sha(LOCK)
    assert old["models"]["full"] == {k: sha(v) for k, v in files("full").items()}
    assert all(sha(ROOT / p) == h for p, h in old["code"].items())
    resources = {v.split(":")[0] for cfg in policy.values() for v in cfg["views"]}
    paths = [*files("full").values(), *[WEIGHTS[tag] for tag in resources]]
    paths.extend(WORK / n for cfg in policy.values() for n in cfg["networks"])
    paths.extend(sorted((ROOT / "stage2").glob("*.py")))
    return {
        "policy": policy,
        "comparison": sha(RUN / "lock.json"),
        "manifest": sha(LOCK),
        "hashes": {str(p.relative_to(ROOT)): sha(p) for p in paths},
    }


def check_lock():
    if read(PIN) != manifest():
        raise ValueError("Experiment changed after selection")


def save(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(file)


def run(split, configs, save_rows=True):
    net = structure(WORK)
    models = {}
    for c in configs.values():
        names = tuple(c["networks"])
        if names not in models:
            models[names] = networks(WORK, c)
    rows = {name: [] for name in configs}
    for k in keys(split):
        cache = {}
        branches = {}
        for name, c in configs.items():
            selected = {}
            names = tuple(c["networks"])
            for v in c["views"]:
                if v not in cache:
                    tag, size = v.split(":")
                    cache[v] = page(k, tag, int(size))
                b, lines, w, h = cache[v]
                if (v, names) not in branches:
                    branches[v, names] = analyze(models[names], b, lines, w, h)
                selected[v] = branches[v, names]
            raw, nodes, edges = assemble(k, selected, lines, w, h, net, c)
            if not names and len(c["views"]) == 1:
                # The old AP protocol includes even degenerate raw outputs in the ranked list.
                tag, size = c["views"][0].split(":")
                raw = read(folder(tag, int(size)) / f"{k}.json")["boxes"]
            rows[name].append(
                dict(
                    key=k, **page_score(annotations(k), lines, raw, nodes, edges, w, h)
                )
            )
    summaries = {}
    prior = read(RUN / "full" / f"{split}-rows.json")[1] if split != "full" else None
    for name, values in rows.items():
        stats = aggregate(values)
        if prior:
            assert [r["key"] for r in prior] == [r["key"] for r in values]
            stats["paired95"] = confidence([prior, values])
        summaries[name] = stats
        print(
            split,
            name,
            *(
                round(x * 100, 2)
                for x in (
                    stats["mAP50"],
                    *stats["AP50"].values(),
                    stats["layout"]["f1"],
                    stats["attach"]["f1"],
                    stats["plainRecall"],
                )
            ),
            flush=True,
        )
        if save_rows:
            save(WORK / f"{split}-{name}-rows.json", values)
    return summaries


def config(views, nets, alpha=0.5, offset=(1.0, 1.0, 0.0), decay=1.0, threshold=0.25):
    return {
        "views": views,
        "networks": nets,
        "correction": {"mix": [alpha] * 3, "offset": list(offset), "decay": decay},
        "threshold": threshold,
        "settings": read(ROOT / "configs/comparison.json")["full"]["settings"],
    }


def dev(spec):
    configs = read(spec)
    stats = run("val", configs, False)
    save(WORK / (spec.stem + "-scores.json"), {"configs": configs, "metrics": stats})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["dev", "freeze", "val", "test", "full"])
    p.add_argument("--spec", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.command == "dev":
        dev(args.spec)
    elif args.command == "freeze":
        info = manifest()
        with PIN.open("x") as f:
            json.dump(info, f, indent=2)
        print("Frozen", digest(info))
    else:
        check_lock()
        policies = read(POLICY)
        target = WORK / f"{args.command}.json"
        if target.exists():
            raise FileExistsError(target)
        scores = run(args.command, policies)
        check_lock()
        save(target, scores)
