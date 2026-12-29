"""Lock on the 80 validation pages. No fitting/selection in the held-out stage."""

import sys

import cv2
import numpy as np
import torch

from advance import BASE, LOCK, OUT, ROOT, keys, matched, pipeline, read, save, sha
from advance import evaluate as ev
from papermind.structure import KINDS
from stage2.audit import bootstrap
from unify.runtime import combine

PIN = OUT / "sealed.json"
DETS = ["original", "repeat", "transfer", "pseudo", "half", "average"]


def pickdet():
    scores = {d: read(OUT / d / "dev.json")["cascade"]["mAP50"] for d in DETS}
    best = max(scores, key=scores.get)
    return best if scores[best] - scores["original"] >= 0.0015 else "original"


def hashes():
    paths = [
        LOCK,
        BASE / "sealed.json",
        BASE / "train.json",
        OUT / "pseudo.json",
        OUT / "zh/model.safetensors",
        OUT / "zh/vocab.txt",
    ]
    paths += list((ROOT / "advance").glob("*.py"))
    paths += [pipeline.weight(d) for d in DETS]
    paths += [
        OUT / t / "reader.pt"
        for tags in matched.specifications(matched.SEEDS).values()
        for t in tags
    ]
    paths += [
        ROOT / f"artifacts/{name}/sealed.json" for name in ("hardmine", "crossfit")
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def check():
    pin = read(PIN)
    for f, d in pin["hashes"].items():
        if sha(ROOT / f) != d:
            raise RuntimeError("changed after selection " + f)
    return pin


def mix(base, arms, plan):
    return {
        k: combine([base[k] if a == "v7" else arms[a][k] for a in plan]) for k in base
    }


def prepare():
    if PIN.exists():
        print(check()["spec"])
        return
    det = pickdet()
    print("validation selected detector", det, flush=True)
    if not (OUT / det / "dev-matched-mean.json").exists():
        matched.variants("val", det, True)
    dev = {
        s: read(OUT / det / f"dev-matched-{s}.json") for s in ["mean", *matched.SEEDS]
    }
    base = read(OUT / det / "dev.json")["cascade"]["AP50"]
    plan = []
    for c in KINDS[:2]:
        gain = {a: dev["mean"][a]["AP50"][c] - base[c] for a in matched.ARMS}
        good = [
            a
            for a in gain
            if gain[a] >= 0.0025
            and sum(dev[s][a]["AP50"][c] > base[c] for s in matched.SEEDS) >= 2
        ]
        plan.append(max(good, key=gain.get) if good else "v7")
    plan.append("v7")
    base = ev.unpack(OUT / det / "val-cascade.npz")
    arms = {t: ev.unpack(OUT / det / f"val-matched-{t}.npz") for t in matched.ARMS}
    final = mix(base, arms, plan)
    result, _ = ev.score(final)
    spec = {
        "plan": plan,
        "detector": det,
        "arms": matched.specifications(matched.SEEDS),
        "cut": result["threshold"],
    }
    if det == "original" and plan == ["v7"] * 3:
        spec["cut"] = read(BASE / "sealed.json")["decision"]["cuts"]["primary"]
    ev.pack(OUT / "val-primary.npz", final)
    pin = {
        "spec": spec,
        "validation": result,
        "hashes": hashes(),
        "test_controls": list(
            dict.fromkeys(["original", "repeat", "transfer", "pseudo", det])
        ),
    }
    save(PIN, pin)
    print(spec, flush=True)
    ev.show("selected validation", result)


def run(split):
    pin = check()
    spec = pin["spec"]
    det = spec["detector"]
    tags = (
        pin["test_controls"]
        if split == "test"
        else list(dict.fromkeys(["original", det]))
    )
    results = {}

    def record(name, table, cut):
        r, rows = ev.score(table, cut)
        ev.show(split + " " + name, r)
        save(OUT / f"{split}-{name}-rows.json", rows)
        results[name] = r
        save(OUT / f"{split}-metrics.json", results)

    for d in tags:
        y, v = ev.cascade(split, d)
        dev = read(OUT / d / "dev.json")
        record("raw-" + d, y, dev["raw"]["threshold"])
        cut = (
            dev["cascade"]["threshold"]
            if d != "original"
            else read(BASE / "sealed.json")["decision"]["cuts"]["primary"]
        )
        record(d, v, cut)
        if d == "original":
            assert (
                abs(
                    results[d]["mAP50"]
                    - read(BASE / f"{split}-metrics.json")["primary"]["mAP50"]
                )
                < 1e-9
            )
    needed = matched.ARMS if split != "full" else sorted(set(spec["plan"]) - {"v7"})
    if needed:
        if split == "val":
            arms = {a: ev.unpack(OUT / det / f"val-matched-{a}.npz") for a in needed}
        else:
            from advance.zh import fill

            fill(split)
            arms = matched.variants(split, det, False, needed)
        for name, v in arms.items():
            record(
                "matched-" + name,
                v,
                read(OUT / det / "dev-matched-mean.json")[name]["threshold"],
            )
    else:
        arms = {}
    final = mix(ev.unpack(OUT / det / f"{split}-cascade.npz"), arms, spec["plan"])
    record("primary", final, spec["cut"])
    ev.pack(OUT / f"{split}-primary.npz", final)
    if split == "val":
        assert abs(results["primary"]["mAP50"] - pin["validation"]["mAP50"]) < 1e-9


def intervals():
    check()
    draws = np.random.default_rng(528).integers(0, 120, (2000, 120))

    @__import__("functools").lru_cache
    def estimates(a):
        rows = read(OUT / f"test-{a}-rows.json")
        assert [r["key"] for r in rows] == keys("test")
        return bootstrap(rows, draws)

    out = {}
    det = read(PIN)["spec"]["detector"]
    for a, b in [
        ("primary", "original"),
        ("transfer", "repeat"),
        ("pseudo", "transfer"),
        ("raw-transfer", "raw-repeat"),
        ("raw-pseudo", "raw-transfer"),
        ("matched-pair", "matched-layout"),
        ("matched-zh", "matched-layout"),
        ("matched-both", det),
        ("matched-mix", "matched-both"),
        ("matched-tiny", "matched-mix"),
    ]:
        delta = estimates(a) - estimates(b)
        out[a + " vs " + b] = {
            k: np.percentile(r, [2.5, 97.5]).tolist()
            for k, r in zip([*KINDS, "mAP50"], [*delta, delta.mean(0)], strict=True)
        }
        print(a, b, out[a + " vs " + b]["mAP50"], flush=True)
        save(OUT / "intervals.json", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for task in sys.argv[1:]:
        if task == "seal":
            prepare()
        elif task in ("full", "val", "test"):
            run(task)
        elif task == "intervals":
            intervals()
        else:
            raise ValueError(task)
