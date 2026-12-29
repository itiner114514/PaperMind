"""Generate matched validation controls before selecting a final run. AP uses full lists."""

import sys
from functools import lru_cache

import cv2
import numpy as np
import torch

from advance import BASE, OUT, keys, read, reader, regions, save, sha
from advance import pipeline as pipe
from crossfit import sources
from hardmine.evaluate import report, row
from stage2.replay import prefetch
from stage2.train import truth
from unify.runtime import fuse


@lru_cache
def base(k):
    return regions.old(k)


def pack(path, table):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **{k: np.c_[a, s] for k, (a, s) in table.items()})
    path.with_suffix(".tmp").replace(path)


def unpack(path):
    with np.load(path) as z:
        return {k: (arr[:, :6], arr[:, 6].astype(int)) for k, arr in z.items()}


def score(table, cut=None):
    rows = [row(k, v, s, truth(k), cut) for k, (v, s) in table.items()]
    return report(rows, cut is None), rows


def show(name, r):
    print(
        name,
        *[round(x * 100, 3) for x in (r["mAP50"], *r["AP50"].values())],
        flush=True,
    )


def guard(split):
    if split == "test":
        from advance.final import check

        check()


def det_cache(split, det, device="mps"):
    guard(split)
    path = OUT / det / f"{split}-det.npz"
    ck = sha(pipe.weight(det))
    if path.exists():
        assert ck == read(path.with_suffix(".json"))["hash"]
        return unpack(path)
    if det == "original":
        a = {k: sources.inputs(k, "final", ["yolo"])[0]["yolo"] for k in keys(split)}
    else:
        from ultralytics import YOLO

        net = YOLO(pipe.weight(det))
        a = {}
        for k, im in prefetch(keys(split)):
            a[k] = pipe.detect(net, [im], device)[0]
    table = {k: (b, np.full(len(b), 2, int)) for k, b in a.items()}
    pack(path, table)
    save(path.with_suffix(".json"), {"hash": ck})
    return table


def cascade(split, det, device="mps"):
    y = det_cache(split, det, device)
    path = OUT / det / f"{split}-cascade.npz"
    if path.exists():
        return y, unpack(path)
    out = {
        k: base(k) if det == "original" else pipe.cached_heads(k, b)
        for k, (b, _) in y.items()
    }
    pack(path, out)
    return y, out


def heads(split, det, arms, device="mps"):
    y, left = cascade(split, det, device)
    samples = [regions.fetch(k, False, y[k][0]) for k in keys(split)]
    result = {}
    for name, tags in arms.items():
        models = pipe.models(tuple(tags))
        # Use the same per-page computation for development, test and live inference.
        preds = {s.key: reader.apply(models, [s])[0] for s in samples if s is not None}
        result[name] = {
            k: fuse(left[k], preds[k], 0.45) if k in preds else left[k] for k in left
        }
    return result


def ablate(det, seeds):
    tags = {a: [a + "-" + s for s in seeds] for a in ["layout", "pair", "zh", "both"]}
    vals = {}
    for name, t in heads("val", det, tags).items():
        r, _ = score(t)
        vals[name] = r
        show(det + "+" + name, r)
    save(OUT / det / ("dev-ablations-" + "-".join(seeds) + ".json"), vals)


def dev(det):
    raw, primary = cascade("val", det)
    summary = {}
    for kind, t in [("raw", raw), ("cascade", primary)]:
        r, _ = score(t)
        summary[kind] = r
        show(det + "-" + kind, r)
    if det == "original":
        assert (
            abs(
                summary["cascade"]["mAP50"]
                - read(BASE / "val-metrics.json")["primary"]["mAP50"]
            )
            < 1e-10
        )
        for k in keys("val")[:4]:
            ref = base(k)[0]
            z = pipe.cached_heads(k, raw[k][0])[0]
            assert np.allclose(ref, z, atol=1e-5), k
    save(OUT / det / "dev.json", summary)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1] == "reader":
        ablate(sys.argv[2], sys.argv[3:])
    else:
        for d in sys.argv[1:]:
            dev(d)
