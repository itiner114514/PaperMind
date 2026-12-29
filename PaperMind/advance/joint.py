"""Fuse class-specific scores on the SAME boxes before coordinate updates and duplicate suppression."""

import cv2
import numpy as np
import torch

from advance import OUT, reader, regions, save
from advance.pipeline import models
from crossfit import ink, rank, sources
from hardmine.runtime import Page
from unify.observe import load
from unify.runtime import combine


def prepare(yolo, pointer, text, w, h, raster, emb, classes):
    page = Page({"yolo": yolo}, text, w, h, raster)
    book = {}
    for c in classes:
        p = (
            pointer
            if c == 0
            else page.generated("hard-transfer" if c == 1 else "hard-recover")
        )
        other = Page({"yolo": yolo, "pointer": p}, text, w, h, raster)
        orig = other.get("edges:blend")
        if c == 2:
            book[c] = (orig, None)
            continue
        a, s, *_ = other.features["edges-plus"]
        q, d = other.features["edges", "joint"]
        sample = regions.features("live", other.pred, text, w, h, raster, emb)
        if sample is None:
            book[c] = (orig, None)
            continue
        assert np.array_equal(a[: len(sample.b)], sample.b)
        book[c] = (orig, (a, s, q, d, sample, w, h))
    return book


@torch.inference_mode()
def evaluate(entry, tags):
    orig, aux = entry
    if aux is None or not tags:
        return orig
    a, s, q, d, sample, w, h = aux
    inp = reader.batch([sample])
    out = [net(*inp) for net in models(tuple(tags))]
    score = torch.stack([o[0][0].sigmoid() for o in out]).mean(0).numpy()
    delta = torch.stack([o[1][0] for o in out]).mean(0).numpy()
    qq, dd = q.copy(), d.copy()
    n = len(sample.b)
    qq[:n] = 0.60 * q[:n] + 0.40 * score
    dd[:n] = 0.60 * d[:n] + 0.40 * delta
    b, v = rank.correct((a, s, qq, dd), 0.84, 0.75, 3)
    keep = ((b[:, 2] - b[:, 0]) * w >= 1) & ((b[:, 3] - b[:, 1]) * h >= 1)
    return b[keep], v[keep]


def run(book, plan, arms):
    return combine([evaluate(book[c], arms.get(tag, [])) for c, tag in enumerate(plan)])


def assess(split, det, arms):
    from advance.evaluate import cascade

    y, base = cascade(split, det)
    out = {a: {} for a in arms}
    for k, (raw, _) in y.items():
        ptr = load(k, ["g-transfer"])["g-transfer"][0]
        book = prepare(
            raw,
            ptr,
            *sources.ocr(k),
            ink.read(k),
            np.load(OUT / f"emb/{k}.npy"),
            [0, 1],
        )
        book[2] = (base[k], None)
        assert np.allclose(run(book, ["v7"] * 3, {})[0], base[k][0], atol=1e-5), k
        for tag in arms:
            out[tag][k] = run(book, [tag, tag, "v7"], arms)
    return out


def ablate(det, seeds):
    from advance.evaluate import pack, score, show

    tags = {a: [a + "-" + s for s in seeds] for a in ["layout", "pair", "zh", "both"]}
    vals = {}
    name = "-".join(seeds)
    for arm, v in assess("val", det, tags).items():
        r, _ = score(v)
        show(det + "-joint-" + arm, r)
        vals[arm] = r
        pack(OUT / det / f"val-joint-{arm}-{name}.npz", v)
    save(OUT / det / f"dev-joint-{name}.json", vals)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ablate(sys.argv[1], sys.argv[2:])
