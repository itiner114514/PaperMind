"""Matched presuppression ablations by seed and as a fixed three-seed mean."""

import cv2
import numpy as np
import torch

from advance import OUT, joint, save
from advance.evaluate import cascade, pack, score, show
from advance.regions import load
from crossfit import ink, sources

SEEDS = ["42", "73", "137"]
ARMS = ["layout", "pair", "zh", "both", "mix", "tiny"]


def specifications(seeds, arms=ARMS):
    return {a: [a + "-" + s for s in seeds] for a in arms}


def variants(split, det, per_seed=False, arms=ARMS):
    runs = {"mean": specifications(SEEDS, arms)}
    if per_seed:
        for s in SEEDS:
            runs[s] = specifications([s], arms)
    y, base = cascade(split, det)
    table = {k: {arm: {} for arm in names} for k, names in runs.items()}
    for i, (k, (raw, _)) in enumerate(y.items()):
        ptr = load(k, ["g-transfer"])["g-transfer"][0]
        book = joint.prepare(
            raw,
            ptr,
            *sources.ocr(k),
            ink.read(k),
            np.load(OUT / f"emb/{k}.npy"),
            [0, 1],
        )
        book[2] = (base[k], None)
        assert np.allclose(joint.run(book, ["v7"] * 3, {})[0], base[k][0], atol=1e-5), k
        for r, names in runs.items():
            for tag in names:
                table[r][tag][k] = joint.run(book, [tag, tag, "v7"], names)
        if (i + 1) % 25 == 0:
            print("matched", split, det, i + 1, flush=True)
    for r, names in table.items():
        values = {}
        for name, t in names.items():
            if r == "mean":
                pack(OUT / det / f"{split}-matched-{name}.npz", t)
            if split == "val":
                v, _ = score(t)
                show(det + "-" + r + "-" + name, v)
                values[name] = v
        if split == "val":
            save(OUT / det / f"dev-matched-{r}.json", values)
    return table["mean"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    variants("val", "original", True)
