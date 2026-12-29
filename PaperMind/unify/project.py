"""Shared projection trained on the original 336 training images only."""

import argparse
from functools import lru_cache

import numpy as np
import torch

from papermind.document import sha
from scripts.math_split import ROOT, keys, read
from unify import BASE

C = 128
PROJECTION = BASE / "projection.npy"


def feature(k):
    root = BASE / "visual" if "-" in k else ROOT / "artifacts/crossfit/pyramid"
    return np.load(root / f"{k}.npy")


def learn():
    rng = np.random.default_rng(182)
    samples = (
        np.concatenate(
            [
                feature(k).reshape(512, -1)[:, rng.integers(6400, size=110)]
                for k in keys("full")
            ],
            1,
        ).astype("float32")
        / 24
    )
    cov = (samples @ samples.T) / samples.shape[1]
    eig, vec = np.linalg.eigh(cov)
    o = vec[:, -C:].T
    o *= np.sign(o[np.arange(len(o)), np.abs(o).argmax(1)])[:, None]
    weight = o / np.sqrt(eig[-C:, None].clip(min=0.1))
    np.save(PROJECTION, weight)
    print("explained", float(eig[-C:].sum() / eig.sum()), sha(PROJECTION), flush=True)


@lru_cache
def load():
    return torch.from_numpy(np.load(PROJECTION))


def project(x):
    a = torch.from_numpy(x).reshape(512, -1).float()
    return (load() @ a).round().clamp(-127, 127).to(torch.int8).view(C, 80, 80).numpy()


def build(split):
    if split == "test":
        if not (BASE / "sealed.json").exists():
            raise RuntimeError("unsealed")
        ids = keys("test") + [r["page_id"] for r in read(BASE / "cc-test.json")]
    else:
        ids = (
            keys("full")
            + keys("val")
            + [
                r["page_id"]
                for s in ["train", "val"]
                for r in read(BASE / f"cc-{s}.json")
            ]
        )
    if not PROJECTION.exists():
        learn()
    dest = BASE / "reduced"
    dest.mkdir(exist_ok=True)
    for i, k in enumerate(ids):
        t = dest / f"{k}.npy"
        if t.exists():
            continue
        np.save(t, project(feature(k)))
        if i % 100 == 0:
            print(i, k, flush=True)
    print("reduced", len(ids), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    build(p.parse_args().split)
