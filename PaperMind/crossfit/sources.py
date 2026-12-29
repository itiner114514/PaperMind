"""Read predictions by provenance. Keep the two non-YOLO generators self-contained."""

import argparse
from functools import lru_cache

import numpy as np
import torch

from crossfit import dense, lines
from crossfit.folds import OUT
from generalize.cache import fingerprint, location
from papermind.document import sha
from scripts.math_split import ROOT, keys, read
from stage2.evaluate import save
from stage2.refine import candidates

CHANNELS = ("pointer", "grid", "yolo")
MODES = {
    "independent": ("pointer", "grid"),
    "detector": ("yolo",),
    "single": ("pointer", "yolo"),
    "hybrid": CHANNELS,
    "ink": ("pointer", "grid"),
    "edges": ("pointer", "yolo"),
}
FOLD_DIRS = {"pointer": "pointers", "grid": "dense_boxes", "yolo": "boxes"}
FOLD_PREFIX = {"pointer": "ptr", "grid": "dense", "yolo": "yolo"}
MODEL_NAMES = {
    "detail": "detail",
    "pointer": "compose",
    "grid": "dense",
    "plain": "plain",
}


@lru_cache
def model_hash(name):
    return sha(OUT / name / "best.pt")


@lru_cache
def head_hash():
    return sha(ROOT / "models/PP-OCRv5_mobile_rec_pretrained.pdparams")


def ocr(k):
    d = read(OUT / f"lines/{k}.json")
    assert d["head"] == head_hash()
    return d["lines"], d["width"], d["height"]


def predictions(name, split):
    if split == "test":
        from crossfit.evaluate import check

        check()
    folder = OUT / "pred" / name
    folder.mkdir(exist_ok=True, parents=True)
    tag = MODEL_NAMES[name]
    fp = model_hash(tag)
    net = dense.load() if name == "grid" else lines.load(tag)
    ids = keys("full") + keys("val") if split == "dev" else keys("test")
    for k in ids:
        path = folder / f"{k}.json"
        if path.exists():
            assert read(path)["hash"] == fp
            continue
        if name == "grid":
            b = dense.infer(net, [dense.read_input(k)])[0]
        else:
            page = lines.encode(*ocr(k))
            b = lines.predict(net, [page])[0] if page else np.empty((0, 6))
        save(path, {"hash": fp, "boxes": b.tolist()})
    print(name, split, len(ids), flush=True)


@lru_cache
def run(name, fold):
    return read(OUT / f"{FOLD_PREFIX[name]}{fold}/done.json")


def source(name, mode, k, w, h):
    if mode in ("held", "seen"):
        d = read(OUT / FOLD_DIRS[name] / mode / f"{k}.json")
        cfg = run(name, d["fold"])
        assert k in cfg[mode] and (k in cfg["train"]) == (mode == "seen")
        if name == "yolo":
            assert d["hash"] == cfg["hash"]
    elif mode == "final":
        if name == "yolo":
            d = read(location("average", k))
            assert d["hash"] == fingerprint("average") and d["size"] == 1280
        else:
            d = read(OUT / "pred" / name / f"{k}.json")
            assert d["hash"] == model_hash(MODEL_NAMES[name])
    else:
        raise ValueError(mode)
    if name == "yolo":
        assert (w, h) == (d["width"], d["height"])
        return candidates([v for v in d["boxes"] if v[5] < 3], w, h)
    return np.array(d["boxes"], float).reshape(-1, 6)


def inputs(k, mode, names):
    text, w, h = ocr(k)
    return {n: source(n, mode, k, w, h) for n in names}, text, w, h


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("names", nargs="+", choices=["plain", "pointer", "grid"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name in args.names:
        predictions(name, args.split)
