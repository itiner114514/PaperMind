"""Source-aware cross-fitted scoring and regression. No decoding time labels."""

import argparse
from functools import lru_cache

import numpy as np
import torch

from crossfit import ink
from crossfit.folds import OUT
from crossfit.sources import CHANNELS, MODES, inputs
from papermind.structure import overlap
from scripts.math_split import keys
from stage2 import refine
from stage2.evaluate import save
from stage2.train import fit, measure, supervision, truth


def merge(pred, mode):
    parts = []
    origins = []
    for name in MODES[mode]:
        a = pred[name]
        # Bound Transformer memory on dense pages, retaining low-scoring alternatives.
        for c, limit in enumerate((55, 25, 70)):
            cutoff = {"grid": 0.055, "pointer": 0.035, "yolo": 0.004}[name]
            p = a[(a[:, 5] == c) & (a[:, 4] >= cutoff)]
            p = p[np.argsort(-p[:, 4], kind="stable")[:limit]]
            parts.append(p)
            origins.extend([CHANNELS.index(name)] * len(p))
    return np.vstack(parts), np.asarray(origins, dtype=int)


def encode(b, origin, lines, w, h, raster=None):
    x = refine.encode(b, lines, w, h)
    iou = overlap(b[:, :4], b[:, :4]) * (b[:, 5, None] == b[None, :, 5])
    np.fill_diagonal(iou, 0)
    dims = np.tile((b[:, 2:4] - b[:, :2]).clip(0.003), 2)
    parts = [x.numpy(), np.eye(3)[origin]]
    for channel in range(3):
        valid = origin == channel
        agreement = iou * valid[None, :]
        confidence = b[:, 4] * valid
        support = agreement * confidence[None, :]
        other = support.argmax(1)
        mx = support.max(1)
        diff = (b[other, :4] - b[:, :4]) / dims
        same = b[:, 5, None] == b[None, :, 5]
        n = ((same * valid) & (b[None, :, 4] > b[:, 4, None])).sum(1)
        parts.extend(
            [
                agreement.max(1),
                mx,
                support.sum(1),
                diff.clip(-2, 2) * mx[:, None],
                np.log1p(n),
            ]
        )
    if raster is not None:
        parts.append(ink.describe(b, raster))
    return torch.tensor(np.column_stack(parts), dtype=torch.float32)


def dataset(mode, split, how):
    records = []
    for k in keys(split):
        pred, text, w, h = inputs(k, how, MODES[mode])
        b, origin = merge(pred, mode)
        g = truth(k)
        if not len(b):
            raise ValueError(f"No proposals {k}")
        records.append(
            (
                encode(
                    b,
                    origin,
                    text,
                    w,
                    h,
                    ink.read(k) if mode in ink.MODES_WITH_INK else None,
                ),
                supervision(b, g),
                b,
                g,
            )
        )
    return records


def train(mode, how):
    folder = OUT / f"{mode}-{how}"
    if (folder / "done.json").exists():
        return
    folder.mkdir(exist_ok=False)
    train = dataset(mode, "full", how)
    dev = dataset(mode, "val", "final")
    summary = {
        "mode": mode,
        "how": how,
        "ids": keys("full"),
        "val": keys("val"),
        "epochs": 20,
        "seeds": [42, 73],
        "proposals": sum(len(row[2]) for row in train),
        "input": measure([(b, g) for _, _, b, g in train]),
    }
    for seed in summary["seeds"]:
        fit(train, dev, seed, folder / f"net{seed}", summary["epochs"])
    save(folder / "done.json", summary)


@lru_cache
def models(mode, how):
    return [refine.load(OUT / f"{mode}-{how}/net{s}.pt") for s in [42, 73]]


def estimate(pred, lines, w, h, mode, how, raster=None):
    b, origin = merge(pred, mode)
    if not len(b):
        return b, origin, np.empty((0, 2)), np.empty((0, 4))
    if mode in ink.MODES_WITH_INK and raster is None:
        raise ValueError("Missing page raster")
    x = encode(b, origin, lines, w, h, raster if mode in ink.MODES_WITH_INK else None)
    quality, deltas = refine.predict(models(mode, how), x)
    return b, origin, quality, deltas


def correct(record, alpha=0.70, beta=0.75, decay=2.5):
    b, origin, q, d = record
    if not len(b):
        return b, origin
    result = refine.adjust(b, q, d, alpha, beta, 0)
    # Greedy duplicate suppression. Only accepted winners suppress their neighbors.
    for c in (0, 1, 2):
        idx = np.flatnonzero(result[:, 5] == c)
        if not len(idx):
            continue
        a = result[idx, :4]
        mat = overlap(a, a)
        scores = result[idx, 4].copy()
        while scores.max(initial=0) > 0.002:
            i = scores.argmax()
            result[idx[i], 4] = scores[i]
            scores[i] = -1
            active = scores >= 0
            scores[active] *= np.exp(-decay * mat[i, active] ** 2)
        still = scores >= 0
        result[idx[still], 4] = scores[still]
    return result, origin


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modes", nargs="+", choices=MODES)
    torch.set_num_threads(2)
    for mode in parser.parse_args().modes:
        for how in ["seen", "held"]:
            train(mode, how)
