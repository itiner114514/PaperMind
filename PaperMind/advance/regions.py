"""Candidate and OCR tensors. No ground truth is read when constructing model inputs."""

from dataclasses import dataclass

import numpy as np
import torch

from advance import OUT, keys
from crossfit import ink, rank, sources
from hardmine.context import categories
from papermind.structure import area, intersection, lexical, line_boxes, overlap
from stage2.train import supervision, truth
from unify.observe import load
from unify.runtime import combine


@dataclass
class Sample:
    key: str
    b: np.ndarray
    origin: np.ndarray
    x: torch.Tensor
    lines: torch.Tensor
    emb: torch.Tensor
    indices: torch.Tensor
    valid: torch.Tensor
    lt: torch.Tensor | None = None
    target: torch.Tensor | None = None
    errors: torch.Tensor | None = None
    pairs: torch.Tensor | None = None
    g: np.ndarray | None = None


def features(key, pred, text, w, h, im, emb):
    b, s = rank.merge(pred, "edges")
    if not len(b):
        return None
    x = rank.encode(b, s, text, w, h, im)
    q = line_boxes(text, w, h)
    if not len(q):
        q = np.array([[0.0, 0.0, 0.001, 0.001]])
        text = [{"text": "", "score": 0.0}]
        emb = np.zeros((1, 512), np.float32)
    assert len(q) == len(emb)
    cw, ch = (q[:, 2:] - q[:, :2]).clip(0.001).T
    med = max(0.004, np.median(ch))
    token = np.stack([lexical(l["text"])[:47] for l in text])
    center = (q[:, :2] + q[:, 2:]) / 2
    conf = np.array([l["score"] for l in text])
    aligned = np.abs(q[:, None, 0] - q[None, :, 0]) < 0.035
    below = center[None, :, 1] - center[:, None, 1]
    dist = np.where(aligned & (below > med * 0.55), below, 2)
    nxt = dist.argmin(1)
    lfeat = np.c_[
        q,
        cw,
        ch,
        ch / med,
        conf,
        token,
        dist.min(1).clip(0, 0.2),
        token[nxt, 1:9] * (dist.min(1) < 0.18)[:, None],
    ]
    cov = intersection(b[:, :4], q) / area(q)[None, :]
    dx = (b[:, 2] - b[:, 0]).clip(0.012)
    dy = (b[:, 3] - b[:, 1]).clip(med)
    dd = np.abs(q[None, :, 0] - b[:, None, 0]) / dx[:, None]
    y = (center[None, :, 1] - b[:, None, 1]) / med
    z = (center[None, :, 1] - b[:, None, 3]) / med
    hor = np.maximum(
        0,
        np.minimum(q[None, :, 2], b[:, None, 2])
        - np.maximum(q[None, :, 0], b[:, None, 0]),
    ) / np.minimum(dx[:, None], cw[None, :])
    inside = cov > 0.42

    # First and last line, preceding and following line within the same column.
    def closest(metric, mask):
        idx = np.where(mask, metric, 1e5).argmin(1)
        return idx, mask.any(1)

    first = closest(dd * 1.8 + np.abs(y), inside)
    last = closest(dd * 0.7 + np.abs(z), inside)
    prev = closest(dd * 2 - y, (hor > 0.45) & (y < 0) & (y > -7))
    after = closest(dd * 2 + z, (hor > 0.45) & (z > 0) & (z < 7))
    idx, v = map(np.column_stack, zip(first, last, prev, after))
    arr = np.arange(len(b))
    # Count plausible starts/continuations and measure external gaps at each edge.
    start = token[:, 1] + token[:, 3]
    extra = np.c_[
        y[arr, idx[:, 0]] * v[:, 0],
        z[arr, idx[:, 1]] * v[:, 1],
        y[arr, idx[:, 2]] * v[:, 2],
        z[arr, idx[:, 3]] * v[:, 3],
        inside @ start,
        (inside * conf) @ token[:, 2],
        (inside * conf) @ token[:, 5],
        (inside * conf * dd).sum(1) / inside.sum(1).clip(1),
        dx / dy,
    ]
    x = torch.cat([x, torch.tensor(extra, dtype=torch.float32)], 1)
    item = Sample(
        key,
        b,
        s,
        x,
        torch.from_numpy(lfeat).float(),
        torch.from_numpy(emb).float(),
        torch.tensor(idx, dtype=torch.long),
        torch.from_numpy(v).float(),
    )
    return item


def training_labels(d, text, w, h, g=None):
    if g is None:
        g = truth(d.key)
    b = d.b
    d.g = g
    d.target = supervision(b, g)
    d.errors = categories(b, g)
    # Enforce the margin only when a genuine counterpart of that very same GT exists.
    io = overlap(b[:, :4], g[:, :4]) * (b[:, 5, None] == g[None, :, 4])
    inter = intersection(b[:, :4], g[:, :4]) * (b[:, 5, None] == g[None, :, 4])
    pairs = []
    for j in np.flatnonzero((d.errors.numpy() == 1) & (b[:, 5] == 0)):
        k = inter[j].argmax()
        good = np.flatnonzero(io[:, k] >= 0.55)
        if len(good):
            pairs.append([int(good[io[good, k].argmax()]), int(j)])
    d.pairs = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
    q = line_boxes(text, w, h)
    t = np.zeros((len(d.lines), 6), "float32")
    cover = intersection(q, g[:, :4]) / area(q)[:, None]
    for j, p in enumerate(g):
        c = int(p[4])
        ix = np.flatnonzero(
            (cover[:, j] > 0.5) & (area(q) < 1.9 * area(p[None, :4])[0])
        )
        if not len(ix):
            continue
        t[ix, c] = 1
        if c < 2:
            first = ix[
                (np.abs(q[ix, 0] - p[0]) + 1.7 * np.abs(q[ix, 1] - p[1])).argmin()
            ]
            t[first, 3 + c] = 1
        if c == 0:
            t[ix[q[ix, 3].argmax()], 5] = 1
    d.lt = torch.from_numpy(t)
    return d


def old(k):
    pools = load(k, ["g-transfer", "old"])
    return combine([pools[x] for x in ["edges-g-transfer", "assisted", "assisted"]])


def fetch(k, training=False, yolo=None):
    pred, text, w, h = sources.inputs(
        k,
        "held" if training else "final",
        ["yolo", "pointer"] if training else ["yolo"],
    )
    if not training:
        pred["pointer"] = load(k, ["g-transfer"])["g-transfer"][0]
    if yolo is not None:
        pred["yolo"] = yolo
    d = features(k, pred, text, w, h, ink.read(k), np.load(OUT / f"emb/{k}.npy"))
    if training:
        return training_labels(d, text, w, h)
    return d


def prepare():
    training = [fetch(k, True) for k in keys("full")]
    dev = [fetch(k) for k in keys("val")]
    print(
        "train, val, regions, pairs, pages with pairs",
        len(training),
        len(dev),
        sum(len(d.b) for d in training),
        sum(len(d.pairs) for d in training),
        sum(bool(len(d.pairs)) for d in training),
        flush=True,
    )
    for split, rows in [("full", training), ("val", dev)]:
        assert all(
            torch.isfinite(d.x).all() and torch.isfinite(d.emb).all() for d in rows
        )
        torch.save(rows, OUT / f"{split}-features.pt")
