"""Page-level proposal quality and box refinement. Inference needs no annotations."""

import numpy as np
import torch
from torch import nn

from papermind.structure import VISUAL, area, intersection, lexical, line_boxes, overlap


def candidates(raw, w, h):
    a = np.asarray(raw, dtype=float).reshape(-1, 6).copy()
    a = a[(a[:, 2] - a[:, 0] >= 1) & (a[:, 3] - a[:, 1] >= 1)]
    a[:, :4] /= [w, h, w, h]
    return a


def region_context(b):
    """Per-class containment, competition and repeated layout on the same page."""
    a = b[:, :4]
    p = b[:, 4]
    k = b[:, 5].astype(int)
    wh = (a[:, 2:] - a[:, :2]).clip(0.0001)
    ctr = a[:, :2] + wh / 2
    mass = area(a)
    io = overlap(a, a)
    inter = intersection(a, a)
    left = inter / mass[:, None]
    right = left.T
    s = p + 0.001
    x = [a, wh, ctr, np.log(wh), np.eye(3)[k], p, np.log(s), np.log(s / (1.001 - p))]
    for c in range(3):
        mask = (k[None, :] == c) & ~np.eye(len(k), dtype=bool)
        support = mask * p[None, :]
        strongest = (io * support).argmax(1)
        dims = wh[strongest] / wh
        # Nearest competing region and confidence of nested/surrounding regions.
        x.extend(
            [
                (io * support).max(1),
                (left * support).max(1),
                (right * support).max(1),
                (io * support).sum(1),
                (left * support).sum(1),
                (right * support).sum(1),
                np.log(dims) * (io * support).max(1)[:, None],
                (
                    support
                    * (io < 0.15)
                    * (np.abs(a[:, None, 0] - a[None, :, 0]) < 0.02)
                ).sum(1),
                (
                    support
                    * (io < 0.15)
                    * (np.abs(ctr[:, None, 1] - ctr[None, :, 1]) < 0.012)
                ).sum(1),
            ]
        )
    return np.column_stack(x)


def encode(b, lines, w, h):
    """Align OCR tokens with proposals, retaining clipped and outside boundary evidence."""
    a = b[:, :4]
    ctx = region_context(b)
    if lines:
        q = line_boxes(lines, w, h)
        score = np.array([l["score"] for l in lines])
        token = np.array([lexical(l["text"]) for l in lines])[:, :47]
        visual = np.array([l["visual"] for l in lines])
    else:
        q = np.array([[2.0, 2.0, 3.0, 3.0]])
        score = np.zeros(1)
        token = np.zeros((1, 47))
        visual = np.zeros((1, VISUAL))
    cov = intersection(a, q) / area(q)[None, :]
    wh = np.maximum(a[:, 2:] - a[:, :2], 0.0001)
    rel = (q[None, :, :] - a[:, None, :]) / np.tile(wh, 2)[:, None, :]
    d = np.abs(rel[:, :, 0]) + np.abs(rel[:, :, 1])
    first = (cov / (0.1 + d)).argmax(1)
    good = cov > 0.50
    valid = good.any(1)[:, None]
    weight = good * (0.25 + score[None, :])
    pool = weight / weight.sum(1, keepdims=True).clip(0.001)
    inside = pool @ token
    char = token[first] * valid
    ink = pool @ visual
    qlo = np.where(good[:, :, None], rel[:, :, :2], 5.0).min(1) * valid
    qhi = np.where(good[:, :, None], rel[:, :, 2:], -5.0).max(1) * valid
    cuts = (cov > 0.08) & (cov < 0.8)
    channels = [
        ctx,
        good.sum(1),
        cuts.sum(1),
        cov.max(1),
        pool @ score,
        qlo,
        qhi,
        (cov @ area(q)) / area(a),
        overlap(a, q).max(1),
        rel[np.arange(len(b)), first] * valid,
        score[first] * valid[:, 0],
        good @ token[:, 1:5],
        char,
        inside,
        ink,
    ]
    # Whether a highly legible text line is bisected by each boundary.
    for i in range(4):
        j = i % 2
        crossed = (rel[:, :, j] < -(i >= 2) * 1.0) & (rel[:, :, j + 2] > (i < 2) * 1.0)
        channels.append((crossed * cuts * score[None, :]).max(1))
    return torch.as_tensor(np.column_stack(channels), dtype=torch.float32)


class Refiner(nn.Module):
    """One token per candidate, joint contextual scoring and relative xyxy regression."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.proj = nn.Sequential(
            nn.Linear(dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(96, 64),
        )
        layer = nn.TransformerEncoderLayer(
            64,
            4,
            128,
            dropout=0.12,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 6)
        )

    def forward(self, x, pad):
        z = self.proj(((x - self.mean) / self.std).clamp(-5, 5))
        out = self.head(self.context(z, src_key_padding_mask=pad))
        return out[:, :, :2], 0.45 * torch.tanh(out[:, :, 2:])


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = Refiner(len(obj["mean"]))
    model.load_state_dict(obj)
    return model.eval()


@torch.inference_mode()
def predict(models, x):
    mask = torch.zeros((1, len(x)), dtype=torch.bool)
    preds = [net(x[None], mask) for net in models]
    quality = torch.stack([s[0].sigmoid() for s, d in preds]).mean(0).numpy()
    delta = torch.stack([d[0] for s, d in preds]).mean(0).numpy()
    return quality, delta


def adjust(b, quality, delta, alpha=0.5, beta=1.0, decay=0.0):
    """Mix probabilities on the log-odds scale. Dampen duplicates after regression."""
    out = b.copy()
    wh = b[:, 2:4] - b[:, :2]
    out[:, :4] = np.clip(b[:, :4] + beta * np.tile(wh, 2) * delta, 0, 1)

    def logit(p):
        p = p.clip(0.00001, 0.99999)
        return np.log(p / (1 - p))

    score = logit(b[:, 4]) * (1 - alpha) + alpha * logit(quality[:, 0])
    out[:, 4] = 1 / (1 + np.exp(-score))
    if decay:
        idx = np.argsort(-out[:, 4], kind="stable")
        a = out[idx]
        scores = overlap(a[:, :4], a[:, :4]) * (a[:, 5, None] == a[None, :, 5])
        out[idx, 4] *= np.exp(-decay * np.triu(scores, k=1).max(0) ** 2)
    return out


def pixels(b, w, h):
    a = b.copy()
    a[:, :4] *= [w, h, w, h]
    return a[(a[:, 2] - a[:, 0] >= 1) & (a[:, 3] - a[:, 1] >= 1)].tolist()


def pairwise_iou(a, b):
    """Same IoU as structure.overlap without allocating an (N,M,2) tensor."""
    dx = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(
        a[:, None, 0], b[None, :, 0]
    )
    dy = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(
        a[:, None, 1], b[None, :, 1]
    )
    intersection = dx.clip(min=0) * dy.clip(min=0)
    union = area(a)[:, None] + area(b)[None, :] - intersection
    return intersection / union.clip(min=1e-10)


def vote(branches):
    """Each view votes once for the geometry and score of a candidate. Class-aware."""
    if len(branches) == 1:
        return branches[0].copy()
    pool = np.concatenate(branches)
    if not len(pool):
        return pool
    # Only closely matching boxes vote on coordinates. Missing views reduce confidence.
    p = pool[:, 4]
    result = pool.copy()
    total = np.zeros(len(pool))
    coords = np.zeros_like(pool[:, :4])
    weight = np.zeros(len(pool))
    for view in branches:
        if not len(view):
            continue
        mat = pairwise_iou(pool[:, :4], view[:, :4]) * (
            pool[:, 5, None] == view[None, :, 5]
        )
        best = (mat**2 * view[None, :, 4]).argmax(1)
        iou = mat[np.arange(len(pool)), best]
        match = view[best]
        strength = match[:, 4] * np.clip((iou - 0.30) / 0.45, 0.0, 1.0)
        total += strength
        wt = strength * (iou > 0.5)
        coords += wt[:, None] * match[:, :4]
        weight += wt
    result[:, :4] = np.where(
        weight[:, None] > 0, coords / weight[:, None].clip(1e-8), pool[:, :4]
    )
    result[:, 4] = 0.35 * p + 0.65 * total / len(branches)
    # Remove duplicates only within one class, retaining nested response slots.
    from torchvision.ops import batched_nms

    t = torch.from_numpy(result)
    keep = batched_nms(t[:, :4], t[:, 4], t[:, 5].long(), 0.55)
    return result[keep.numpy()[:300]]
