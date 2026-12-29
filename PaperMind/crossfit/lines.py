"""Standalone line-to-region detector. No detector boxes are inputs."""

import argparse
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torchvision.ops import batched_nms

from crossfit.folds import OUT, jobs
from papermind.structure import area, features, intersection, line_boxes
from scripts.math_split import keys, read
from stage2.evaluate import save
from stage2.train import measure, truth


@dataclass
class Page:
    x: np.ndarray
    q: np.ndarray
    g: np.ndarray | None = None


def encode(lines, w, h):
    if not lines:
        return None
    x, _, _ = features(lines, [], w, h)
    return Page(x[:, :-9].numpy(), line_boxes(lines, w, h))


def training(k):
    d = read(OUT / f"lines/{k}.json")
    p = encode(d["lines"], d["width"], d["height"])
    p.g = truth(k)
    return p


def remap(p, sx, sy, dx, dy):
    mult = np.array([sx, sy, sx, sy])
    offset = np.array([dx, dy, dx, dy])
    x = p.x.copy()
    q = p.q * mult + offset
    x[:, 120:124] = q
    x[:, 124:126] = (q[:, :2] + q[:, 2:]) / 2
    x[:, 126:128] = q[:, 2:] - q[:, :2]
    x[:, 128] *= sx / sy
    x[:, 131:138:2] *= sx
    return Page(x, q, np.c_[p.g[:, :4] * mult + offset, p.g[:, 4]])


def compose(a, b, rng):
    # Stack independent material along one axis. No partial targets or clipped stems.
    gap = 0.025
    r = rng.uniform(0.40, 0.575)
    if rng.random() < 0.60:
        a = remap(a, 1, r, 0, 0)
        b = remap(b, 1, 1 - r - gap, 0, r + gap)
    else:
        a = remap(a, r, 1, 0, 0)
        b = remap(b, 1 - r - gap, 1, r + gap, 0)
    return Page(*[np.vstack(pair) for pair in [(a.x, b.x), (a.q, b.q), (a.g, b.g)]])


def make_labels(p):
    q, g = p.q, p.g
    n = len(q)
    cover = intersection(q, g[:, :4]) / area(q)[:, None]
    score = np.zeros((n, 3, 2), np.float32)
    owner = np.full((n, 3), -1, np.int64)
    pointer = np.zeros((n, 3, 4), np.int64)
    delta = np.zeros((n, 3, 4), np.float32)
    heights = np.maximum(q[:, 3] - q[:, 1], 0.003)
    for j, row in enumerate(g):
        c = int(row[4])
        idx = np.flatnonzero(
            (cover[:, j] >= 0.50) & (area(q) < 1.9 * area(row[None, :4])[0])
        )
        if not len(idx):
            continue
        dist = np.abs(q[idx, :2] - row[:2])
        start = idx[(dist[:, 0] + 1.65 * dist[:, 1]).argmin()]
        score[idx, c, 0] = 1
        score[start, c, 1] = 1
        # The four edges can come from four distinct supporting lines.
        best = idx[np.abs(q[idx] - row[:4]).argmin(0)]
        owner[idx, c] = j
        pointer[idx, c] = best
        residual = (row[:4] - q[best, np.arange(4)]) / heights[best]
        delta[idx, c] = np.arcsinh(residual).clip(-2.6, 2.6)
    return [torch.from_numpy(a) for a in (score, owner, pointer, delta)]


def pairwise(q):
    a = q[:, :, None, :]
    b = q[:, None, :, :]
    h = (a[..., 3] - a[..., 1]).clamp(min=0.004)
    t = (b[..., 3] - b[..., 1]).clamp(min=0.004)
    med = (h + t) / 2
    dx = b[..., 0] - a[..., 0]
    dy = b[..., 1] - a[..., 1]
    dr = b[..., 2] - a[..., 2]
    db = b[..., 3] - a[..., 3]
    gx = torch.maximum(b[..., 0] - a[..., 2], a[..., 0] - b[..., 2])
    gy = torch.maximum(b[..., 1] - a[..., 3], a[..., 1] - b[..., 3])
    return (
        torch.stack(
            [
                dx,
                dy,
                dr,
                db,
                gx,
                gy,
                dx.abs(),
                dy.abs(),
                dr.abs(),
                db.abs(),
                torch.log(t / h) * med,
            ],
            -1,
        )
        .div(med[..., None])
        .asinh()
    )


class Pointer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.inp = nn.Sequential(
            nn.Linear(dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.23),
            nn.Linear(96, 64),
        )
        self.local = nn.Linear(11, 32)
        self.left = nn.Linear(64, 32)
        self.right = nn.Linear(64, 32)
        self.attn = nn.Linear(32, 4)
        self.val = nn.Linear(64, 64)
        self.norm = nn.LayerNorm(64)
        layer = nn.TransformerEncoderLayer(
            64, 4, 144, 0.17, "gelu", batch_first=True, norm_first=True
        )
        self.global_net = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 18)
        )
        self.query = nn.Linear(64, 32)
        self.key = nn.Linear(64, 32)
        self.edges = nn.Sequential(nn.GELU(), nn.Linear(32, 15))

    def forward(self, x, q, mask):
        b, n, _ = x.shape
        z = self.inp(((x - self.mean) / self.std).clamp(-5, 5))
        u = self.local(pairwise(q)) + self.left(z)[:, :, None] + self.right(z)[:, None]
        att = (
            self.attn(F.gelu(u))
            .permute(0, 3, 1, 2)
            .masked_fill(mask[:, None, None, :], -1e4)
        )
        value = self.val(z).view(b, n, 4, 16).transpose(1, 2)
        msg = (att.softmax(-1) @ value).transpose(1, 2).reshape(b, n, 64)
        z = self.global_net(self.norm(z + msg), src_key_padding_mask=mask)
        out = self.output(z).reshape(b, n, 3, 6)
        edge = self.edges(u + self.query(z)[:, :, None] + self.key(z)[:, None])
        edge = edge.reshape(b, n, n, 3, 5).permute(0, 1, 3, 4, 2)
        return (
            out[..., :2],
            out[..., 2:],
            edge.masked_fill(mask[:, None, None, None, :], -1e4),
        )


def batch(pages):
    x = pad_sequence([torch.from_numpy(p.x) for p in pages], batch_first=True)
    q = pad_sequence(
        [torch.as_tensor(p.q, dtype=torch.float32) for p in pages], batch_first=True
    )
    mask = (
        torch.arange(x.shape[1])[None]
        >= torch.tensor([len(p.x) for p in pages])[:, None]
    )
    return x, q, mask


def loss_fn(output, targets, mask):
    scores, offset, edge = output
    y, owner, ptr, d = targets
    loss = F.binary_cross_entropy_with_logits(
        scores[~mask], y[~mask], pos_weight=scores.new_tensor([1.3, 2.2])
    )
    i, j, c = (y[..., 0] > 0).nonzero(as_tuple=True)
    if not len(i):
        return loss
    e = edge[i, j, c]
    links = (owner[i, :, c] == owner[i, j, c][:, None]).float()
    weight = links * 3 + 1
    rel = F.binary_cross_entropy_with_logits(
        e[:, 4], links, weight=weight, reduction="none"
    )
    link = (rel.sum(1) / (weight * (~mask[i])).sum(1)).mean()
    pt = F.cross_entropy(e[:, :4].reshape(-1, e.size(-1)), ptr[i, j, c].flatten())
    reg = F.smooth_l1_loss(offset[i, j, c], d[i, j, c], beta=0.12)
    return loss + 0.35 * pt + 0.7 * link + 0.45 * reg


def decode(q, score, offset, edge):
    n = len(q)
    valid = score[..., 0].sigmoid() > 0.03
    i, c = valid.nonzero(as_tuple=True)
    if not len(i):
        return np.empty((0, 6))
    proposal = edge[i, c, :, :n]
    links = proposal[:, 4].sigmoid()
    weights = proposal[:, :4].softmax(-1)
    ptr = (weights * (0.3 + 0.7 * links[:, None])).argmax(-1)
    scale = (q[:, 3] - q[:, 1]).clamp(min=0.003)
    box = q[ptr, torch.arange(4)] + offset[i, c].clamp(-2.6, 2.6).sinh() * scale[ptr]
    box = box.clamp(0, 1)
    prob = score[i, c].sigmoid()
    confidence = (
        prob[:, 0] ** 0.55
        * prob[:, 1] ** 0.45
        * (0.55 + 0.45 * weights.amax(-1).mean(-1))
    )
    valid = ((box[:, 2:] - box[:, :2]) > 0.001).all(-1)
    b, s, c = box[valid], confidence[valid], c[valid]
    keep = batched_nms(b, s, c, 0.52)
    return (
        torch.cat((b[keep], s[keep, None], c[keep, None].float()), 1).double().numpy()
    )


@torch.inference_mode()
def predict(model, pages):
    x, q, mask = batch(pages)
    score, offset, edge = model(x, q, mask)
    return [
        decode(
            q[i, : len(p.x)],
            score[i, : len(p.x)],
            offset[i, : len(p.x)],
            edge[i, : len(p.x)],
        )
        for i, p in enumerate(pages)
    ]


def load(name):
    state = torch.load(OUT / f"{name}/best.pt", map_location="cpu", weights_only=True)
    model = Pointer(len(state["mean"]))
    model.load_state_dict(state)
    return model.eval()


def fit(name, epochs=32):
    fold = int(name[-1]) if name[-1].isdigit() else None
    train, held, seen = jobs(fold) if fold is not None else (keys("full"), [], [])
    dest = OUT / name
    if (dest / "done.json").exists():
        return
    dest.mkdir(exist_ok=False)
    aug = name != "plain"
    torch.manual_seed(42)
    rng = random.Random(42)
    rows = [training(k) for k in train]
    dev = sorted([training(k) for k in keys("val")], key=lambda p: len(p.x))
    data = np.vstack([r.x for r in rows])
    model = Pointer(data.shape[-1])
    model.mean.copy_(torch.tensor(data.mean(0)))
    model.std.copy_(torch.tensor(data.std(0).clip(0.01)))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    best = -1
    hist = []
    pairs = 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        samples = []
        for a in rows:
            if aug and rng.random() < 0.30:
                b = rng.choice(rows)
                if b is not a and len(a.x) + len(b.x) < 152:
                    a = compose(a, b, rng)
                    pairs += 1
            samples.append(a)
        samples.sort(key=lambda r: len(r.x) + rng.random() * 20)
        batches = [samples[j : j + 8] for j in range(0, len(samples), 8)]
        rng.shuffle(batches)
        losses = []
        for pages in batches:
            x, q, mask = batch(pages)
            targets = [
                pad_sequence(
                    list(a), batch_first=True, padding_value=-1 if i == 1 else 0
                )
                for i, a in enumerate(
                    zip(*(make_labels(p) for p in pages), strict=True)
                )
            ]
            loss = loss_fn(model(x, q, mask), targets, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
            losses.append(loss.item())
        sched.step()
        model.eval()
        pred = [
            arr for i in range(0, len(dev), 8) for arr in predict(model, dev[i : i + 8])
        ]
        metrics = measure([(a, p.g) for a, p in zip(pred, dev, strict=True)])
        metric = metrics["question"] + metrics["instruction"]
        if metric > best:
            best = metric
            torch.save(model.state_dict(), dest / "best.pt")
        hist.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "sec": time.time() - start,
                **metrics,
            }
        )
        save(dest / "history.json", hist)
        print(name, hist[-1], flush=True)
    if fold is not None:
        model = load(name)
        for mode, ids in [("held", held), ("seen", seen)]:
            sub = OUT / "pointers" / mode
            sub.mkdir(exist_ok=True, parents=True)
            for k in ids:
                rec = read(OUT / f"lines/{k}.json")
                pred = predict(
                    model, [encode(rec["lines"], rec["width"], rec["height"])]
                )[0]
                save(sub / f"{k}.json", {"fold": fold, "boxes": pred.tolist()})
    save(
        dest / "done.json",
        {
            "train": train,
            "held": held,
            "seen": seen,
            "epochs": epochs,
            "compositions": pairs,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "names", nargs="+", choices=["plain", "compose", "ptr0", "ptr1", "ptr2"]
    )
    for name in parser.parse_args().names:
        fit(name)
