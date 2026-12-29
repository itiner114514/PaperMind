"""Single-line specialist. Train only on native pages with all three labels."""

import re
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from crossfit import ink
from crossfit.sources import ocr
from papermind.document import sha
from papermind.structure import overlap
from scripts.math_split import keys, read
from stage2.evaluate import save
from stage2.train import measure, truth
from unify import BASE, graph
from unify.labels import boxes

DEST = BASE / "short"


def tokens(t):
    s = (
        "^"
        + re.sub("[0-9]+", "#", re.sub(r"\s+", "", unicodedata.normalize("NFKC", t)))
        + "$"
    )
    return {s[i : i + n] for n in [1, 2, 3] for i in range(len(s) - n + 1)}


def encode(p, words, vocab):
    out = np.zeros((len(words), len(vocab)), np.float32)
    for i, row in enumerate(words):
        for tok in tokens(row["text"]):
            if tok in vocab:
                out[i, vocab[tok]] = 1
    x = p.x
    near = p.q[:, None, :2] - p.q[None, :, :2]
    w = (p.q[:, 2] - p.q[:, 0]).clip(0.01)
    d = (abs(near[:, :, 0]) - 0.25 * w[:, None]).clip(0) * 1.75 + abs(near[:, :, 1])
    weights = np.exp(-d / 0.067) * (near[:, :, 1] < -0.01)
    weights /= weights.sum(1, keepdims=True).clip(0.2)
    return torch.from_numpy(
        np.column_stack([x, weights @ x[:, 120:-82], out]).astype("float32")
    )


def data(k):
    words, w, h = ocr(k)
    p = graph.record(words, w, h, ink.read(k))
    return p, words


def target(p, g):
    y = np.zeros((len(p.q), 3, 5), np.float32)
    scale = (p.q[:, 2:] - p.q[:, :2]).clip(0.002)
    for c in range(3):
        a = g[g[:, 4] == c, :4]
        if not len(a):
            continue
        iou = overlap(p.q, a)
        y[:, c, 0] = np.clip((iou.max(1) - 0.28) / 0.3, 0, 1)
        y[:, c, 1:] = ((a[iou.argmax(1)] - p.q) / np.tile(scale, (1, 2))).clip(
            -0.5, 0.5
        )
    return torch.from_numpy(y)


class Short(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("std", torch.ones(d))
        self.mlp = nn.Sequential(
            nn.Dropout(0.17),
            nn.Linear(d, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 48),
            nn.GELU(),
            nn.Linear(48, 15),
        )

    def forward(self, x):
        return self.mlp(((x - self.mean) / self.std).clamp(-5, 5)).view(len(x), 3, 5)


@torch.inference_mode()
def decode(net, x, q):
    a = net(x)
    score = a[:, :, 0].sigmoid()
    i, c = torch.where(score > 0.04)
    r = torch.from_numpy(q).float()[i]
    box = (r + a[i, c, 1:].clamp(-0.4, 0.4) * (r[:, 2:] - r[:, :2]).repeat(1, 2)).clamp(
        0, 1
    )
    s = score[i, c]
    keep = batched_nms(box, s, c, 0.48)
    return torch.cat([box, s[:, None], c[:, None]], 1)[keep].double().numpy()


@lru_cache
def load():
    z = torch.load(DEST / "best.pt", map_location="cpu", weights_only=True)
    model = Short(len(z["mean"]))
    model.load_state_dict(z)
    return model.eval(), read(DEST / "vocab.json")


def predict(p, words):
    if p is None:
        return np.empty((0, 6))
    net, vocab = load()
    return decode(net, encode(p, words, vocab), p.q)


def run():
    DEST.mkdir(exist_ok=True)
    torch.manual_seed(42)
    rows = read(BASE / "train.json")["rows"][:336]
    pages = [data(r["id"]) for r in rows]
    counts = Counter(
        t for _, words in pages for row in words for t in sorted(tokens(row["text"]))
    )
    vocab = {t: i for i, (t, n) in enumerate(counts.most_common(1000)) if n >= 9}
    save(DEST / "vocab.json", vocab)
    x = torch.cat([encode(p, w, vocab) for p, w in pages])
    y = torch.cat([target(p, boxes(r)) for (p, _), r in zip(pages, rows, strict=True)])
    dev = []
    for k in keys("val"):
        p, words = data(k)
        dev.append((encode(p, words, vocab), p.q, truth(k)))
    net = Short(x.shape[1])
    net.mean.copy_(x.mean(0))
    net.std.copy_(x.std(0).clip(0.02))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 32)
    best = -1
    history = []
    for epoch in range(32):
        net.train()
        for i in torch.randperm(len(x)).split(384):
            a = net(x[i])
            t = y[i, :, 0]
            z = a[:, :, 0]
            cls = F.binary_cross_entropy_with_logits(
                z, t, pos_weight=x.new_tensor([3.0, 5.0, 2.0]), reduction="none"
            )
            loc = F.smooth_l1_loss(
                a[:, :, 1:], y[i, :, 1:], beta=0.12, reduction="none"
            ).mean(-1)
            loss = (cls * (0.35 + (z.sigmoid() - t).abs()) + 8 * loc * t).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        metric = measure([(decode(net, v, q), g) for v, q, g in dev])
        score = metric["mAP50"] + metric["instruction"]
        if score > best:
            torch.save(net.state_dict(), DEST / "best.pt")
            best = score
        print(epoch + 1, metric, flush=True)
        history.append(metric)
    save(DEST / "history.json", history)
    save(
        DEST / "done.json",
        {
            "train": keys("full"),
            "model": sha(DEST / "best.pt"),
            "labels": sha(BASE / "train.json"),
            "vocab": sha(DEST / "vocab.json"),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
