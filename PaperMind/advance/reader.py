"""Cross-fitted, per-page verifier. The semantics arm uses fixed BGE embeddings;
the completeness arm adds explicit within-item ranking and error diagnosis.
"""

import random
import sys
import time
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from advance import OUT, save, sha
from crossfit.rank import correct
from stage2.train import measure, truth


def batch(rows):
    def pad(field):
        return pad_sequence([getattr(d, field) for d in rows], batch_first=True)

    x, l = pad("x"), pad("lines")

    def invalid(field, seq):
        return (
            torch.arange(seq.size(1))[None, :]
            >= torch.tensor([len(getattr(d, field)) for d in rows])[:, None]
        )

    return (
        x,
        l,
        pad("emb"),
        pad("indices"),
        pad("valid"),
        invalid("x", x),
        invalid("lines", l),
    )


def block(dim):
    return nn.TransformerEncoderLayer(
        dim, 4, dim * 2, 0.12, activation="gelu", batch_first=True, norm_first=True
    )


class Reader(nn.Module):
    def __init__(self, d, ld, semantic):
        super().__init__()
        self.semantic = semantic
        for key, n in [("x", d), ("lines", ld), ("emb", 512)]:
            self.register_buffer(key + "_mean", torch.zeros(n))
            self.register_buffer(key + "_std", torch.ones(n))
        self.lex = nn.Linear(ld, 48)
        self.zh = nn.Sequential(nn.Dropout(0.26), nn.Linear(512, 48, bias=False))
        self.line_context = block(48)
        self.line_read = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 18))
        self.visual = nn.Sequential(
            nn.Linear(d, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.18),
            nn.Linear(96, 64),
        )
        self.bridge = nn.Sequential(
            nn.Linear(4 * 18 + 4, 64), nn.GELU(), nn.Dropout(0.16), nn.Linear(64, 64)
        )
        self.box_context = nn.TransformerEncoder(
            block(64), 2, enable_nested_tensor=False
        )
        self.output = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 11)
        )

    def standardize(self, rows):
        for key in ["x", "lines", "emb"]:
            x = torch.cat([getattr(d, key) for d in rows])
            getattr(self, key + "_mean").copy_(x.mean(0))
            getattr(self, key + "_std").copy_(x.std(0).clamp(min=0.01))

    def forward(self, x, l, emb, idx, valid, pad, lp):
        lines = self.lex(((l - self.lines_mean) / self.lines_std).clamp(-5, 5))
        zh = self.zh(((emb - self.emb_mean) / self.emb_std).clamp(-4, 4))
        u = self.line_context(
            lines + zh * float(self.semantic), src_key_padding_mask=lp
        )
        proto = self.line_read(u)
        context = proto[torch.arange(len(x))[:, None, None], idx] * valid[..., None]
        v = self.visual(((x - self.x_mean) / self.x_std).clamp(-5, 5))
        z = v + self.bridge(torch.cat([context.flatten(2), valid], 2))
        out = self.output(self.box_context(z, src_key_padding_mask=pad))
        return (
            out[:, :, :2],
            0.45 * torch.tanh(out[:, :, 2:6]),
            out[:, :, 6:],
            proto[:, :, :6],
        )


def objective(net, rows, pair, tiny=False):
    tensors = batch(rows)
    logits, delta, err, role = net(*tensors)
    good, lg = ~tensors[-2], ~tensors[-1]
    t = torch.cat([d.target for d in rows])
    cls = torch.as_tensor(np.concatenate([d.b[:, 5] for d in rows]), dtype=torch.long)
    w = torch.tensor([1.0, 1.45, 0.65])[cls]
    if tiny:
        b = np.concatenate([d.b for d in rows])
        # Equal treatment of positives and negatives in short locations avoids a blanket score bonus.
        small = torch.as_tensor(((b[:, 3] - b[:, 1]) < 0.04) & (b[:, 5] == 0))
        balance = 1.0 + small.float() * 1.75
        w = w * balance / balance.mean()
    bce = F.binary_cross_entropy_with_logits(logits[good], t[:, :2], reduction="none")
    cost = ((bce[:, 0] + 0.32 * bce[:, 1]) * w).mean()
    keep = t[:, 1] >= 0.32
    cost = cost + 2.0 * F.smooth_l1_loss(delta[good][keep], t[keep, 2:], beta=0.08)
    tags = torch.cat([d.lt for d in rows])
    cost = cost + 0.18 * F.binary_cross_entropy_with_logits(
        role[lg], tags, pos_weight=tags.new_tensor([1.0, 3.0, 2.0, 2.0, 4.0, 2.0])
    )
    if pair:
        labels = torch.cat([d.errors for d in rows])
        diagnosis = F.cross_entropy(
            err[good], labels, weight=w.new_tensor([1.0, 1.4, 1.5, 1.2, 0.7])
        )
        compare = [
            logits[i, d.pairs[:, 1], 0] - logits[i, d.pairs[:, 0], 0]
            for i, d in enumerate(rows)
            if len(d.pairs)
        ]
        rank = F.softplus(torch.cat(compare) + 0.8).mean() if compare else 0.0
        cost = cost + 0.13 * diagnosis + 0.085 * rank
    return cost


@torch.inference_mode()
def apply(nets, samples):
    tensors = batch(samples)
    all_out = [net(*tensors) for net in nets]
    q = torch.stack([a.sigmoid() for a, b, c, d in all_out]).mean(0).numpy()
    delta = torch.stack([b for a, b, c, d in all_out]).mean(0).numpy()
    return [
        correct((d.b, d.origin, q[i, : len(d.b)], delta[i, : len(d.b)]), 0.84, 0.75, 3)
        for i, d in enumerate(samples)
    ]


@lru_cache
def load(tag):
    state = torch.load(OUT / tag / "reader.pt", map_location="cpu", weights_only=True)
    net = Reader(
        len(state["x_mean"]),
        len(state["lines_mean"]),
        tag.split("-")[0] in ("zh", "both", "mix", "tiny"),
    )
    net.load_state_dict(state)
    return net.eval()


def fit(tag, rows, dev, epochs=18):
    path = OUT / tag
    path.mkdir(exist_ok=True)
    if (path / "done.json").exists():
        return
    arm, seed = tag.split("-")
    assert arm in ["layout", "pair", "zh", "both", "mix", "tiny"]
    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))
    net = Reader(
        rows[0].x.shape[1], rows[0].lines.shape[1], arm in ["zh", "both", "mix", "tiny"]
    )
    net.standardize(rows)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00165, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    hist = []
    best = -1
    for epoch in range(1, epochs + 1):
        t = time.monotonic()
        net.train()
        order = sorted(rows, key=lambda d: len(d.b) + rng.uniform(0, 35))
        groups = [order[j : j + 10] for j in range(0, len(order), 10)]
        rng.shuffle(groups)
        losses = []
        for g in groups:
            opt.zero_grad(set_to_none=True)
            c = objective(net, g, arm in ["both", "pair", "mix", "tiny"], arm == "tiny")
            c.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses.append(c.item())
        schedule.step()
        net.eval()
        preds = [
            p[0] for j in range(0, len(dev), 8) for p in apply([net], dev[j : j + 8])
        ]
        result = measure([(p, d.g) for p, d in zip(preds, dev)])
        metric = result["question"] + result["instruction"]
        if metric > best:
            best = metric
            torch.save(net.state_dict(), path / "reader.pt")
        hist.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "val": result,
                "seconds": time.monotonic() - t,
            }
        )
        print(
            tag,
            epoch,
            *[round(v, 4) for v in result.values()],
            round(hist[-1]["seconds"], 1),
            flush=True,
        )
        save(path / "history.json", hist)
    save(
        path / "done.json",
        {"tag": tag, "score": best / 2, "hash": sha(path / "reader.pt")},
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    train, dev = [
        torch.load(OUT / f"{s}-features.pt", map_location="cpu", weights_only=False)
        for s in ("full", "val")
    ]
    for d in dev:
        d.g = truth(d.key)
    for tag in sys.argv[1:]:
        fit(tag, train, dev)
