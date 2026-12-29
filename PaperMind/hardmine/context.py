"""Recover short printed expressions near small answer slots. Verify fragments with a crop network."""

import argparse
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from crossfit import ink, rank
from crossfit.sources import MODES, inputs
from hardmine import BASE
from papermind.structure import area, intersection, overlap
from scripts.math_split import keys
from stage2.evaluate import save
from stage2.train import measure, supervision, truth


def reverse(b, im):
    # Anchor immediately left of compact response slots. Scan backwards to the last whitespace gap.
    slots = b[
        (b[:, 5] == 2)
        & (b[:, 4] >= 0.18)
        & ((b[:, 3] - b[:, 1]) < 0.075)
        & ((b[:, 2] - b[:, 0]) < 0.15)
    ]
    h, w = im.shape
    out = []
    for x, y, r, d, p, _ in slots[np.argsort(-slots[:, 4])[:32]]:
        if x < 0.055:
            continue
        m = int((y + d) * h / 2)
        ht = int(np.clip((d - y) * h * 0.42, 8, 18))
        a = max(0, int((x - 0.225) * w))
        z = int(x * w)
        crop = im[max(0, m - ht) : m + ht, a:z]
        if crop.size < 40:
            continue
        active = (crop > 22).sum(0) >= 2
        pos = np.flatnonzero(active)
        if len(pos) < 9 or pos[-1] < len(active) - ht * 1.6:
            continue
        gaps = np.flatnonzero(np.diff(pos) > max(9, ht * 0.95))
        start = pos[gaps[-1] + 1] if len(gaps) else pos[0]
        if (z - a - start) < max(28, w * 0.04):
            continue
        box = [
            max(0, (a + start - 3) / w),
            max(0, (m - ht) / h),
            x,
            min(1, (m + ht) / h),
            p * 0.35,
            0,
        ]
        if out and overlap(np.array([box[:4]]), np.array(out)[:, :4]).max() > 0.62:
            continue
        out.append(box)
    return np.asarray(out, dtype=float).reshape(-1, 6)


def crops(b, im):
    # All views sample this same 1280 input. Fixed padding preserves the inside/outside boundary.
    h, w = im.shape
    box = b[:, :4] * [w, h, w, h]
    dx, dy = (box[:, 2:] - box[:, :2]).T
    x = box[:, 0, None] + dx[:, None] * np.linspace(-0.22, 1.22, 80)
    y = box[:, 1, None] + dy[:, None] * np.linspace(-0.38, 1.38, 32)
    shape = (len(b), 32, 80)
    u = np.broadcast_to(x[:, None, :], shape).reshape(-1, 80).astype("float32")
    v = np.broadcast_to(y[:, :, None], shape).reshape(-1, 80).astype("float32")
    result = cv2.remap(im, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return torch.from_numpy(result.reshape(-1, 1, 32, 80))


def represent(b, origin, lines, w, h, im, mode, anchors=True):
    add = reverse(b, im) if anchors else np.empty((0, 6))
    a = np.vstack((b, add))
    src = np.concatenate([origin, np.full(len(add), 3, int)])
    if len(a) == 0:
        return a, src, None, None
    # Encode only true generator channels in the frozen 3-way representation.
    feat = rank.encode(
        a, np.where(src == 3, 1 if mode == "ink" else 2, src), lines, w, h, im
    )
    feat = torch.cat([feat, torch.tensor((src == 3)[:, None], dtype=torch.float32)], 1)
    return a, src, feat, crops(a, im)


def categories(b, g):
    iou = overlap(b[:, :4], g[:, :4])
    same = b[:, 5, None] == g[None, :, 4]
    inter = intersection(b[:, :4], g[:, :4]) * same
    captured = inter / area(g[:, :4])[None, :]
    purity = inter / area(b[:, :4])[:, None]
    # Matched, fragment, merge, generous frame, other.
    return torch.from_numpy(
        np.select(
            [
                (iou * same).max(1) >= 0.5,
                (captured > 0.6).sum(1) >= 2,
                purity.max(1) > 0.8,
                captured.max(1) > 0.8,
            ],
            [0, 2, 1, 3],
            default=4,
        )
    ).long()


def records(split, mode, anchors):
    rows = []
    for k in keys(split):
        pred, text, w, h = inputs(
            k, "held" if split == "full" else "final", MODES[mode]
        )
        a, origin = rank.merge(pred, mode)
        b, s, x, c = represent(a, origin, text, w, h, ink.read(k), mode, anchors)
        g = truth(k)
        t = supervision(b, g)
        rows.append((b, s, x, c, t, categories(b, g), g))
    return rows


class Verifier(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.tab = nn.Sequential(
            nn.Linear(dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(128, 64),
        )
        layers = []
        for n, m in [(1, 12), (12, 24), (24, 40), (40, 48)]:
            layers.extend(
                [nn.Conv2d(n, m, 3, 2, 1, bias=False), nn.BatchNorm2d(m), nn.SiLU()]
            )
        self.cnn = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(480, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.18),
            nn.Linear(96, 11),
        )

    def forward(self, x, c):
        f = self.tab(((x - self.mean) / self.std).clamp(-5, 5))
        z = self.cnn(c.float() / 50)
        out = self.head(torch.cat([z, f], 1))
        return out[:, :5], out[:, 5:7], out[:, 7:].tanh() * 0.45


def objective(pred, t, label, active):
    logits, q, d = pred
    loss = F.cross_entropy(logits, label, reduction="none")
    trust = t[:, 6] if t.size(1) > 6 else None
    if trust is not None:
        loss = loss * trust
        quality = (
            F.binary_cross_entropy_with_logits(q, t[:, :2], reduction="none").mean(1)
            * trust
        ).mean()
    else:
        quality = F.binary_cross_entropy_with_logits(q, t[:, :2])
    weight = (t[:, 1] > 0.32).float()
    if trust is not None:
        weight = weight * trust
    reg = (
        weight * F.smooth_l1_loss(d, t[:, 2:6], beta=0.09, reduction="none").mean(1)
    ).sum() / weight.sum().clamp_min(1)
    # Hard negatives are chosen using current predictions, only with unambiguous low IoU.
    error = (q[:, 0].sigmoid() + logits.softmax(1)[:, 0]).detach()
    if trust is not None:
        error = error.masked_fill(trust < 1, -1)
    top = error.masked_fill(t[:, 1] >= 0.4, -1).topk(max(1, len(t) // 6)).indices
    mine = (F.softplus(q[top, 0]) * ((t[top, 1] < 0.4) & (error[top] >= 0))).mean()
    return loss.mean() * 0.5 + quality + reg * 2 + (0.12 * mine if active else 0)


@torch.inference_mode()
def predict(net, x, c):
    device = net.mean.device
    a, b, d = net(x.to(device), c.to(device))
    p = b.sigmoid()
    p[:, 0] = (p[:, 0] + a.softmax(1)[:, 0]) / 2
    return p.cpu().numpy(), d.cpu().numpy()


def fit(mode, anchors, epochs=18, device="mps", robust=False):
    tag = mode + ("-plus" if anchors else "-context")
    if robust:
        tag = mode + "-robust"
    dest = BASE / tag
    if (dest / "done.json").exists():
        return
    dest.mkdir(exist_ok=True)
    torch.manual_seed(42)
    rows = records("full", mode, anchors)
    dev = records("val", mode, anchors)
    x, c, t, y = [torch.cat([r[j] for r in rows]) for j in [2, 3, 4, 5]]
    if robust:
        from hardmine.noise import weights

        trust = torch.cat(
            [weights(k, r[0], r[-1]) for k, r in zip(keys("full"), rows, strict=True)]
        )
        t = torch.cat([t, trust[:, None]], 1)
        print("downweighted", int((trust < 1).sum()), flush=True)
    print(tag, len(x), np.bincount(y.numpy()), flush=True)
    net = Verifier(x.size(1))
    net.mean.copy_(x.mean(0))
    net.std.copy_(x.std(0).clamp_min(0.01))
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        costs = []
        for ix in torch.randperm(len(x)).split(384):
            xc, cc, tt, yy = [v.index_select(0, ix).to(device) for v in [x, c, t, y]]
            pred = net(xc, cc)
            loss = objective(pred, tt, yy, epoch > 3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            costs.append(loss.detach())
        sched.step()
        net.eval()
        vals = []
        for b, s, xx, cc, _, _, g in dev:
            a, _ = rank.correct((b, s, *predict(net, xx, cc)), 0.84, 0.75, 3)
            vals.append((a, g))
        metric = measure(vals)
        history.append(
            dict(epoch=epoch, loss=torch.stack(costs).mean().item(), **metric)
        )
        if metric["mAP50"] > best:
            best = metric["mAP50"]
            torch.save(
                {k: v.cpu() for k, v in net.state_dict().items()}, dest / "best.pt"
            )
        save(dest / "history.json", history)
        print(tag, history[-1], flush=True)
    save(
        dest / "done.json",
        {
            "epochs": epochs,
            "train": keys("full"),
            "val": keys("val"),
            "seed": 42,
            "extra": int(sum((s == 3).sum() for _, s, *_ in rows)),
            "labels": np.bincount(y.numpy()).tolist(),
        },
    )


@lru_cache
def load(tag):
    state = torch.load(BASE / tag / "best.pt", map_location="cpu", weights_only=True)
    net = Verifier(len(state["mean"]))
    net.load_state_dict(state)
    return net.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--device", default="mps")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args = parser.parse_args()
    for tag in args.tags:
        mode, version = tag.split("-")
        fit(
            mode,
            version in ("plus", "robust"),
            device=args.device,
            robust=version == "robust",
        )
