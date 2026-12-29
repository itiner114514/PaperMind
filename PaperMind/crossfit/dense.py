"""Proposal-free page detector using a frozen visual pyramid and OCR evidence."""

import argparse
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from crossfit.folds import OUT, jobs
from crossfit.vision import GRID, geometry
from papermind.structure import lexical, line_boxes
from scripts.math_split import keys, read
from stage2.evaluate import save
from stage2.train import measure, truth

C = 3
OCR = 24


def transform(w, h):
    rw, rh, x, y = geometry(w, h)
    return np.array([rw, rh, rw, rh]) / 16, np.array([x, y, x, y]) / 16


def evidence(lines, w, h):
    size, offset = transform(w, h)
    rows = line_boxes(lines, w, h) * size + offset
    raster = np.zeros((OCR, GRID, GRID), dtype=np.float32)
    for q, l in sorted(
        zip(rows, lines, strict=True), key=lambda pair: pair[1]["score"]
    ):
        left, top, right, bottom = q
        x, y, r, b = np.maximum(0, np.rint(q).astype(int))
        xx = slice(x, max(x + 1, r))
        yy = slice(y, max(y + 1, b))
        feat = lexical(l["text"])
        vec = np.r_[
            l["score"], (right - left) / 18, (bottom - top) / 3, feat[:14], feat[14:21]
        ]
        raster[:, yy, xx] = vec[:, None, None]
        if x < GRID:
            raster[0, yy, x] += 1
    return (raster * 32).round().clip(-127, 127).astype("int8")


def feature(visual, lines, w, h):
    return torch.from_numpy(np.concatenate([visual, evidence(lines, w, h)]))


def target(g, side=GRID):
    # Class-specific center assignment keeps a nested answer and stem independent.
    labels = np.zeros((C, side, side, 5), np.float32)
    for l, t, r, b, c in sorted(
        g, key=lambda a: (a[2] - a[0]) * (a[3] - a[1]), reverse=True
    ):
        cx, cy = (l + r) / 2, (t + b) / 2
        rx, ry = np.clip([0.23 * (r - l), 0.27 * (b - t)], 0.51, [3.4, 2.2])
        x0, x1 = max(0, int(np.ceil(cx - rx - 0.5))), min(side, int(cx + rx + 0.5))
        y0, y1 = max(0, int(np.ceil(cy - ry - 0.5))), min(side, int(cy + ry + 0.5))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        labels[int(c), yy, xx, 0] = np.exp(
            -0.26 * (((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2)
        )
        labels[int(c), yy, xx, 1:] = [l, t, r, b]
    return torch.from_numpy(labels)


def block(a, b, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.seq = nn.Sequential(block(c, c), block(c, c))

    def forward(self, x):
        return x + self.seq(x)


class GridNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.Dropout2d(0.10), block(512 + OCR, 48, 1), Residual(48)
        )
        self.middle = nn.Sequential(block(48, 64, 3, 2), Residual(64))
        self.wide = nn.Sequential(block(64, 80, 3, 2), Residual(80), Residual(80))
        self.up = block(144, 64)
        self.predict = nn.Sequential(
            block(112, 64), Residual(64), nn.Conv2d(64, C * 6, 1)
        )
        self.register_buffer(
            "base", torch.tensor([[23.0, 4.5], [14.0, 2.0], [5.0, 2.5]])
        )
        with torch.no_grad():
            self.predict[-1].bias.view(C, 6)[:, 0] = -4.2

    def forward(self, x):
        z = self.project(x.float() / 24)
        h = self.middle(z)
        low = self.wide(h)
        inter = self.up(torch.cat([h, F.interpolate(low, scale_factor=2)], 1))
        out = self.predict(torch.cat([z, F.interpolate(inter, scale_factor=2)], 1))
        return out.reshape(len(x), C, 6, GRID, GRID).permute(0, 1, 3, 4, 2)

    def coords(self, v, c, y, x):
        center = torch.stack([x, y], 1) + 0.5
        size = self.base[c] * v[:, 4:6].clamp(-3, 3).exp()
        center = center + v[:, 2:4].tanh() * size * 0.45
        return torch.cat([center - size * 0.5, center + size * 0.5], 1)


def loss(model, o, t):
    y = t[..., 0]
    active = y > 0
    logits = o[..., 0]
    p = logits.sigmoid()
    # Soft center target, with focal weighting on the vast empty background.
    cls = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    cls = (
        cls * torch.where(active, (1 - p).square() + 0.15, p.square())
    ).sum() / active.sum().clamp(min=1)
    # Fixed-shape regression avoids recompiling the MPS graph per page.
    grid = torch.arange(o.shape[2], device=o.device, dtype=o.dtype) + 0.5
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    center = torch.stack([xx, yy], -1)[None, None]
    base = model.base[None, :, None, None, :]
    size = base * o[..., 4:6].clamp(-3, 3).exp()
    center = center + o[..., 2:4].tanh() * size * 0.45
    low, high = center - size * 0.5, center + size * 0.5
    left, right = t[..., 1:3], t[..., 3:5]
    wh = (right - left).clamp(min=0.25)
    inter = (
        (torch.minimum(high, right) - torch.maximum(low, left)).clamp(min=0).prod(-1)
    )
    union = size.prod(-1) + wh.prod(-1) - inter
    iou = inter / union.clamp(min=0.01)
    enclosing = (
        (torch.maximum(high, right) - torch.minimum(low, left)).prod(-1).clamp(min=0.01)
    )
    w = active.float() / active.sum().clamp(min=1)
    giou = ((1 - iou + (enclosing - union) / enclosing) * w).sum()
    loc = (
        F.smooth_l1_loss(
            o[..., 4:6], (wh / base).log(), beta=0.3, reduction="none"
        ).mean(-1)
        * w
    ).sum()
    quality = (
        F.binary_cross_entropy_with_logits(o[..., 1], iou.detach(), reduction="none")
        * w
    ).sum()
    return cls + 1.9 * giou + 0.45 * loc + 0.6 * quality


def decode(model, o, w, h, factor=1):
    score = o[..., 0].sigmoid() * o[..., 1].sigmoid()
    c, r, x = (score > 0.035).nonzero(as_tuple=True)
    if not len(c):
        return np.empty((0, 6))
    v = o[c, r, x]
    s = score[c, r, x]
    size, offset = transform(w, h)
    boxes = (
        (model.coords(v, c, r, x) / factor - v.new_tensor(offset)) / v.new_tensor(size)
    ).clamp(0, 1)
    good = ((boxes[:, 2:] - boxes[:, :2]) > 0.001).all(1)
    boxes, s, c = boxes[good], s[good], c[good]
    keep = batched_nms(boxes, s, c, 0.46)[:210]
    return (
        torch.cat([boxes[keep], s[keep, None], c[keep, None].float()], 1)
        .double()
        .numpy()
    )


def read_input(k):
    d = read(OUT / f"lines/{k}.json")
    w, h = d["width"], d["height"]
    im = np.load(OUT / f"pyramid/{k}.npy")
    return feature(im, d["lines"], w, h), w, h


def data(k):
    im, w, h = read_input(k)
    gt = truth(k)
    size, offset = transform(w, h)
    t = target(np.c_[gt[:, :4] * size + offset, gt[:, 4]])
    return im, w, h, t, gt


def stack(rows):
    return torch.stack([a[0] for a in rows]).contiguous(
        memory_format=torch.channels_last
    )


@torch.inference_mode()
def infer(model, rows):
    return [
        decode(model, o, r[1], r[2])
        for o, r in zip(model(stack(rows)), rows, strict=True)
    ]


def load(name="dense"):
    net = GridNet()
    net.load_state_dict(
        torch.load(OUT / f"{name}/best.pt", map_location="cpu", weights_only=True)
    )
    return net.to(memory_format=torch.channels_last).eval()


def fit(name, epochs, device):
    fold = int(name[-1]) if name[-1].isdigit() else None
    train, held, seen = jobs(fold) if fold is not None else (keys("full"), [], [])
    dest = OUT / name
    if (dest / "done.json").exists():
        return
    dest.mkdir(exist_ok=False)
    torch.manual_seed(42)
    rng = random.Random(42)
    rows = [data(k) for k in train]
    dev = [data(k) for k in keys("val")]
    model = GridNet().to(device)
    eval_net = GridNet().eval()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.022)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        rng.shuffle(rows)
        losses = []
        for j in range(0, len(rows), 8):
            batch = rows[j : j + 8]
            x = stack(batch)
            t = torch.stack([r[3] for r in batch])
            r = loss(model, model(x.to(device)), t.to(device))
            opt.zero_grad(set_to_none=True)
            r.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(r.item())
        model.eval()
        sched.step()
        eval_net.load_state_dict(model.state_dict())
        pred = []
        with torch.no_grad():
            for j in range(0, len(dev), 8):
                chunk = dev[j : j + 8]
                values = model(stack(chunk).to(device)).cpu()
                pred.extend(
                    decode(eval_net, o, row[1], row[2])
                    for o, row in zip(values, chunk, strict=True)
                )
        metrics = measure([(a, r[-1]) for a, r in zip(pred, dev, strict=True)])
        if metrics["mAP50"] > best:
            best = metrics["mAP50"]
            torch.save(eval_net.state_dict(), dest / "best.pt")
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "sec": time.time() - start,
                **metrics,
            }
        )
        print(name, history[-1], flush=True)
        save(dest / "history.json", history)
    if fold is not None:
        model = load(name)
        for mode, ids in [("held", held), ("seen", seen)]:
            sub = OUT / "dense_boxes" / mode
            sub.mkdir(exist_ok=True, parents=True)
            for k in ids:
                save(
                    sub / f"{k}.json",
                    {"fold": fold, "boxes": infer(model, [read_input(k)])[0].tolist()},
                )
    save(
        dest / "done.json",
        {"train": train, "held": held, "seen": seen, "epochs": epochs},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "names", nargs="+", choices=["dense", "dense0", "dense1", "dense2"]
    )
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    torch.set_num_threads(3)
    for name in args.names:
        fit(name, args.epochs, args.device)
