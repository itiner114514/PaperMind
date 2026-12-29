"""Standalone visual question detector with explicit whole-item and region supervision."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from crossfit.dense import GridNet, Residual, block, decode, target, transform
from unify.project import C

MODES = ["repeat", "mix", "unified", "hierarchy"]
N = 80


class Layout(nn.Module):
    coords = GridNet.coords

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Dropout2d(0.13), block(C, 48, 1), Residual(48))
        self.middle = nn.Sequential(block(48, 64, 3, 2), Residual(64))
        self.wide = nn.Sequential(block(64, 80, 3, 2), Residual(80), Residual(80))
        self.up = block(144, 64)
        self.detail = nn.Sequential(block(112, 56), Residual(56))
        self.region = nn.Conv2d(56, 7, 1)
        self.whole = nn.Conv2d(56, 6, 1)
        self.native = nn.Sequential(block(69, 48), nn.Conv2d(48, 18, 1))
        self.register_buffer(
            "base", torch.tensor([[23.0, 4.5], [14.0, 2.0], [5.0, 2.5], [23.0, 4.5]])
        )
        with torch.no_grad():
            self.native[-1].bias.view(3, 6)[:, 0] = -4.2
            self.whole.bias[0] = -4.2

    def forward(self, x):
        z = self.stem(x.float() / 24)
        y = self.middle(z)
        f = self.wide(y)
        h = self.up(torch.cat([y, F.interpolate(f, scale_factor=2)], 1))
        u = self.detail(torch.cat([z, F.interpolate(h, scale_factor=2)], 1))
        mask = self.region(u)
        group = self.whole(u)
        pred = self.native(torch.cat([u, mask.sigmoid(), group.tanh()], 1))
        a = torch.cat([pred, group], 1)
        return a.reshape(len(x), 4, 6, N, N).permute(0, 1, 3, 4, 2), mask


def paint(m, box, value=1):
    x, y, r, b = box
    i = max(0, int(np.floor(x)))
    j = max(0, int(np.floor(y)))
    u = min(N, max(i + 1, int(np.ceil(r))))
    v = min(N, max(j + 1, int(np.ceil(b))))
    m[j:v, i:u] = value


def labels(row, mode):
    """Annotation masks are per class and per task. Unlabeled roles never supply negatives."""
    w, h = row["width"], row["height"]
    scale, off = transform(w, h)
    partial = not row["mask"][1]
    native = []
    blocks = []
    masks = np.zeros((7, N, N), dtype="float32")
    for v in row["items"]:
        c = v["c"]
        old = np.asarray(v["original"]) * scale + off
        std = np.asarray(v["box"]) * scale + off
        current = std if mode == "unified" or (mode == "hierarchy" and c == 2) else old
        native.append([*current, c])
        if c == 0:
            blocks.append([*std, 0])
            paint(masks[0], std)
            paint(masks[1], (std[0], std[1], std[2], std[1] + 0.7))
            paint(masks[2], (std[0], std[3] - 0.7, std[2], std[3]))
            paint(masks[3], old)
            for child in v["graphics"]:
                paint(masks[6], np.asarray(child["box"]) * scale + off)
        else:
            paint(masks[c + 3], std)
    flat = target(np.asarray(native))
    aux = target(np.asarray(blocks).reshape(-1, 5))[:1]
    if mode == "hierarchy":
        active = [0, 0, 0, 1] if partial else [1, 1, 1, 0.7]
        roles = [1, 1, 1, 0, 0, 0, 0] if partial else [1] * 7
    else:
        active = [1, 0, 0, 0] if partial else [1, 1, 1, 0]
        roles = [0] * 7
    return (
        torch.cat([flat, aux]),
        torch.tensor(active, dtype=torch.float32),
        torch.from_numpy(masks),
        torch.tensor(roles, dtype=torch.float32),
    )


def loss(model, pred, t, valid, masks, roles):
    o, pm = pred
    y = t[..., 0]
    weights = valid[:, :, None, None]
    active = (y > 0).float() * weights
    count = active.sum().clamp_min(1)
    logits = o[..., 0]
    p = logits.sigmoid()
    cls = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    cls = (
        cls * torch.where(y > 0, (1 - p).square() + 0.15, p.square()) * weights
    ).sum() / count
    grid = torch.arange(N, device=o.device, dtype=o.dtype) + 0.5
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    center = torch.stack([xx, yy], -1)[None, None]
    base = model.base[None, :, None, None, :]
    size = base * o[..., 4:6].clamp(-3, 3).exp()
    center = center + o[..., 2:4].tanh() * size * 0.45
    low, high = center - size * 0.5, center + size * 0.5
    left, right = t[..., 1:3], t[..., 3:5]
    wh = (right - left).clamp_min(0.25)
    inter = (
        (torch.minimum(high, right) - torch.maximum(low, left)).clamp_min(0).prod(-1)
    )
    union = size.prod(-1) + wh.prod(-1) - inter
    iou = inter / union.clamp_min(0.01)
    enclosing = (
        (torch.maximum(high, right) - torch.minimum(low, left)).prod(-1).clamp_min(0.01)
    )
    w = active / count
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
    area_loss = F.binary_cross_entropy_with_logits(pm, masks, reduction="none") * (
        1 + 3 * masks
    )
    support = (area_loss.mean((2, 3)) * roles).sum() / roles.sum().clamp_min(1)
    return cls + 1.9 * giou + 0.45 * loc + 0.6 * quality + 0.55 * support


def predict(net, o, w, h, whole=False):
    if whole:
        # The fourth head shares the question prior. Suppress only within this branch.
        return decode(net, o[3:4], w, h)
    return decode(net, o[:3], w, h)
