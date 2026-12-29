"""Learn question and instruction proposals directly from recognized lines."""

import json
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from generalize.detector import WORK
from papermind.structure import area, features, intersection, line_boxes, overlap
from scripts.math_split import RUN, keys, read
from stage2.train import measure, truth


def encode(lines, w, h):
    q = line_boxes(lines, w, h)
    x, _ij, _geom = features(lines, [], w, h)
    return x[:, :-9], q


def target(q, g):
    target = np.zeros((len(q), 6), dtype=np.float32)
    # The upper-left well-covered printed line is the weak anchor. Avoid rewarding
    # large misaligned OCR boxes and ambiguous ties.
    cover = intersection(q, g[:, :4]) / area(q)[:, None]
    h = (q[:, 3] - q[:, 1]).clip(0.005)
    distances = np.abs(q[:, None, :2] - g[None, :, :2])
    cost = (distances[:, :, 0] + 1.6 * distances[:, :, 1]) / h[:, None]
    cost[cover < 0.56] = np.inf
    cost[:, g[:, 4] == 2] = np.inf
    for j in np.argsort(cost.min(0)):
        i = cost[:, j].argmin()
        if cost[i, j] > 4.5 or target[i, :2].any():
            continue
        target[i, int(g[j, 4])] = 1.0
        target[i, 2:] = np.arcsinh((g[j, :4] - q[i]) / h[i])
    return torch.tensor(target)


class AnchorNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("std", torch.ones(d))
        self.input = nn.Sequential(
            nn.Linear(d, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(96, 64),
        )
        layer = nn.TransformerEncoderLayer(
            64,
            4,
            128,
            dropout=0.2,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 10)
        )

    def forward(self, x, mask):
        return self.out(
            self.context(
                self.input(((x - self.mean) / self.std).clamp(-5, 5)),
                src_key_padding_mask=mask,
            )
        )


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = AnchorNet(len(state["mean"]))
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def boxes(net, x, q):
    val = net(x[None], torch.zeros((1, len(q)), dtype=torch.bool))[0]
    ranks = val[:, :2].sigmoid().numpy()
    extent = np.sinh(val[:, 2:].numpy().reshape(-1, 2, 4).clip(-4, 4))
    height = (q[:, 3] - q[:, 1]).clip(0.005)
    out = (q[:, None, :] + height[:, None, None] * extent).clip(0, 1)
    i, j = np.where(
        (ranks > 0.025) & (out[:, :, 2] > out[:, :, 0]) & (out[:, :, 3] > out[:, :, 1])
    )
    return np.c_[out[i, j], ranks[i, j], j]


def records(split):
    rows = []
    for k in keys(split):
        lines = read(RUN / "full/lines" / f"{k}.json")["lines"]
        if not lines:
            continue
        rec = read(RUN / "full/boxes896" / f"{k}.json")
        x, q = encode(lines, rec["width"], rec["height"])
        g = truth(k)
        rows.append((x, q, target(q, g), g))
    return rows


def train():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = random.Random(42)
    rows = records("full")
    val = records("val")
    x = torch.cat([r[0] for r in rows])
    model = AnchorNet(x.size(1))
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp(min=0.02))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 36, eta_min=0.00012)
    best = -1
    hist = []
    for epoch in range(1, 37):
        model.train()
        rng.shuffle(rows)
        for j in range(0, len(rows), 12):
            part = rows[j : j + 12]
            x, y = [
                pad_sequence([r[i] for r in part], batch_first=True) for i in (0, 2)
            ]
            mask = (
                torch.arange(x.size(1))[None]
                >= torch.tensor([len(r[0]) for r in part])[:, None]
            )
            out = model(x, mask)[~mask]
            y = y[~mask]
            loss = F.binary_cross_entropy_with_logits(
                out[:, :2], y[:, :2], pos_weight=torch.tensor([1.8, 3.5])
            )
            for c in range(2):
                a = y[:, c] > 0
                if a.any():
                    loss += 0.13 * F.smooth_l1_loss(
                        out[a, 2 + c * 4 : 6 + c * 4], y[a, 2:], beta=0.25
                    )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        result = measure([(boxes(model, x, q), g) for x, q, t, g in val])
        result.pop("mAP50")
        result.pop("response_slot")
        score = result["instruction"] + result["question"]
        if score > best:
            best = score
            torch.save(model.state_dict(), WORK / "anchors.pt")
        hist.append({"epoch": epoch, **result})
        (WORK / "anchors.json").write_text(json.dumps(hist, indent=2))
        print(hist[-1], flush=True)


if __name__ == "__main__":
    if (WORK / "anchors.pt").exists():
        raise FileExistsError("anchors.pt")
    train()


def corroborate(base, text):
    """Keep detector box indices stable. Add missed instructions with no supported match."""
    out = base.copy()
    extra = []
    for c in (0, 1):
        a = text[text[:, 5] == c]
        idx = np.flatnonzero(base[:, 5] == c)
        if not len(a):
            continue
        bb = base[idx]
        iou = overlap(bb[:, :4], a[:, :4])
        support = (iou * a[None, :, 4]).max(1, initial=0)
        prior = bb[:, 4]
        # Unlike slots, instructions often have an independent anchor that spans the full area.
        factor = 0.55 if c == 1 else 0.22
        logits = np.log(prior.clip(0.00001) / (1.00001 - prior))
        out[idx, 4] = 1 / (1 + np.exp(-logits - factor * (support - 0.33) * 4))
        if c == 1:
            confirmed = (iou * bb[:, 4, None]).max(0, initial=0)
            missing = (a[:, 4] > 0.36) & (confirmed < 0.15)
            bonus = a[missing].copy()
            bonus[:, 4] *= 0.53
            extra.append(bonus)
    return np.vstack([out, *extra])
