"""Fit the line and link network on D0 or the full training split only."""

import argparse
import json
import random

import numpy as np
import torch
from torch.nn import functional as F

from papermind.document import sha
from papermind.structure import StructureNet, area, features, intersection, line_boxes
from scripts.math_split import CLASSES, LOCK, RUN, annotations, keys, read


def load_page(budget, k, size):
    rec = read(RUN / budget / f"boxes{size}" / f"{k}.json")
    lines = read(RUN / budget / "lines" / f"{k}.json")["lines"]
    boxes = [
        b
        for b in rec["boxes"]
        if b[4] >= 0.25 and b[2] - b[0] >= 1 and b[3] - b[1] >= 1
    ]
    return lines, boxes, rec["width"], rec["height"]


def targets(lines, w, h, gt):
    """Weak supervision from unique covered source boxes. Mask ambiguous lines."""
    a = line_boxes(lines, w, h)
    b = np.asarray([e["bbox"] for e in gt]) / 1000
    kind = np.array([list(CLASSES).index(e["element_type"]) for e in gt])
    cov = intersection(a, b) / area(a)[:, None]
    # Embedded answer slots take precedence only for lines fully inside them.
    votes = cov + 0.08 * (kind == 2) * (cov >= 0.8)
    owner = votes.argmax(1)
    strength = votes.max(1)
    roles = kind[owner].copy()
    ambiguous = strength < 0.55
    if len(b) > 1:
        ambiguous |= (strength - np.partition(votes, -2, axis=1)[:, -2]) < 0.055
    roles[ambiguous] = -100
    roles[strength < 0.2] = 3
    owner[roles == 3] = -1
    owner[roles == -100] = -2
    return roles, owner


def dataset(budget, page_ids, size):
    data = []
    for k in page_ids:
        lines, boxes, w, h = load_page(budget, k, size)
        if not lines:
            continue
        x, ij, p = features(lines, boxes, w, h)
        y, idx = targets(lines, w, h, annotations(k))
        i, j = ij.numpy()
        valid = (idx[i] != -2) & (idx[j] != -2)
        same = (idx[i] == idx[j]) & (idx[i] >= 0)
        data.append(
            (
                x,
                ij[:, valid],
                p[valid],
                torch.LongTensor(y),
                torch.FloatTensor(same[valid]),
            )
        )
    return data


def batch(pages):
    x, ij, p, y, same = zip(*pages)
    offsets = np.cumsum([0] + [len(v) for v in x])
    return (
        torch.cat(x),
        torch.cat([e + o for e, o in zip(ij, offsets[:-1], strict=True)], 1),
        torch.cat(p),
        torch.cat(y),
        torch.cat(same),
    )


@torch.no_grad()
def measure(net, data):
    net.eval()
    x, ij, p, y, same = data
    logits, pair = net(x, ij, p)
    pred = logits.argmax(1)
    f1 = []
    for c in range(4):
        tp = ((pred == c) & (y == c)).sum().item()
        f1.append(
            2
            * tp
            / max(1, ((pred == c) & (y >= 0)).sum().item() + (y == c).sum().item())
        )
    hit = pair.sigmoid() >= 0.62
    edge = 2 * (hit * same).sum().item() / max(1, hit.sum().item() + same.sum().item())
    acc = (pred[y >= 0] == y[y >= 0]).float().mean().item()
    return {
        "roleAcc": acc,
        "roleF1": f1,
        "linkF1": edge,
        "selection": float(np.mean(f1) * 0.65 + edge * 0.35),
    }


def train(budget, size):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    random.seed(42)
    train_ids = keys(budget)
    val_ids = (
        keys("val") if budget == "full" else [k for k in keys("val") if int(k) < 40]
    )
    assert set(train_ids).isdisjoint(val_ids)
    out = RUN / budget
    train = dataset(budget, train_ids, size)
    valid = batch(dataset(budget, val_ids, size))
    joined = batch(train)
    x, _, p, y, same = joined
    dims = (x.shape[1], p.shape[1])
    net = StructureNet(*dims)
    net.mean.copy_(x.mean(0))
    net.std.copy_(x.std(0).clamp(min=0.05))
    net.pm.copy_(p.mean(0))
    net.ps.copy_(p.std(0).clamp(min=0.05))
    count = y[y >= 0].bincount(minlength=4)
    weight = (count.max() / count.clamp(min=1)).sqrt().clamp(max=3)
    pos = ((1 - same).sum() / same.sum()).sqrt().clamp(max=5)
    epochs = 50 if budget == "cold" else 24
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    stats = {
        "budget": budget,
        "size": size,
        "manifest": sha(LOCK),
        "trainIds": train_ids,
        "valIds": val_ids,
        "roles": count.tolist(),
        "ignored": int((y < 0).sum()),
        "pairs": len(same),
        "positive": int(same.sum()),
        "epochs": [],
    }
    best = -1
    for epoch in range(1, epochs + 1):
        net.train()
        random.shuffle(train)
        losses = []
        for i in range(0, len(train), 8):
            x, ij, p, y, same = batch(train[i : i + 8])
            logits, edge = net(x, ij, p)
            loss = F.cross_entropy(
                logits, y, weight=weight
            ) + 0.8 * F.binary_cross_entropy_with_logits(edge, same, pos_weight=pos)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
            losses.append(loss.item())
        lr.step()
        metrics = measure(net, valid)
        stats["epochs"].append(
            dict(epoch=epoch, loss=float(np.mean(losses)), **metrics)
        )
        if metrics["selection"] > best:
            best = metrics["selection"]
            stats["best"] = stats["epochs"][-1]
            torch.save(
                {
                    "state": net.state_dict(),
                    "dims": dims,
                    "epoch": epoch,
                    "budget": budget,
                    "size": size,
                },
                out / "structure.pt",
            )
        print(
            epoch,
            round(np.mean(losses), 3),
            round(metrics["roleAcc"], 4),
            round(metrics["linkF1"], 4),
            flush=True,
        )
    (out / "training.json").write_text(json.dumps(stats, indent=2))
    print(stats["best"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("budget", choices=["cold", "full"])
    parser.add_argument("--size", type=int, default=1280)
    a = parser.parse_args()
    train(a.budget, a.size)
