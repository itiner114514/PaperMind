"""Compare regular training with online mined negatives on the identical three-fold proposals."""

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from crossfit import rank
from hardmine import BASE
from scripts.math_split import keys
from stage2 import refine
from stage2.evaluate import save
from stage2.train import measure


def mining(logits, t, c, pad):
    """Select the highest scoring wrong boxes per page/class. Exclude salvageable near-hits."""
    cls = torch.arange(3)[None, None, :]
    valid = (c[..., None] == cls) & ~pad[..., None]
    good = valid & (t[..., 1, None] >= 0.55)
    neg = valid & (t[..., 1, None] < 0.40)
    z = logits[..., 0, None].expand_as(good)
    idx = z.detach().masked_fill(~neg, -torch.inf).argsort(1, descending=True)
    chosen = neg & (idx.argsort(1) < good.sum(1, keepdim=True).clamp(2, 12))
    # Within-page pairwise ranking, and calibrated absolute scores for negative-only pages.
    pg, j, k = chosen.nonzero(as_tuple=True)
    ok = good[pg, :, k]
    hard = z[pg, j, k]
    margin = 0.65 + hard[:, None] - logits[pg, :, 0]
    pair = F.softplus(margin)[ok].sum() / ok.sum().clamp_min(1)
    bce = F.softplus(hard).sum() / chosen.sum().clamp_min(1)
    pos = F.softplus(-z[good]).sum() / good.sum().clamp_min(1)
    return 0.18 * pair + 0.08 * (bce + pos), chosen


def fit(rows, dev, out, seed, epochs):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pop = torch.cat([r[0] for r in rows])
    net = refine.Refiner(pop.shape[-1])
    net.mean.copy_(pop.mean(0))
    net.std.copy_(pop.std(0).clamp(min=0.01))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    history = []
    best = -1
    counts = [np.zeros(len(r[0]), np.int32) for r in rows]
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        order = sorted(
            range(len(rows)), key=lambda i: len(rows[i][0]) + rng.random() * 36
        )
        batches = [order[j : j + 10] for j in range(0, len(order), 10)]
        rng.shuffle(batches)
        mined = np.zeros(3, int)
        for ids in batches:
            batch = [rows[i] for i in ids]
            x = pad_sequence([r[0] for r in batch], batch_first=True)
            t = pad_sequence([r[1] for r in batch], batch_first=True)
            pad = (
                torch.arange(x.size(1))[None, :]
                >= torch.tensor([len(r[0]) for r in batch])[:, None]
            )
            cls, delta = net(x, pad)
            loss = F.binary_cross_entropy_with_logits(
                cls[~pad], t[:, :, :2][~pad], reduction="none"
            )
            keep = (t[:, :, 1] >= 0.35) & ~pad
            reg = (
                F.smooth_l1_loss(delta[keep], t[:, :, 2:][keep], beta=0.08)
                if keep.any()
                else delta.sum() * 0
            )
            total = loss[:, 0].mean() + 0.4 * loss[:, 1].mean() + 2 * reg
            if epoch >= 4:
                c = pad_sequence(
                    [torch.from_numpy(r[2][:, 5]) for r in batch], batch_first=True
                )
                penalty, chosen = mining(cls, t, c, pad)
                total = total + penalty * min(1, (epoch - 3) / 3)
                mined += chosen.sum((0, 1)).numpy()
                for i, m in zip(ids, chosen.any(2).numpy(), strict=True):
                    counts[i] += m[: len(counts[i])]
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            losses.append(total.item())
        schedule.step()
        net.eval()
        metrics = measure(
            [(refine.adjust(b, *refine.predict([net], x)), g) for x, _, b, g in dev]
        )
        history.append(
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                mined=mined.tolist(),
                **metrics,
            )
        )
        if metrics["mAP50"] > best:
            best = metrics["mAP50"]
            torch.save(net.state_dict(), out / f"net{seed}.pt")
        save(out / f"net{seed}.json", history)
        print(out.name, seed, history[-1], flush=True)
    return counts


def train(mode):
    keys_train = keys("full")
    out = BASE / f"{mode}-mine"
    if (out / "done.json").exists():
        return
    out.mkdir(exist_ok=True)
    rows = rank.dataset(mode, "full", "held")
    dev = rank.dataset(mode, "val", "final")
    counts = [fit(rows, dev, out, seed, 20) for seed in [42, 73]]
    neg = []
    for i, (_, t, b, _) in enumerate(rows):
        for j, n in enumerate(counts[0][i] + counts[1][i]):
            if n:
                neg.append(
                    [
                        keys_train[i],
                        j,
                        int(b[j, 5]),
                        int(n),
                        round(t[j, 1].item(), 5),
                        *np.round(b[j, :4], 6).tolist(),
                    ]
                )
    save(out / "negatives.json", neg)
    save(
        out / "done.json",
        {
            "train": keys_train,
            "val": keys("val"),
            "seeds": [42, 73],
            "epochs": 20,
            "proposals": sum(len(r[2]) for r in rows),
            "unique": len(neg),
            "mode": mode,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+", choices=["ink", "edges"])
    torch.set_num_threads(2)
    for name in p.parse_args().modes:
        train(name)
