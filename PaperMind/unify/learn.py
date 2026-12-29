"""Matched graph pretraining with and without the additional real exam papers."""

import argparse
import random
import time

import numpy as np
import torch

from crossfit import lines as L
from papermind.document import sha
from scripts.math_split import keys, read
from stage2.evaluate import save
from stage2.train import measure, truth
from unify import BASE, graph


def prepare(r, standard=True):
    p = graph.encode(r, standard)
    p.targets = graph.label(p)
    p.key = r["id"]
    return p


@torch.inference_mode()
def evaluate(net, dev):
    rows = []
    for j in range(0, len(dev), 8):
        block = dev[j : j + 8]
        x, q, mask = L.batch(block)
        s, d, e = net(x, q, mask)[:3]
        for i, p in enumerate(block):
            n = len(p.x)
            b = L.decode(q[i, :n], s[i, :n], d[i, :n], e[i, :n])
            rows.append((b, p.g))
    return measure(rows)


def run(mode, seed):
    dest = BASE / mode
    if (dest / "done.json").exists():
        return
    dest.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    split = read(BASE / "train.json")["rows"]
    native = [prepare(r) for r in split[:336]]
    dev = []
    for k in keys("val"):
        p = graph.data(k)
        p.g = truth(k)
        dev.append(p)
    dev.sort(key=lambda r: len(r.x))
    extra = []
    if mode == "g-repeat":
        extra = random.Random(620).choices(native, k=882)
    else:
        for j, r in enumerate(split[336:]):
            extra.append(prepare(r))
            if j % 100 == 0:
                print(mode, "loaded", j, flush=True)
    assert len(extra) == 882 and len(native) == 336
    pop = np.vstack([p.x for p in native])
    net = graph.Graph(pop.shape[1])
    net.mean.copy_(torch.from_numpy(pop.mean(0)))
    net.std.copy_(torch.from_numpy(pop.std(0).clip(0.01)))
    best = -1
    hist = []
    total = 0
    for phase, rows, epochs, lr in [
        ("warm", extra, 2, 0.00145),
        ("tune", native, 24, 0.00155),
    ]:
        if mode == "g-original" and phase == "tune":
            rows = [prepare(r, False) for r in split[:336]]
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.025)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
        for epoch in range(1, epochs + 1):
            start = time.monotonic()
            rng = random.Random(seed + epoch)
            order = sorted(rows, key=lambda r: len(r.x) + rng.random() * 20)
            batches = [order[i : i + 8] for i in range(0, len(rows), 8)]
            rng.shuffle(batches)
            losses = []
            net.train()
            partial = phase == "warm"
            for batch in batches:
                x, q, pad, t = graph.collate(batch)
                # Pretraining uses location and print only for both arms. Blank transcripts are not words.
                if partial or rng.random() < 0.18:
                    x[:, :, :120] = net.mean[:120]
                    x[:, :, 138:-82] = net.mean[138:-82]
                pred = net(x, q, pad)
                value = graph.objective(pred, t, pad, partial)
                if not value.isfinite():
                    raise ValueError("invalid loss")
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                total += 1
                losses.append(value.item())
            sched.step()
            net.eval()
            metric = {} if partial else evaluate(net, dev)
            if not partial:
                score = metric["question"] + metric["instruction"]
                if score > best:
                    torch.save(net.state_dict(), dest / "best.pt")
                    best = score
            entry = dict(
                phase=phase,
                epoch=epoch,
                steps=total,
                seconds=time.monotonic() - start,
                loss=float(np.mean(losses)),
                **metric,
            )
            hist.append(entry)
            save(dest / "history.json", hist)
            print(mode, entry, flush=True)
        if phase == "warm":
            torch.save(net.state_dict(), dest / "warm.pt")
    save(
        dest / "done.json",
        {
            "train": keys("full"),
            "validation": keys("val"),
            "extra": [p.key for p in extra],
            "epochs": [2, 24],
            "steps": total,
            "model": sha(dest / "best.pt"),
            "labels": sha(BASE / "train.json"),
            "seed": seed,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["g-repeat", "g-transfer", "g-original"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.mode, args.seed)
