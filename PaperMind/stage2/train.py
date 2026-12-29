"""Stage-two training. Detector candidates are cached, not recomputed from labels."""

import argparse
import json
import random
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from papermind.document import sha
from papermind.structure import KINDS, overlap
from scripts.math_split import CLASSES, LOCK, RUN, annotations, keys, read
from scripts.score_math import ap50, match
from stage2.cache import WEIGHTS, WORK, folder
from stage2.refine import Refiner, adjust, candidates, encode, predict


@lru_cache
def fingerprint(path):
    return sha(path)


def page(k, name, size=896):
    rec = read(folder(name, size) / f"{k}.json")
    assert rec["hash"] == fingerprint(WEIGHTS[name])
    w, h = rec["width"], rec["height"]
    tag = "cold" if name == "cold" else "full"
    ocr = read(RUN / tag / "lines" / f"{k}.json")
    assert ocr["head"] == read(RUN / "lock.json")["models"][tag]["recognitionHead"]
    return candidates(rec["boxes"], w, h), ocr["lines"], w, h


def truth(k):
    gt = np.array(
        [[*e["bbox"], list(CLASSES).index(e["element_type"])] for e in annotations(k)],
        float,
    )
    gt[:, :4] /= 1000
    return gt


def supervision(b, g):
    iou = overlap(b[:, :4], g[:, :4])
    iou[b[:, 5, None] != g[None, :, 4]] = 0
    q = iou.max(1)
    target = g[iou.argmax(1), :4]
    wh = b[:, 2:4] - b[:, :2]
    delta = (target - b[:, :4]) / np.tile(wh, 2).clip(0.0001)
    return torch.tensor(
        np.c_[q >= 0.5, q, delta.clip(-0.45, 0.45)], dtype=torch.float32
    )


def examples(name, ids):
    rows = []
    for k in ids:
        b, lines, w, h = page(k, name)
        if len(b) == 0:
            continue
        x = encode(b, lines, w, h)
        g = truth(k)
        rows.append((x, supervision(b, g), b, g))
    return rows


def measure(batch):
    counts = np.zeros(3, dtype=int)
    ap = [[], [], []]
    for b, g in batch:
        hits = match(b, g)
        counts += np.bincount(g[:, 4].astype(int), minlength=3)
        for j, v in enumerate(b):
            ap[int(v[5])].append((v[4], int(j in hits)))
    scores = [ap50(a, n) for a, n in zip(ap, counts, strict=True)]
    return dict(mAP50=float(np.mean(scores)), **dict(zip(KINDS, scores, strict=True)))


def fit(rows, dev, seed, path, epochs):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pop = torch.cat([row[0] for row in rows])
    net = Refiner(pop.size(1))
    net.mean.copy_(pop.mean(0))
    net.std.copy_(pop.std(0).clamp(min=0.01))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=0.0001
    )
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        # Length bucketing limits quadratic attention padding.
        order = sorted(rows, key=lambda r: len(r[0]) + rng.random() * 36)
        batches = [order[i : i + 10] for i in range(0, len(order), 10)]
        rng.shuffle(batches)
        for batch in batches:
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
            total = loss[:, 0].mean() + 0.4 * loss[:, 1].mean() + 2.0 * reg
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses.append([total.item(), reg.item()])
        schedule.step()
        net.eval()
        metrics = measure([(adjust(b, *predict([net], x)), g) for x, y, b, g in dev])
        entry = dict(epoch=epoch, loss=np.mean(losses, 0).tolist(), **metrics)
        history.append(entry)
        if metrics["mAP50"] > best:
            best = metrics["mAP50"]
            torch.save(net.state_dict(), path.with_suffix(".pt"))
        path.with_suffix(".json").write_text(json.dumps(history, indent=2))
        print(path.name, entry, flush=True)


def train(mode, seeds, epochs):
    full = keys("full")
    held = sorted(set(full) - set(keys("cold")))
    assert len(held) == 306 and set(full).isdisjoint(keys("val") + keys("test"))
    assert not set(held).intersection(keys("cold"))
    dest = WORK / mode
    dest.mkdir(exist_ok=False)
    groups = {
        "mixed": {"cold": held, "base": full},
        "holdout": {"cold": held},
        "in_sample": {"base": full},
    }[mode]
    data = []
    for name, ids in groups.items():
        data += examples(name, ids)
    dev = examples("base", keys("val"))
    config = {
        "manifest": sha(LOCK),
        "groups": groups,
        "seeds": seeds,
        "epochs": epochs,
        "proposals": sum(len(r[2]) for r in data),
        "positive": int(sum(r[1][:, 0].sum() for r in data)),
        "validation": keys("val"),
        "weights": {name: sha(WEIGHTS[name]) for name in groups},
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    print(mode, config["proposals"], config["positive"], flush=True)
    for seed in seeds:
        fit(data, dev, seed, dest / f"net{seed}", epochs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["mixed", "holdout", "in_sample"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--epochs", type=int, default=18)
    args = p.parse_args()
    torch.set_num_threads(2)
    train(args.mode, args.seeds, args.epochs)
