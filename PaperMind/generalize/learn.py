"""Fit contextual scoring with explicit parent and spatial inclusion targets."""

import argparse
import json
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from generalize.cache import page
from generalize.detector import SIZES, WORK
from generalize.elements import RelationNet, view
from papermind.document import sha
from papermind.structure import area, intersection, load_net, overlap
from scripts.math_split import LOCK, RUN, SRC, keys, read
from stage2.refine import adjust
from stage2.train import measure, supervision
from stage2.train import page as old_page

TYPES = ["Question", "Instruction", "ResponseSlot", "Figure"]


def annotations(k):
    return [
        e
        for e in read(SRC / f"{k}.json")["gt"]["elements"]
        if e["element_type"] in TYPES
    ]


def ground(entries):
    return np.array(
        [
            [*(np.array(e["bbox"]) / 1000), TYPES.index(e["element_type"])]
            for e in entries
        ],
        float,
    )


def labels(graph, entries):
    g = ground(entries)
    p = graph.proposals
    t = supervision(p, g)
    matrix = overlap(p[:, :4], g[:, :4]) * (p[:, 5, None] == g[None, :, 4])
    best = matrix.argmax(1)
    valid = (p[:, 5] < 2) & (matrix.max(1) >= 0.28)
    ids = {e["element_id"]: i for i, e in enumerate(entries)}
    parent = np.array([ids.get(e.get("parent_id"), -1) for e in entries])
    elems = graph.elements
    cov = intersection(elems[:, :4], g[:, :4]) / area(elems[:, :4])[:, None]
    iou = overlap(elems[:, :4], g[:, :4])
    owner = np.full(len(elems), -1)
    # Text line ownership is a weak label. Slot and figure ownership is read
    # only after matching a prediction to a ground-truth element of that type.
    vote = cov + 0.06 * ((g[None, :, 4] >= 2) & (cov >= 0.8))
    src = vote.argmax(1)
    line = (elems[:, 5] == 0) & (vote.max(1) >= 0.55)
    if len(g) > 1:
        line &= vote.max(1) - np.partition(vote, -2, axis=1)[:, -2] > 0.04
    owner[line] = np.where(g[src[line], 4] < 2, src[line], parent[src[line]])
    for tag in [1, 2]:
        scores = iou * (g[None, :, 4] == tag + 1)
        match = (elems[:, 5] == tag) & (scores.max(1) >= 0.5)
        owner[match] = parent[scores[match].argmax(1)]
    dest = graph.edges
    positive = owner[dest] == best[:, None]
    inside = cov[dest, best[:, None]] >= 0.55
    y = np.stack((positive, positive & inside), -1).astype("float32")
    y[~valid[:, None] | (owner[dest] < 0)] = -1
    return t, torch.from_numpy(y), g[g[:, 4] < 3]


def dataset(name, ids, structure):
    out = []
    for k in ids:
        if name == "cold":
            data = old_page(k, "cold", 896)
        elif name == "previous":
            data = old_page(k, "base", 1280)
        else:
            data = page(name, k)
        graph = view(*data, structure)
        if graph is None:
            raise ValueError(k)
        y, e, g = labels(graph, annotations(k))
        out.append((graph.x, graph.z, y, e, graph.proposals, g))
    return out


def corrected(b, q, d):
    strength = np.choose(b[:, 5].astype(int), [0.60, 0.65, 0.32])
    beta = np.choose(b[:, 5].astype(int), [0.9, 0.8, 0.25])[:, None]
    return adjust(b, q, d, strength, beta, 1.35)


@torch.inference_mode()
def validate(net, dev):
    net.eval()
    pages = []
    totals = np.zeros((2, 3))
    for x, z, y, e, b, g in dev:
        out, d, r = net(x[None], z[None], torch.zeros((1, len(x)), dtype=torch.bool))
        result = corrected(b, out[0].sigmoid().numpy(), d[0].numpy())
        pages.append((result, g))
        found = (r[0] > 0) & (e >= 0)
        gold = e == 1
        totals += np.stack(
            [
                (found & gold).sum((0, 1)).numpy(),
                found.sum((0, 1)).numpy(),
                gold.sum((0, 1)).numpy(),
            ],
            1,
        )
    f1 = 2 * totals[:, 0] / totals[:, 1:].sum(1).clip(1)
    return {**measure(pages), "edgeF1": f1.tolist()}


def fit(train, dev, folder, seed, epochs):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    net = RelationNet(train[0][0].shape[-1], train[0][1].shape[-1])
    x = torch.cat([r[0] for r in train])
    net.mean.copy_(x.mean(0))
    net.std.copy_(x.std(0).clamp(min=0.01))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.025)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00010)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        net.train()
        order = sorted(train, key=lambda r: len(r[0]) + rng.random() * 32)
        batches = [order[j : j + 8] for j in range(0, len(order), 8)]
        rng.shuffle(batches)
        losses = []
        for records in batches:
            x, z, y, e = [
                pad_sequence(
                    [r[i] for r in records],
                    batch_first=True,
                    padding_value=-1 if i == 3 else 0,
                )
                for i in range(4)
            ]
            pad = (
                torch.arange(x.shape[1])[None, :]
                >= torch.tensor([len(r[0]) for r in records])[:, None]
            )
            logits, deltas, edges = net(x, z, pad)
            prob_loss = F.binary_cross_entropy_with_logits(
                logits[~pad], y[:, :, :2][~pad], reduction="none"
            )
            pos = (y[:, :, 1] >= 0.35) & ~pad
            reg = (
                F.smooth_l1_loss(deltas[pos], y[:, :, 2:][pos], beta=0.08)
                if pos.any()
                else deltas.sum() * 0
            )
            mask = e >= 0
            rel = (
                F.binary_cross_entropy_with_logits(edges[mask], e[mask])
                if mask.any()
                else edges.sum() * 0
            )
            loss = (
                prob_loss[:, 0].mean()
                + 0.35 * prob_loss[:, 1].mean()
                + 1.8 * reg
                + 0.23 * rel
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses.append([loss.item(), reg.item(), rel.item()])
        scheduler.step()
        metrics = validate(net, dev)
        rec = {"epoch": epoch, "loss": np.mean(losses, 0).tolist(), **metrics}
        history.append(rec)
        if metrics["mAP50"] > best:
            torch.save(net.state_dict(), folder / f"net{seed}.pt")
            best = metrics["mAP50"]
        (folder / f"net{seed}.json").write_text(json.dumps(history, indent=2))
        print(folder.name, seed, rec, flush=True)


def train(tag, seeds, epochs):
    dest = WORK / f"graph-{tag}"
    dest.mkdir(exist_ok=False)
    structure = load_net(RUN / "full/structure.pt")
    full = keys("full")
    held = sorted(set(full) - set(keys("cold")))
    assert len(held) == 306 and not set(full) & set(keys("test") + keys("val"))
    data = dataset(tag, full, structure) + dataset("cold", held, structure)
    dev = dataset(tag, keys("val"), structure)
    config = {
        "tag": tag,
        "full": full,
        "holdout": held,
        "dev": keys("val"),
        "manifest": sha(LOCK),
        "seeds": seeds,
        "epochs": epochs,
        "proposals": sum(len(r[0]) for r in data),
        "supervisedEdges": sum(int((r[3][:, :, 0] >= 0).sum()) for r in data),
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    print(tag, config["proposals"], config["supervisedEdges"], flush=True)
    for seed in seeds:
        fit(data, dev, dest, seed, epochs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=[*SIZES, "previous"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--epochs", type=int, default=18)
    args = p.parse_args()
    torch.set_num_threads(2)
    train(args.tag, args.seeds, args.epochs)
