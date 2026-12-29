"""Online negative mining for the line-to-box generator itself. No detector inputs."""

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from crossfit import lines as L
from hardmine import BASE
from scripts.math_split import keys, read
from stage2.evaluate import save
from stage2.train import measure


def hard_loss(output, targets, mask):
    """Hard distractors for Q starts, Q membership and boundaries linking adjacent Qs."""
    scores, _, edge = output
    y, owner, _, _ = targets
    s = scores[:, :, 0]
    t = y[:, :, 0]
    neg = (t == 0) & ~mask[..., None]
    # Up to 2 false starts per true start, at least 2 if available.
    count = (t.sum(1) * 2).long().clamp(min=2)
    order = s.detach().masked_fill(~neg, -torch.inf).argsort(dim=1, descending=True)
    keep = neg & (order.argsort(dim=1) < count[:, None, :])
    # Balance with all positives. Do not reward a blanket reduction in confidence.
    pos = t.bool() & ~mask[..., None]
    penalty = F.softplus(s[keep]).sum() / keep.sum().clamp_min(1)
    positive = F.softplus(-s[pos]).sum() / pos.sum().clamp_min(1)
    i, j = pos[:, :, 0].nonzero(as_tuple=True)
    links = edge[i, j, 0, 4]
    other = (owner[i, :, 0] != owner[i, j, 0, None]) & ~mask[i]
    indices = (
        links.detach()
        .masked_fill(~other, -torch.inf)
        .topk(min(3, s.size(1)), 1)
        .indices
    )
    hard = other.gather(1, indices)
    link = F.softplus(links.gather(1, indices)[hard]).sum() / hard.sum().clamp_min(1)
    return 0.12 * (penalty + positive) + 0.09 * link, int(keep.sum()), int(hard.sum())


def extra(tag):
    ids = read(BASE / "pool.json")[tag]
    assert set(ids).isdisjoint(keys("test") + keys("val") + keys("full"))
    rows = []
    for k in ids:
        d = read(BASE / f"prepared/{k}.json")
        p = L.encode(d["lines"], d["width"], d["height"])
        p.g = np.asarray(d["targets"])
        rows.append(p)
    return ids, rows


def fit(arm, seed=42, epochs=32):
    out = BASE / f"{arm}-{seed}"
    if (out / "done.json").is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    ids = keys("full")
    rows = [L.training(k) for k in ids]
    add_ids, more = [], []
    if "repeat" in arm:
        add_ids = ids.copy()
        more = [L.Page(p.x, p.q, p.g[p.g[:, 4] < 2]) for p in rows]
    if "recover" in arm:
        add_ids, more = extra("recover")
    if "transfer" in arm:
        a, b = extra("transfer")
        add_ids += a
        more += b
    dev = sorted([L.training(k) for k in keys("val")], key=lambda p: len(p.x))
    data = np.vstack([p.x for p in rows])
    net = L.Pointer(data.shape[-1])
    net.mean.copy_(torch.tensor(data.mean(0)))
    net.std.copy_(torch.tensor(data.std(0).clip(0.01)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        samples = []
        for a in rows:
            if rng.random() < 0.30:
                b = rng.choice(rows)
                if b is not a and len(a.x) + len(b.x) < 152:
                    a = L.compose(a, b, rng)
            samples.append(a)
        samples.sort(key=lambda r: len(r.x) + rng.random() * 20)
        batches = [samples[j : j + 8] for j in range(0, len(samples), 8)]
        rng.shuffle(batches)
        losses = []
        ns = nl = 0
        # Extra pages only supervise Q and instruction. Never teach an ignored slot as background.
        added = 0
        if more and epoch <= 24:
            pool = random.Random(seed * 100 + epoch)
            subs = pool.sample(more, min(49, len(more)))
            if len(subs) < 49:
                subs += pool.choices(more, k=49 - len(subs))
            subs.sort(key=lambda p: len(p.x))
            extra_batches = [subs[i : i + 8] for i in range(0, len(subs), 8)]
            for block in extra_batches:
                batches.insert(pool.randrange(len(batches) + 1), block)
                added += len(block)
        aux = {id(v) for v in more}
        for pages in batches:
            x, q, mask = L.batch(pages)
            targets = [
                pad_sequence(
                    list(a), batch_first=True, padding_value=-1 if i == 1 else 0
                )
                for i, a in enumerate(
                    zip(*(L.make_labels(p) for p in pages), strict=True)
                )
            ]
            output = net(x, q, mask)
            if id(pages[0]) in aux:
                assert all(id(p) in aux for p in pages)
                output = tuple(v[:, :, :2] for v in output)
                targets = [v[:, :, :2] for v in targets]
            loss = L.loss_fn(output, targets, mask)
            if epoch > 4 and "hard" in arm:
                h, m, l = hard_loss(output, targets, mask)
                loss = loss + h * min(1, (epoch - 4) / 4)
                ns += m
                nl += l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            losses.append(loss.item())
        sched.step()
        net.eval()
        pred = [
            arr for i in range(0, len(dev), 8) for arr in L.predict(net, dev[i : i + 8])
        ]
        metrics = measure([(a, p.g) for a, p in zip(pred, dev, strict=True)])
        score = metrics["question"] + metrics["instruction"]
        if score > best:
            best = score
            torch.save(net.state_dict(), out / "best.pt")
        history.append(
            dict(
                epoch=epoch,
                extra=added,
                steps=len(batches),
                loss=np.mean(losses).item(),
                mined=ns,
                links=nl,
                **metrics,
            )
        )
        save(out / "history.json", history)
        print(arm, seed, history[-1], flush=True)
    save(
        out / "done.json",
        {
            "train": ids,
            "supplement": add_ids,
            "epochs": epochs,
            "seed": seed,
            "arm": arm,
        },
    )


def load(tag):
    state = torch.load(BASE / tag / "best.pt", map_location="cpu", weights_only=True)
    net = L.Pointer(len(state["mean"]))
    net.load_state_dict(state)
    return net.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "arms",
        nargs="+",
        choices=["control", "hard", "hard-repeat", "hard-recover", "hard-transfer"],
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(2)
    for arm in args.arms:
        fit(arm, args.seed)
