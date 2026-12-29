"""Train a slot linker independent of text recognition. Development only, no test access."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from curation.review import WORK
from papermind.document import sha
from papermind.pipeline import verify
from papermind.structure import KINDS, area, intersection
from scripts.math_split import keys, read
from scripts.score_math import match, rate
from stage2.evaluate import save
from stage2.train import truth
from unify.evaluate import check
from unify.link_eval import targets
from unify.observe import TAGS, load, options
from unify.runtime import combine, resolve


def features(boxes):
    i = np.flatnonzero(boxes[:, 4] == 2)
    j = np.flatnonzero(boxes[:, 4] == 0)
    u = boxes[i, :4]
    v = boxes[j, :4]
    a = u[:, None, :]
    b = v[None, :, :]
    ca = (a[..., :2] + a[..., 2:]) / 2
    cb = (b[..., :2] + b[..., 2:]) / 2
    w = (a[..., 2:] - a[..., :2]).clip(0.002)
    h = (b[..., 2:] - b[..., :2]).clip(0.002)
    inter = intersection(u, v)
    f = [
        (ca - cb) / h,
        (ca - cb) / w,
        (ca - cb) * 20,
        (a[..., :2] - b[..., 2:]) * 25,
        (a[..., 2:] - b[..., :2]) * 25,
        (a - b) * 25,
        w / h,
        w + 0 * h,
        h + 0 * w,
    ]
    x = np.concatenate(f, -1)
    gap = np.maximum(a[..., :2] - b[..., 2:], b[..., :2] - a[..., 2:]).clip(0)
    d = gap[:, :, 0] * 1.3 + gap[:, :, 1] + abs(ca[:, :, 1] - cb[:, :, 1]) * 0.35
    cov = inter / area(u)[:, None]
    extra = np.stack(
        [cov, inter / area(v)[None, :], d * 10, (d - d.min(1, keepdims=True)) * 40], 2
    )
    return (
        torch.from_numpy(
            np.concatenate([np.arcsinh(x), np.arcsinh(abs(x)), extra], 2).astype(
                "float32"
            )
        ),
        i,
        j,
    )


def network(n):
    return nn.Sequential(
        nn.Linear(n, 48),
        nn.SiLU(),
        nn.Dropout(0.12),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )


def fit():
    rng = np.random.default_rng(73)
    torch.manual_seed(73)
    examples = []
    y = []
    rows = read(WORK / "train.json")["rows"][:336]
    assert [r["id"] for r in rows] == keys("full")
    for r in rows:
        items = r["items"]
        for t in range(3):
            g = np.array([[*e["original"], e["c"]] for e in items])
            for k, e in enumerate(items):
                if "repair_slot" in e["actions"]:
                    g[k, :4] = e["box"]
            if not (g[:, 4] == 0).any():
                continue
            jitter = (
                rng.normal(size=g[:, :4].shape)
                * (0.0 if t == 0 else 0.11)
                * np.tile(g[:, 2:4] - g[:, :2], (1, 2))
            )
            g[:, :4] += jitter.clip(-0.015, 0.015)
            x, slots, qs = features(g)
            for z, k in enumerate(slots):
                idx = next(
                    (
                        n
                        for n, j in enumerate(qs)
                        if items[j]["id"] == items[k]["parent"]
                    ),
                    None,
                )
                if idx is None:
                    continue
                examples.append(x[z])
                y.append(idx)
    n = examples[0].shape[1]
    model = network(n)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
    x = pad_sequence(examples, batch_first=True)
    valid = (
        torch.arange(x.shape[1])[None, :]
        < torch.tensor([len(t) for t in examples])[:, None]
    )
    y = torch.tensor(y)
    for _ in range(14):
        for ix in torch.randperm(len(x)).split(256):
            logits = model(x[ix]).squeeze(-1).masked_fill(~valid[ix], -1e4)
            loss = nn.functional.cross_entropy(logits, y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    torch.save(
        {"state": model.state_dict(), "n": n, "label_digest": sha(WORK / "train.json")},
        WORK / "parent.pt",
    )
    return model.eval()


@torch.no_grad()
def propose(model, g):
    if not (g[:, 4] == 0).any() or not (g[:, 4] == 2).any():
        return []
    x, slots, qs = features(g)
    scores = model(x).squeeze(-1)
    vals, idx = scores.softmax(1).max(1)
    return [(int(k), int(qs[idx[h]]), float(vals[h])) for h, k in enumerate(slots)]


def evaluate(model):
    d = check()
    simple = options(TAGS)
    ctr = {tag: np.zeros(3, int) for tag in ["free", "primary"]}
    for k in keys("val"):
        vals = load(k, TAGS)
        g = truth(k)
        edges = targets(k)
        for tag, v in ctr.items():
            a = combine([resolve(vals, simple[t]) for t in d["specs"][tag]])[0]
            a = a[a[:, 4] >= np.array(d["cuts"][tag])[a[:, 5].astype(int)]]
            hits = match(a, g)
            pairs = propose(model, a[:, [0, 1, 2, 3, 5]])
            v[0] += sum((hits.get(i), hits.get(j)) in edges for i, j, _ in pairs)
            v[1] += len(pairs)
            v[2] += sum(g[i, 4] == 2 for i, _ in edges)
    result = {k: rate(*v.tolist()) for k, v in ctr.items()}
    print(result)
    save(WORK / "val-parent.json", result)


def annotate(path):
    d = verify(path)
    z = torch.load(WORK / "parent.pt", map_location="cpu", weights_only=True)
    net = network(z["n"])
    net.load_state_dict(z["state"])
    records = []
    for page in d.pages:
        nodes = [n for n in page.nodes if n.kind in KINDS]
        g = np.array([[*n.bbox, KINDS.index(n.kind)] for n in nodes], float).reshape(
            -1, 5
        )
        g[:, :4] /= [page.canonical.width, page.canonical.height] * 2
        for i, j, prob in propose(net.eval(), g):
            records.append(
                {
                    "slot": nodes[i].nodeId,
                    "question": nodes[j].nodeId,
                    "conditionalScore": prob,
                    "status": "candidate",
                }
            )
    save(
        path.with_name("parent-candidates.json"),
        {"snapshot": d.snapshotId, "model": sha(WORK / "parent.pt"), "pairs": records},
    )
    print(len(records), "candidates")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--document", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.document:
        annotate(args.document)
    else:
        evaluate(fit())
