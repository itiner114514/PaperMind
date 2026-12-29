"""Matched 1280-scale experiments, with every CC training page visited before selection."""

import argparse
import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from crossfit.folds import OUT
from papermind.document import sha
from scripts.math_split import keys, read
from stage2.evaluate import save
from stage2.train import measure, truth
from unify import BASE
from unify.model import MODES, Layout, labels, loss, predict
from unify.project import PROJECTION


@dataclass
class Sample:
    key: str
    x: torch.Tensor
    w: int
    h: int
    g: np.ndarray | None = None
    t: tuple | None = None


def xread(k):
    return torch.from_numpy(np.load(BASE / f"reduced/{k}.npy"))


def devset(split):
    if split == "test" and not (BASE / "sealed.json").exists():
        raise ValueError("unsealed")
    a = []
    for k in keys(split):
        d = read(OUT / f"lines/{k}.json")
        a.append(Sample(k, xread(k), d["width"], d["height"], truth(k)))
    b = []
    for r in read(BASE / f"cc-{split}.json"):
        w, h = r["width"], r["height"]
        gt = np.array(r["bboxes"]) / [w, h, w, h]
        b.append(
            Sample(
                r["page_id"], xread(r["page_id"]), w, h, np.c_[gt, np.zeros(len(gt))]
            )
        )
    return a, b


def training(mode):
    data = read(BASE / "train.json")["rows"]
    src, aux = [], []
    for row in data:
        if mode == "repeat" and not row["mask"][1]:
            continue
        k = row["id"]
        rec = Sample(k, xread(k), row["width"], row["height"], t=labels(row, mode))
        (src if row["mask"][1] else aux).append(rec)
    assert [s.key for s in src] == keys("full")
    if mode == "repeat":
        rng = random.Random(500)
        for r in rng.choices(src, k=882):
            t, _, m, role = r.t
            aux.append(
                Sample(
                    r.key,
                    r.x,
                    r.w,
                    r.h,
                    t=(t, torch.tensor([1.0, 0.0, 0.0, 0.0]), m, role),
                )
            )
    assert len(aux) == 882
    return src, aux


def stack(batch):
    return torch.stack([s.x for s in batch]).contiguous(
        memory_format=torch.channels_last
    )


@torch.inference_mode()
def observe(model, cpu, rows, device, whole=False):
    pred = []
    for start in range(0, len(rows), 12):
        group = rows[start : start + 12]
        o = model(stack(group).to(device))[0].cpu()
        pred.extend(
            [predict(cpu, v, s.w, s.h, whole) for v, s in zip(o, group, strict=True)]
        )
    return measure([(b, r.g) for b, r in zip(pred, rows, strict=True)])


def schedule(n, seed, epoch):
    # 3 consecutive passes over the supplemental set in 12 epochs, six final math-only epochs.
    if epoch > 12:
        return []
    ids = list(range(n))
    random.Random(seed + 123 * (1 + (epoch - 1) // 4)).shuffle(ids)
    return np.array_split(ids, 4)[(epoch - 1) % 4].tolist()


def fit(mode, device="mps", seed=42):
    dest = BASE / (mode if seed == 42 else f"{mode}{seed}")
    if (dest / "done.json").exists():
        return
    dest.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    print(mode, "prepare", flush=True)
    src, extra = training(mode)
    local, ext = devset("val")
    epochs = 18
    model = Layout().to(device)
    cpu = Layout().eval()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00185, weight_decay=0.024)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    best = -1
    history = []
    visits = np.zeros(882, dtype=int)
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        ix = schedule(len(extra), seed, epoch)
        visits[ix] += 1
        batchset = src + [extra[i] for i in ix]
        rng.shuffle(batchset)
        costs = []
        for j in range(0, len(batchset), 12):
            rows = batchset[j : j + 12]
            x = stack(rows).to(device)
            t = [
                torch.stack(arr).to(device)
                for arr in zip(*(r.t for r in rows), strict=True)
            ]
            value = loss(model, model(x), *t)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            costs.append(value.detach())
        sched.step()
        model.eval()
        cpu.load_state_dict(model.state_dict())
        a = observe(model, cpu, local, device)
        b = observe(model, cpu, ext, device, mode == "hierarchy")
        # Native metric selected on math only. External labels never control the primary checkpoint.
        if epoch >= 4 and a["mAP50"] > best:
            assert visits.min() > 0
            best = a["mAP50"]
            torch.save(cpu.state_dict(), dest / "best.pt")
        history.append(
            dict(
                epoch=epoch,
                cost=torch.stack(costs).mean().item(),
                extra=len(ix),
                steps=len(costs),
                seen=int((visits > 0).sum()),
                sec=time.monotonic() - start,
                external=b["question"],
                **a,
            )
        )
        save(dest / "history.json", history)
        print(
            mode,
            epoch,
            *(
                round(history[-1][k], 4)
                for k in [
                    "cost",
                    "mAP50",
                    "question",
                    "instruction",
                    "response_slot",
                    "external",
                    "sec",
                ]
            ),
            flush=True,
        )
    assert all(visits == 3)
    save(
        dest / "done.json",
        {
            "mode": mode,
            "seed": seed,
            "train": [p.key for p in src],
            "extra": [p.key for p in extra],
            "visits": visits.tolist(),
            "epochs": epochs,
            "labels": sha(BASE / "train.json"),
            "projection": sha(PROJECTION),
            "model": sha(dest / "best.pt"),
        },
    )


def load(name):
    net = Layout()
    net.load_state_dict(
        torch.load(BASE / name / "best.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("modes", nargs="+", choices=MODES)
    arg.add_argument("--seed", type=int, default=42)
    arg.add_argument("--device", default="mps")
    args = arg.parse_args()
    torch.set_num_threads(2)
    for tag in args.modes:
        fit(tag, args.device, args.seed)
