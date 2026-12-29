"""Controlled transfer to the original metric with OCR evidence and the reviewed native targets."""

import argparse
import random
import time

import torch
from torch import nn

from crossfit import dense
from crossfit.sources import ocr
from papermind.document import sha
from scripts.math_split import keys, read
from stage2.evaluate import save
from stage2.train import truth
from unify import BASE, model, train

TUNED = ["tuned-unified", "tuned-repeat"]


class TextLayout(model.Layout):
    def __init__(self):
        super().__init__()
        inp = self.stem[1][0]
        new = nn.Conv2d(inp.in_channels + dense.OCR, inp.out_channels, 1, bias=False)
        nn.init.zeros_(new.weight)
        self.stem[1][0] = new


def features(x, text, w, h):
    return torch.cat([x, torch.from_numpy(dense.evidence(text, w, h))], 0)


def sample(k, r=None):
    text, w, h = ocr(k)
    x = features(train.xread(k), text, w, h)
    if r is None:
        return train.Sample(k, x, w, h, g=truth(k))
    # Preserve manual repairs for both groups. No geometric expansion at native evaluation scale.
    items = [
        dict(
            e,
            box=e["box"]
            if {"remove_work", "repair_slot", "printed_review"}.intersection(
                e["actions"]
            )
            else e["original"],
        )
        for e in r["items"]
    ]
    return train.Sample(k, x, w, h, t=model.labels(dict(r, items=items), "unified"))


def load(name):
    net = TextLayout()
    net.load_state_dict(
        torch.load(BASE / name / "best.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


def run(name, device):
    dest = BASE / name
    if (dest / "done.json").exists():
        return
    dest.mkdir(exist_ok=True)
    parent = name.removeprefix("tuned-")
    assert (BASE / parent / "done.json").exists()
    torch.manual_seed(73)
    rng = random.Random(73)
    net = TextLayout()
    source = train.load(parent).state_dict()
    key = "stem.1.0.weight"
    source[key] = torch.cat([source[key], net.state_dict()[key][:, -dense.OCR :]], 1)
    net.load_state_dict(source)
    net = net.to(device)
    cpu = TextLayout().eval()
    rows = read(BASE / "train.json")["rows"][:336]
    batches = [sample(r["id"], r) for r in rows]
    dev = [sample(k) for k in keys("val")]
    epochs = 24
    opt = torch.optim.AdamW(net.parameters(), lr=0.0013, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.000065)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        net.train()
        start = time.monotonic()
        rng.shuffle(batches)
        costs = []
        for j in range(0, len(batches), 12):
            group = batches[j : j + 12]
            x = train.stack(group).to(device)
            t = [
                torch.stack(a).to(device)
                for a in zip(*(s.t for s in group), strict=True)
            ]
            opt.zero_grad(set_to_none=True)
            v = model.loss(net, net(x), *t)
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            costs.append(v.detach())
        sched.step()
        net.eval()
        cpu.load_state_dict(net.state_dict())
        metrics = train.observe(net, cpu, dev, device)
        if metrics["mAP50"] > best:
            best = metrics["mAP50"]
            torch.save(cpu.state_dict(), dest / "best.pt")
        history.append(
            dict(
                epoch=epoch,
                steps=len(costs),
                cost=torch.stack(costs).mean().item(),
                sec=time.monotonic() - start,
                **metrics,
            )
        )
        save(dest / "history.json", history)
        print(
            name,
            epoch,
            *[round(v, 4) for v in metrics.values()],
            round(history[-1]["sec"], 1),
            flush=True,
        )
    save(
        dest / "done.json",
        {
            "train": keys("full"),
            "model": sha(dest / "best.pt"),
            "labels": sha(BASE / "train.json"),
            "source": sha(BASE / parent / "best.pt"),
            "seed": 73,
            "epochs": epochs,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=TUNED)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.name, args.device)
