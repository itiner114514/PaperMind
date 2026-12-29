"""A separate stride-eight ResNet page detector trained without teacher labels."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from crossfit.dense import GridNet, Residual, block, decode, loss, target, transform
from crossfit.folds import OUT, SIDE
from crossfit.vision import geometry
from papermind.document import sha
from scripts.math_split import keys
from stage2.evaluate import save
from stage2.replay import prefetch
from stage2.train import measure, truth

DIR = OUT / "detail"
WEIGHT = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
HASH = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
STRIDE = 8
R = SIDE // STRIDE


def raster(im):
    h, w = im.shape[:2]
    rw, rh, x, y = geometry(w, h)
    canvas = np.full((SIDE, SIDE, 3), 114, dtype=np.uint8)
    canvas[y : y + rh, x : x + rw] = cv2.resize(im, (rw, rh))[:, :, ::-1]
    return canvas


class DetailNet(nn.Module):
    coords = GridNet.coords

    def __init__(self, pretrained=False):
        super().__init__()
        if pretrained:
            assert sha(WEIGHT) == HASH
        m = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.early = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        for p in self.early.parameters():
            p.requires_grad_(False)
        self.stage2 = m.layer2
        self.stage3 = m.layer3
        self.stage4 = m.layer4
        self.low = nn.Sequential(block(512, 96, 1), Residual(96))
        self.middle = nn.Sequential(block(256, 96, 1))
        self.up = nn.Sequential(block(192, 96), Residual(96), block(96, 64, 1))
        self.skip = block(128, 48, 1)
        self.out = nn.Sequential(block(112, 56), Residual(56), nn.Conv2d(56, 18, 1))
        self.register_buffer(
            "base", torch.tensor([[46.0, 9.0], [28.0, 4.0], [9.0, 5.0]])
        )
        with torch.no_grad():
            self.out[-1].bias.view(3, 6)[:, 0] = -4.6

    def forward(self, x):
        x = (x.float() - 114) / 58
        z = self.stage2(self.early(x.permute(0, 3, 1, 2)))
        mid = self.stage3(z)
        low = self.low(self.stage4(mid))
        h = self.up(
            torch.cat([self.middle(mid), F.interpolate(low, scale_factor=2)], 1)
        )
        pred = self.out(torch.cat([self.skip(z), F.interpolate(h, scale_factor=2)], 1))
        return pred.view(len(x), 3, 6, R, R).permute(0, 1, 3, 4, 2)


def sample(row, rng):
    im, w, h, g = row
    scale, offset = transform(w, h)
    box = (g[:, :4] * scale + offset) * 16
    # Independent axis rescaling, shifts and exposure changes keep font strokes intact.
    s = rng.uniform(0.8, 1.12, 2)
    off = SIDE * ((1 - s) / 2 + rng.uniform(-0.055, 0.055, 2))
    M = np.c_[np.diag(s), off]
    img = cv2.warpAffine(im, M, (SIDE, SIDE), borderValue=(114, 114, 114))
    img = cv2.convertScaleAbs(
        img, alpha=rng.uniform(0.75, 1.18), beta=rng.uniform(-15, 15)
    )
    b = box * np.tile(s, 2) + np.tile(off, 2)
    clipped = b.clip(0, SIDE)
    keep = ((clipped[:, 2:] - clipped[:, :2]) >= (b[:, 2:] - b[:, :2]) * 0.65).all(1)
    t = target(np.c_[clipped[keep] / STRIDE, g[keep, 4]], side=R)
    return img, t


def load():
    model = DetailNet()
    model.load_state_dict(
        torch.load(DIR / "best.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


@torch.inference_mode()
def infer(model, images, device="cpu"):
    values = model(torch.from_numpy(np.stack([r[0] for r in images])).to(device)).cpu()

    class Decoder:
        coords = GridNet.coords
        base = model.base.cpu()

    return [
        decode(Decoder(), o, row[1], row[2], factor=2)
        for o, row in zip(values, images, strict=True)
    ]


def read_rows(ids):
    return [(raster(im), im.shape[1], im.shape[0], truth(k)) for k, im in prefetch(ids)]


def train(epochs):
    if DIR.exists():
        raise FileExistsError(DIR)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = DetailNet(pretrained=True).to("mps")
    rows = read_rows(keys("full"))
    val = read_rows(keys("val"))
    DIR.mkdir()
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if n.startswith("stage")],
            "lr": 0.00016,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not n.startswith(("stage", "early"))
            ],
            "lr": 0.0015,
        },
    ]
    opt = torch.optim.AdamW(groups, weight_decay=0.018)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00001)
    hist = []
    best = -1
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        model.early.eval()
        rng.shuffle(rows)
        losses = []
        for i in range(0, len(rows), 4):
            pairs = [sample(row, rng) for row in rows[i : i + 4]]
            im = torch.from_numpy(np.stack([v[0] for v in pairs])).to("mps")
            t = torch.stack([v[1] for v in pairs]).to("mps")
            value = loss(model, model(im), t)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(value.item())
            if i % 84 == 0:
                print(epoch, i, losses[-1], time.time() - start, flush=True)
        sched.step()
        model.eval()
        pred = [
            a
            for j in range(0, len(val), 4)
            for a in infer(model, val[j : j + 4], "mps")
        ]
        metrics = measure([(b, row[3]) for b, row in zip(pred, val, strict=True)])
        if metrics["mAP50"] > best:
            best = metrics["mAP50"]
            torch.save(
                {n: p.cpu() for n, p in model.state_dict().items()}, DIR / "best.pt"
            )
        hist.append(
            {
                "epoch": epoch,
                "seconds": time.time() - start,
                "loss": float(np.mean(losses)),
                **metrics,
            }
        )
        print(hist[-1], flush=True)
        save(DIR / "history.json", hist)
    save(
        DIR / "done.json",
        {"train": keys("full"), "val": keys("val"), "init": HASH, "epochs": epochs},
    )


def cache(split):
    if split == "test":
        from crossfit.evaluate import check

        check()
    ids = keys("test") if split == "test" else keys("full") + keys("val")
    net = load().to("mps")
    folder = OUT / "pred" / "detail"
    folder.mkdir(exist_ok=True, parents=True)
    digest = sha(DIR / "best.pt")
    for k, im in prefetch(ids):
        box = infer(net, [(raster(im), im.shape[1], im.shape[0])], "mps")[0]
        save(folder / f"{k}.json", {"hash": digest, "boxes": box.tolist()})


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "dev", "test"])
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()
    if args.action == "train":
        train(args.epochs)
    else:
        cache(args.action)
