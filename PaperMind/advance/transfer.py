"""Controlled detector transfer. Each pretraining arm sees 882 pages per epoch.
The 4th (auxiliary figure) class is ignored when absent, never trained as background.
"""

import gc
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.nms import non_max_suppression

from advance import BASE, OLD, OUT, data, keys, read, save, sha
from generalize.augment import knots, warp
from hardmine.evaluate import report, row
from scripts.math_split import SRC
from stage2.refine import candidates
from stage2.train import truth

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
SEED = 137
BATCH = 6


def masked(logits, target, pre):
    v = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    c = torch.arange(4, device=v.device)
    if pre:
        # Trusted teachers supervise only assigned anchor/class pairs, not other locations.
        return v * torch.where(c == 0, 1.0, (target > 0).float() * 0.55)
    return v * (c < 3)


def raster(job):
    r, side, seed, pre = job
    k = r["id"]
    path = (BASE / "cc" if not r["mask"][1] else SRC) / f"{k}.jpg"
    im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    h, w = im.shape[:2]
    assert (w, h) == (r["width"], r["height"]), (k, w, h)
    coords = np.array(
        [
            e["box"]
            if {"remove_work", "printed_review", "repair_slot"}.intersection(
                e["actions"]
            )
            else e["original"]
            for e in r["items"]
            if not pre or e["c"] == 0
        ],
        float,
    ).reshape(-1, 4)
    cls = [e["c"] for e in r["items"] if not pre or e["c"] == 0]
    if pre and r.get("pseudo"):
        coords = np.vstack([coords, np.array(r["pseudo"])[:, :4]])
        cls += [int(v[5]) for v in r["pseudo"]]
    rng = np.random.default_rng(seed)
    ratio = side * rng.uniform(0.845, 1.0) / max(h, w)
    H, W = round(ratio * h), round(ratio * w)
    x, y = int(rng.integers(0, side - W + 1)), int(rng.integers(0, side - H + 1))
    im = cv2.resize(
        im, (W, H), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
    )
    if rng.random() < 0.55:
        im, coords = warp(im, coords, knots(rng, 4, 0.16), knots(rng, 7, 0.22))
    if rng.random() < 0.55:
        grid = rng.uniform(0.71, 1.18, (3, 3)).astype("float32")
        m = cv2.resize(grid, (W, H), interpolation=cv2.INTER_CUBIC)
        im = cv2.multiply(im, cv2.merge([m] * 3), dtype=cv2.CV_8U)
    if rng.random() < 0.18:
        im = cv2.GaussianBlur(im, (3, 3), rng.uniform(0.3, 0.85))
    im = cv2.copyMakeBorder(
        im, y, side - H - y, x, side - W - x, cv2.BORDER_CONSTANT, value=(114,) * 3
    )
    coords = (coords * [W, H, W, H] + [x, y, x, y]) / side
    xywh = np.c_[(coords[:, :2] + coords[:, 2:]) / 2, coords[:, 2:] - coords[:, :2]]
    assert np.isfinite(xywh).all() and (xywh[:, 2:] > 0).all()
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB), xywh, np.asarray(cls)


def batches(rows, side, seed, pre):
    rng = random.Random(seed)
    order = rows.copy()
    rng.shuffle(order)

    def load(j):
        return [
            pool.submit(raster, (r, side, rng.randrange(2**31), pre))
            for r in order[j : j + BATCH]
        ]

    with ThreadPoolExecutor(3) as pool:
        jobs = load(0)
        for j in range(0, len(rows), BATCH):
            items = [p.result() for p in jobs]
            jobs = load(j + BATCH)
            ims, boxes, classes = zip(*items)
            batch = {
                "img": torch.from_numpy(np.stack(ims))
                .permute(0, 3, 1, 2)
                .to(DEV)
                .float()
                / 255.0,
                "bboxes": torch.as_tensor(
                    np.vstack(boxes), dtype=torch.float32, device=DEV
                ),
                "cls": torch.as_tensor(
                    np.concatenate(classes), dtype=torch.float32, device=DEV
                )[:, None],
                "batch_idx": torch.as_tensor(
                    np.repeat(np.arange(len(items)), [len(c) for c in classes]),
                    dtype=torch.float32,
                    device=DEV,
                ),
            }
            yield batch


def valid_imgs(k):
    im = cv2.imread(
        str(SRC / f"{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    h, w = im.shape[:2]
    scale = 1280 / max(w, h)
    W, H = round(w * scale), round(h * scale)
    l, t = (1280 - W) // 2, (1280 - H) // 2
    dst = np.full((1280, 1280, 3), 114, np.uint8)
    dst[t : t + H, l : l + W] = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)[
        :, :, ::-1
    ]
    return k, dst, (w, h, l, t, scale)


@torch.no_grad()
def validate(model, images):
    model.eval()
    rows = []
    for j in range(0, len(images), 4):
        batch = images[j : j + 4]
        inp = (
            torch.from_numpy(np.stack([x[1] for x in batch]))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(DEV)
            .float()
            / 255.0
        )
        det = non_max_suppression(model(inp)[0].cpu(), 0.001, 0.65, nc=4, max_det=300)
        for (k, _, (w, h, l, t, scale)), z in zip(batch, det):
            b = z[z[:, 5] < 3].numpy()
            b[:, :4] = (b[:, :4] - [l, t, l, t]) / scale
            b[:, :4] = b[:, :4].clip(0, [w, h, w, h])
            a = candidates(b, w, h)
            rows.append(row(k, a, np.zeros(len(a)), truth(k)))
    r = report(rows, True)
    return [r["mAP50"], *r["AP50"].values()]


def snapshot(m, path):
    with torch.no_grad():
        state = {n: x.detach().cpu() for n, x in m.state_dict().items()}
        assert all(torch.isfinite(x).all() for x in state.values())
        torch.save(state, path)


def export(path):
    obj = YOLO(OLD)
    obj.model.load_state_dict(
        torch.load(path / "best.pth", map_location="cpu", weights_only=True)
    )
    obj.save(path / "detector.pt")


def fit(tag):
    path = OUT / tag
    path.mkdir(exist_ok=True)
    if (path / "done.json").exists():
        return
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    a, b = data()
    if tag == "pseudo":
        pseudo = read(OUT / "pseudo.json")["labels"]
        for r in b:
            r["pseudo"] = pseudo[r["id"]]
    if tag == "repeat":
        p = random.Random(SEED)
        b = a * 2 + p.sample(a, len(b) - len(a) * 2)
    assert len(b) == 882 and tag in ("transfer", "repeat", "pseudo")
    print(tag, "start", DEV, flush=True)
    detector = YOLO(OLD).model.float()
    detector.args = get_cfg()
    detector.to(DEV)
    criterion = detector.init_criterion()
    history = []
    best = -1
    with ThreadPoolExecutor(3) as pool:
        images = list(pool.map(valid_imgs, keys("val")))
    for phase, source, epochs, side, lr in [
        ("pre", b, 1, 960, 0.00010),
        ("adapt", a, 4, 1280, 0.000068),
    ]:
        pre = phase == "pre"
        if pre and (path / "pre.pth").exists():
            detector.load_state_dict(
                torch.load(path / "pre.pth", map_location="cpu", weights_only=True)
            )
            history = read(path / "history.json")[:1]
            continue
        # Carry the adapted backbone stages, neck and box head over. Restore the original
        # classifier for all three arms to avoid suppressing other classes.
        if not pre:
            detector.model[-1].cv3.load_state_dict(
                YOLO(OLD).model.model[-1].cv3.state_dict()
            )
        for name, p in detector.named_parameters():
            p.requires_grad_(int(name.split(".")[1]) >= 7 and "dfl" not in name)
        params = [p for p in detector.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.012)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, epochs * (len(source) // BATCH), eta_min=0.22 * lr
        )
        criterion.bce = lambda x, y, partial=pre: masked(x, y, partial)
        for e in range(epochs):
            t = time.monotonic()
            detector.train()
            # Preserve running moments learned on camera pages, even on synthetic prints.
            for mod in detector.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eval()
            losslog = []
            for i, batch in enumerate(
                batches(source, side, SEED + e + 100 * int(pre), pre)
            ):
                opt.zero_grad(set_to_none=True)
                loss = criterion(detector(batch["img"]), batch)[0] / len(batch["img"])
                loss.sum().backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                sched.step()
                losslog.append(loss.detach())
                if i % 25 == 0:
                    print(
                        tag,
                        phase,
                        e + 1,
                        i,
                        round(time.monotonic() - t, 1),
                        round(loss.detach().sum().item(), 4),
                        flush=True,
                    )
            metrics = validate(detector, images)
            history.append(
                {
                    "phase": phase,
                    "epoch": e + 1,
                    "side": side,
                    "steps": len(losslog),
                    "loss": torch.stack(losslog).mean(0).tolist(),
                    "dev": metrics,
                    "seconds": time.monotonic() - t,
                }
            )
            save(path / "history.json", history)
            print(tag, history[-1], flush=True)
            if pre:
                snapshot(detector, path / "pre.pth")
            elif metrics[0] > best:
                best = metrics[0]
                snapshot(detector, path / "best.pth")
    export(path)
    save(
        path / "done.json",
        {
            "tag": tag,
            "init": sha(OLD),
            "hash": sha(path / "detector.pt"),
            "val": best,
            "seed": SEED,
            "grad": sum(p.numel() for p in params),
        },
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for tag in sys.argv[1:]:
        fit(tag)
        gc.collect()
        if DEV == "mps":
            torch.mps.empty_cache()
