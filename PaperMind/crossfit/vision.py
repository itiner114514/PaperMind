"""Frozen image encoder. Cache two pyramid levels for the independent dense detector."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models.detection import FCOS_ResNet50_FPN_Weights, fcos_resnet50_fpn

from crossfit.folds import OUT, SIDE
from papermind.document import sha
from scripts.math_split import keys
from stage2.replay import prefetch

GRID = SIDE // 16
WEIGHT = Path(torch.hub.get_dir()) / "checkpoints/fcos_resnet50_fpn_coco-99b0c9b7.pth"
DIGEST = "99b0c9b7cfb1527d782db86b91d207f00547c792fb4103fc612b651d0a07b9e7"


def encoder():
    assert sha(WEIGHT) == DIGEST
    return fcos_resnet50_fpn(weights=FCOS_ResNet50_FPN_Weights.DEFAULT).backbone.eval()


def geometry(w, h):
    rw, rh = round(w * SIDE / max(w, h)), round(h * SIDE / max(w, h))
    return rw, rh, (SIDE - rw) // 2, (SIDE - rh) // 2


@torch.no_grad()
def image_feature(net, im):
    h, w = im.shape[:2]
    rw, rh, x, y = geometry(w, h)
    src = cv2.resize(im, (rw, rh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((SIDE, SIDE, 3), 114, dtype=np.uint8)
    canvas[y : y + rh, x : x + rw] = src[:, :, ::-1]
    data = torch.from_numpy(canvas).float() / 255
    data = (data - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor(
        [0.229, 0.224, 0.225]
    )
    levels = net(data.permute(2, 0, 1)[None])
    feat = torch.cat([F.avg_pool2d(levels["0"], 2), levels["1"]], 1)[0]
    # Fixed per-page standardization and quantization for a bounded cache.
    feat = (feat - feat.mean((1, 2), keepdim=True)) / feat.std(
        (1, 2), keepdim=True
    ).clamp(min=1e-5)
    return (feat * 24).round().clamp(-127, 127).to(torch.int8).numpy()


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("split", choices=["dev", "test"])
    split = arg.parse_args().split
    if split == "test":
        from crossfit.evaluate import check

        check()
    dest = OUT / "pyramid"
    dest.mkdir(exist_ok=True, parents=True)
    ids = keys("full") + keys("val") if split == "dev" else keys("test")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    net = encoder()
    for k, im in prefetch([k for k in ids if not (dest / f"{k}.npy").exists()]):
        result = image_feature(net, im)
        temp = dest / f"{k}.tmp.npy"
        np.save(temp, result)
        temp.replace(dest / f"{k}.npy")
        print(k, result.shape, flush=True)
