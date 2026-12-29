"""Cost screen for two frozen generators, before any category-specific classifier.
This is coverage, not a detector leaderboard. IoU test ignores categories/duplicates.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from advance import OUT, keys, save, sha
from crossfit.sources import inputs
from papermind.structure import overlap
from stage2.replay import prefetch
from stage2.train import truth


def faster():
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_Weights,
        fasterrcnn_resnet50_fpn,
    )

    wt = (
        Path(torch.hub.get_dir())
        / "checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"
    )
    assert sha(wt) == "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384"
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        min_size=1280,
        max_size=1280,
        rpn_post_nms_top_n_test=300,
    ).eval()

    def sample(img):
        x = (
            torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            .permute(2, 0, 1)
            .float()
            / 255.0
        )
        ims, _ = model.transform([x])
        h, w = ims.image_sizes[0]
        boxes = model.rpn(ims, model.backbone(ims.tensors))[0][0]
        return boxes.numpy() / [w, h, w, h]

    return sample


def rt():
    from ultralytics import RTDETR

    assert (
        sha(OUT / "rt/rtdetr-l.pt")
        == "6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f"
    )
    model = RTDETR(OUT / "rt/rtdetr-l.pt").model.float().eval()

    def sample(img):
        x = (
            torch.from_numpy(cv2.resize(img, (1280, 1280))[:, :, ::-1].copy())
            .permute(2, 0, 1)[None]
            .float()
            / 255
        )
        out = model(x)
        boxes = out[1][0][-1, 0].cpu().numpy()
        ctr, wh = boxes[:, :2], boxes[:, 2:4] / 2
        return np.c_[ctr - wh, ctr + wh].clip(0, 1)

    return sample


@torch.no_grad()
def run(tag):
    folder = OUT / "probe"
    folder.mkdir(exist_ok=True)
    sample = None
    counts = np.zeros((4, 3), int)
    rows = {}
    for k, im in prefetch(keys("val")):
        path = folder / f"{tag}-{k}.npy"
        if tag == "yolo":
            b = inputs(k, "final", ["yolo"])[0]["yolo"]
            boxes = b[:, :4]
        elif path.is_file():
            boxes = np.load(path)
        else:
            if sample is None:
                sample = globals()[tag]()
            boxes = sample(im)
            np.save(path, boxes)
        g = truth(k)
        io = overlap(g[:, :4], boxes).max(1)
        hits = np.stack(
            [
                np.bincount(g[io >= v, 4].astype(int), minlength=3)
                for v in [0, 0.3, 0.5, 0.7]
            ]
        )
        counts += hits
        rows[k] = hits.tolist()
        if len(rows) % 10 == 0:
            print(tag, len(rows), counts[2] / counts[0], flush=True)
    save(folder / f"{tag}.json", {"counts": counts.tolist(), "per_page": rows})


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        run(name)
