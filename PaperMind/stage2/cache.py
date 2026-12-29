"""New prediction caches. Never mutate the previous experiment's frozen files."""

import argparse
import json

import cv2
import torch
from ultralytics import YOLO

from papermind.document import sha
from papermind.pipeline import LABELS, LAYOUT
from scripts.math_split import ROOT, RUN, SRC, keys, read

WORK = ROOT / "artifacts/stage2"
WEIGHTS = {
    "cold": LAYOUT,
    "base": RUN / "layout/weights/best.pt",
    "official": WORK / "official/weights/best.pt",
}


def folder(name, size):
    if name == "base" and size == 896:
        return RUN / "full/boxes896"
    return WORK / f"{name}-{size}"


def collect(name, size, split, device):
    if split == "test":
        from stage2.evaluate import check_lock

        check_lock()
    if name == "cold" and split != "holdout":
        raise ValueError("Cold model generates held-out training proposals only")
    ids = (
        [k for k in keys("full") if k not in set(keys("cold"))]
        if split == "holdout"
        else keys(split)
    )
    path = folder(name, size)
    assert WORK in path.parents
    path.mkdir(parents=True, exist_ok=True)
    model = YOLO(WEIGHTS[name])
    assert tuple(model.names.values()) == LABELS
    fingerprint = sha(WEIGHTS[name])
    for k in ids:
        dest = path / f"{k}.json"
        if dest.exists():
            assert read(dest)["hash"] == fingerprint
            continue
        im = cv2.imread(
            str(SRC / f"{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        h, w = im.shape[:2]
        pred = model.predict(
            im,
            imgsz=size,
            rect=False,
            conf=0.001,
            iou=0.65,
            device=device,
            verbose=False,
        )[0]
        data = {
            "width": w,
            "height": h,
            "boxes": pred.boxes.data.cpu().tolist(),
            "hash": fingerprint,
        }
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(data))
        temp.replace(dest)
        print(k, len(data["boxes"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=WEIGHTS)
    p.add_argument("size", type=int)
    p.add_argument("split", choices=["holdout", "val", "test", "full"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    collect(a.model, a.size, a.split, a.device)
