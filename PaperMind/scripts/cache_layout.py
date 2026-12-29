"""Save low-threshold boxes for AP and the original .25 filter for serving."""

import argparse
import json
import time

import cv2
from ultralytics import YOLO

from papermind.document import sha
from papermind.pipeline import LABELS, LAYOUT
from scripts.math_split import RUN, SRC, keys


def weights(budget):
    return LAYOUT if budget == "cold" else RUN / "layout/weights/best.pt"


def predict(budget, split, size, device):
    out = RUN / budget / f"boxes{size}"
    out.mkdir(exist_ok=True, parents=True)
    file = weights(budget)
    model = YOLO(file)
    assert tuple(model.names.values()) == LABELS
    fingerprint = sha(file)
    for k in (
        keys("test")
        if split == "test"
        else keys("val")
        if split == "val"
        else keys(budget)
    ):
        path = out / f"{k}.json"
        if path.exists() and json.loads(path.read_text())["hash"] == fingerprint:
            continue
        im = cv2.imread(
            str(SRC / f"{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        start = time.perf_counter()
        boxes = model.predict(
            im,
            imgsz=size,
            conf=0.001,
            iou=0.65,
            device=device,
            rect=False,
            verbose=False,
        )[0].boxes.cpu()
        values = boxes.data.tolist()
        elapsed = time.perf_counter() - start
        h, w = im.shape[:2]
        path.write_text(
            json.dumps(
                {
                    "width": w,
                    "height": h,
                    "boxes": values,
                    "seconds": elapsed,
                    "hash": fingerprint,
                }
            )
        )
        print(k, len(values), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("budget", choices=["cold", "full"])
    p.add_argument("split", choices=["train", "val", "test"])
    p.add_argument("--size", type=int, default=1280)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    predict(args.budget, args.split, args.size, args.device)
