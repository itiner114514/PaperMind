"""Single raster, one forward pass, no TTA. Cached exam data remains local."""

import argparse
import json
from functools import lru_cache

import cv2
import torch
from ultralytics import YOLO

from generalize.detector import SIZES, TAGS, WORK
from papermind.document import sha
from scripts.math_split import RUN, keys, read
from stage2.refine import candidates
from stage2.replay import prefetch


@lru_cache
def weight(tag):
    return WORK / tag / "weights/best.pt"


@lru_cache
def fingerprint(tag):
    digest = sha(weight(tag))
    assert digest == read(WORK / tag / "done.json")["model"]
    return digest


def location(tag, k):
    return WORK / tag / "boxes" / f"{k}.json"


def collect(tag, split, device):
    if split == "test":
        from generalize.evaluate import check

        check()
    assert split in ("full", "val", "test")
    todo = []
    for k in keys(split):
        path = location(tag, k)
        if not path.exists():
            todo.append(k)
        else:
            assert read(path)["hash"] == fingerprint(tag)
    if not todo:
        return
    (WORK / tag / "boxes").mkdir(exist_ok=True)
    model = YOLO(weight(tag))
    assert tuple(model.names.values()) == TAGS
    for k, im in prefetch(todo):
        h, w = im.shape[:2]
        res = model.predict(
            im,
            imgsz=SIZES[tag],
            conf=0.001,
            iou=0.65,
            device=device,
            rect=False,
            augment=False,
            verbose=False,
        )[0]
        data = {
            "width": w,
            "height": h,
            "boxes": res.boxes.data.cpu().tolist(),
            "hash": fingerprint(tag),
            "size": SIZES[tag],
        }
        path = location(tag, k)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)
        print(tag, split, k, len(data["boxes"]), flush=True)


@lru_cache
def ocr_hash():
    return sha(RUN / "rec/best.pdparams")


def page(tag, k):
    rec = read(location(tag, k))
    assert rec["hash"] == fingerprint(tag) and rec["size"] == SIZES[tag]
    lines = read(RUN / f"full/lines/{k}.json")
    assert lines["head"] == ocr_hash()
    w, h = rec["width"], rec["height"]
    return candidates(rec["boxes"], w, h), lines["lines"], w, h


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=SIZES)
    p.add_argument("split", choices=["full", "val", "test"])
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    collect(a.tag, a.split, a.device)
