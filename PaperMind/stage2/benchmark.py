"""Paired warm single-page CPU measurements. Exclude shared OCR, file IO and crops."""

import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from scripts.math_split import RUN, SRC, keys, read
from stage2.cache import WEIGHTS
from stage2.evaluate import POLICY, WORK, check_lock, save
from stage2.refine import candidates
from stage2.runtime import analyze, assemble, networks, structure


def measure():
    check_lock()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    policies = read(POLICY)
    names = ["control", "single", "primary"]
    net = structure(WORK)
    detectors = {
        v.split(":")[0]: YOLO(WEIGHTS[v.split(":")[0]])
        for v in policies["primary"]["views"]
    }
    models = networks(WORK, policies["primary"])
    timings = {name: [] for name in names}
    for i, k in enumerate(keys("val")[:13]):
        im = cv2.imread(
            str(SRC / f"{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        h, w = im.shape[:2]
        lines = read(RUN / "full/lines" / f"{k}.json")["lines"]
        for name in names[i % 3 :] + names[: i % 3]:
            c = policies[name]
            views = {}
            start = time.perf_counter()
            for v in c["views"]:
                tag, size = v.split(":")
                pred = detectors[tag].predict(
                    im,
                    imgsz=int(size),
                    device="cpu",
                    rect=False,
                    conf=0.001,
                    iou=0.65,
                    verbose=False,
                )[0]
                views[v] = analyze(
                    models if c["networks"] else [],
                    candidates(pred.boxes.data.tolist(), w, h),
                    lines,
                    w,
                    h,
                )
            assemble(k, views, lines, w, h, net, c)
            if i:
                timings[name].append(1000 * (time.perf_counter() - start))
        print(k, flush=True)
    result = {
        n: {
            "milliseconds": t,
            "p50": float(np.median(t)),
            "p95": float(np.percentile(t, 95)),
        }
        for n, t in timings.items()
    }
    save(WORK / "speed.json", result)
    print(result)


if __name__ == "__main__":
    measure()
