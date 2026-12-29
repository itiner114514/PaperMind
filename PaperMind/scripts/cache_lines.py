"""Frozen DB and SVTR inference. No ground truth used to extract features."""

import json
import sys
import time

import cv2
import numpy as np

from papermind.ocr import ROOT, Detector, Recognizer, rectify, resize_line


def main(rank, count):
    cv2.setNumThreads(1)
    src = ROOT / "data/math"
    dst = ROOT / "data/features"
    dst.mkdir(exist_ok=True)
    ids = [
        f"{i:03}"
        for i, line in enumerate((src / "task2.jsonl").read_text().splitlines())
        if json.loads(line)["subject"] == "Mathematics"
    ]
    if (ROOT / "configs/math-v1.json").exists():
        from scripts.math_split import keys

        ids = keys("full") + keys("val") + keys("test")
    det, rec = Detector(), Recognizer()
    for key in ids[rank::count]:
        output = dst / f"{key}.npz"
        if output.exists():
            continue
        for _ in range(90):
            if (src / f"{key}.json").exists():
                break
            time.sleep(2)
        else:
            print("missing", key)
            continue
        t = time.perf_counter()
        im = cv2.imread(
            str(src / f"{key}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        qs = det.predict(im)
        groups = {}
        for i, q in enumerate(qs):
            x = resize_line(rectify(im, q))
            groups.setdefault(x.shape[-1], []).append((i, x))
        features = {}
        for group in groups.values():
            for j in range(0, len(group), 8):
                idx, inputs = zip(*group[j : j + 8])
                for i, x in zip(idx, rec.features(inputs).numpy(), strict=True):
                    features[str(i)] = x
        duration = time.perf_counter() - t
        tmp = output.with_suffix(".tmp.npz")
        np.savez(tmp, quads=np.asarray(qs), seconds=duration, **features)
        tmp.replace(output)
        print(key, len(qs), round(duration, 3), flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
