"""Fill only sealed views, decoding the original raster once per page."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
from ultralytics import YOLO

from papermind.document import sha
from papermind.pipeline import LABELS
from scripts.math_split import SRC
from stage2.cache import WEIGHTS, WORK, folder
from stage2.evaluate import POLICY, check_lock, keys, read


def raster(k):
    im = cv2.imread(
        str(SRC / f"{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if im is None:
        raise FileNotFoundError(k)
    return im


def prefetch(jobs):
    # Bound RAM even for camera originals; PIL's EXIF rotation is not used for Task 2.
    with ThreadPoolExecutor(max_workers=1) as pool:
        it = iter(jobs)
        key = next(it, None)
        if key is None:
            return
        future = pool.submit(raster, key)
        for following in it:
            im = future.result()
            future = pool.submit(raster, following)
            yield key, im
            key = following
        yield key, future.result()


def replay(split, device):
    check_lock()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    views = {v for c in read(POLICY).values() for v in c["views"]}
    models = {}
    jobs = {}
    for v in sorted(views):
        tag, size = v.split(":")
        path = folder(tag, int(size))
        path.mkdir(exist_ok=True, parents=True)
        fingerprint = sha(WEIGHTS[tag])
        for k in keys(split):
            dst = path / f"{k}.json"
            if dst.exists():
                assert read(dst)["hash"] == fingerprint
                continue
            if WORK not in dst.parents:
                raise RuntimeError("Frozen baseline cache incomplete")
            if tag not in models:
                models[tag] = YOLO(WEIGHTS[tag])
                assert tuple(models[tag].names.values()) == LABELS
            jobs.setdefault(k, []).append((models[tag], int(size), dst, fingerprint))
    for k, im in prefetch(jobs):
        h, w = im.shape[:2]
        for model, size, dst, fingerprint in jobs[k]:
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
                "device": device,
            }
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(dst)
        print(k, len(jobs[k]), flush=True)
    check_lock()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["full", "test"])
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    replay(args.split, args.device)
