"""Cache image features and line locations separately. No answer labels used here."""

import argparse

import cv2
import numpy as np

from scripts.math_split import read
from unify import BASE


def resources(part):
    if part == "test":
        if not (BASE / "sealed.json").is_file():
            raise RuntimeError("unsealed")
        splits = ["test"]
    else:
        splits = ["train", "val"]
    for split in splits:
        for row in read(BASE / f"cc-{split}.json"):
            k = row["page_id"]
            yield k, BASE / f"cc/{k}.jpg", row["width"], row["height"]


def run(args):
    if args.kind == "lines":
        from papermind.ocr import Detector

        detector = Detector()

        def compute(im):
            return np.array(detector.predict(im), np.float32).reshape(-1, 4, 2)
    else:
        import torch

        from crossfit.vision import encoder, image_feature

        torch.set_num_threads(2)
        backbone = encoder().to(args.device)

        def inference(t):
            f = backbone(t.to(args.device))
            return {k: f[k].cpu() for k in ["0", "1"]}

        def compute(im):
            return image_feature(inference, im)

    folder = BASE / args.kind
    folder.mkdir(exist_ok=True)
    todo = list(resources(args.part))[args.index :: args.total]
    for i, (k, p, w, h) in enumerate(todo):
        dest = folder / f"{k}.npy"
        if dest.exists():
            continue
        im = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        assert (h, w) == im.shape[:2], (k, im.shape, h, w)
        result = compute(im)
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, result)
        tmp.replace(dest)
        if i % 10 == 0 or i == len(todo) - 1:
            print(i + 1, len(todo), k, result.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["lines", "visual"])
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--total", type=int, default=1)
    p.add_argument("--part", choices=["dev", "test"], default="dev")
    p.add_argument("--device", default="mps")
    cv2.setNumThreads(1)
    run(p.parse_args())
