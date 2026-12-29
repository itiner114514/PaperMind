"""Exactly one image detector forward. The alternative heads only reuse its proposals."""

from functools import lru_cache

import numpy as np
import torch

from advance import OLD, OUT, reader, regions
from crossfit import ink, sources
from hardmine.runtime import Page
from stage2.refine import candidates
from unify import graph
from unify.precompute import branch
from unify.precompute import old as policy
from unify.runtime import combine, fuse


def weight(det):
    return OLD if det == "original" else OUT / det / "detector.pt"


def pass_heads(yolo, lines, w, h, raster, pointer):
    p = Page({"yolo": yolo}, lines, w, h, raster)
    orig = p.combine(policy()["assisted"]["branches"])
    return combine([branch(p, pointer, "edges"), orig, orig])


def cached_heads(k, yolo):
    lines, w, h = sources.ocr(k)
    ptr = regions.load(k, ["g-transfer"])["g-transfer"][0]
    return pass_heads(yolo, lines, w, h, ink.read(k), ptr)


def fuse_arms(left, arms, plan):
    return combine(
        [left if tag == "v7" else fuse(left, arms[tag], 0.45) for tag in plan]
    )


def detect(net, images, device):
    out = net.predict(
        images,
        imgsz=1280,
        augment=False,
        rect=False,
        conf=0.001,
        iou=0.65,
        device=device,
        verbose=False,
    )
    answer = []
    for im, p in zip(images, out, strict=True):
        h, w = im.shape[:2]
        b = candidates(p.boxes.data.cpu().tolist(), w, h)
        answer.append(b[b[:, 5] < 3])
    return answer


@lru_cache
def models(tags):
    return [reader.load(s) for s in tags]


class Live:
    def __init__(self, spec, device="cpu"):
        from ultralytics import YOLO

        self.spec = spec
        self.device = device
        self.yolo = YOLO(weight(spec["detector"]))
        self.calls = 0

    @torch.inference_mode()
    def __call__(self, im, lines):
        h, w = im.shape[:2]
        yolo = detect(self.yolo, [im], self.device)[0]
        self.calls += 1
        raster = ink.raster(im)
        p = graph.record(lines, w, h, raster)
        pointer, probs = graph.predict(graph.load("g-transfer"), p)
        from advance import joint

        tags = set(self.spec["plan"]) - {"v7"}
        if not tags:
            return pass_heads(yolo, lines, w, h, raster, pointer), p, probs
        if tags & {"zh", "both", "mix", "tiny"}:
            from advance.zh import encode

            emb = encode([l["text"] for l in lines])
        else:
            emb = np.zeros((len(lines), 512), np.float32)
        book = joint.prepare(yolo, pointer, lines, w, h, raster, emb, [0, 1, 2])
        return joint.run(book, self.spec["plan"], self.spec["arms"]), p, probs
