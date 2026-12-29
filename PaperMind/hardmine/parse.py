"""Run a sealed pipeline on a new page. No training corpus or candidate cache is read."""

import argparse
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch

from crossfit import dense, detail, ink, lines, vision
from crossfit.folds import SIDE
from generalize.cache import weight
from hardmine.evaluate import PIN
from hardmine.runtime import Page, required
from papermind.document import Document, Provenance, digest, sha
from papermind.geometry import model_transforms
from papermind.pipeline import crop_asset, load_page, verify
from scripts.math_split import ROOT, read
from stage2.refine import candidates


class Generator:
    def __init__(self, branches, device="cpu"):
        self.names = required(branches)
        self.device = device
        if "grid" in self.names:
            self.backbone = vision.encoder().to(device)
            self.grid = dense.load()
        if "yolo" in self.names:
            from ultralytics import YOLO

            self.model = YOLO(weight("average"))
        if "detail" in self.names:
            self.detail = detail.load().to(device)
        if "pointer" in self.names:
            self.pointer = lines.load("compose")

    @torch.inference_mode()
    def page(self, im, text):
        h, w = im.shape[:2]
        pred = {}
        if "grid" in self.names:

            def backbone(t):
                feats = self.backbone(t.to(self.device))
                return {k: feats[k].cpu() for k in ["0", "1"]}

            f = dense.feature(vision.image_feature(backbone, im), text, w, h)
            pred["grid"] = dense.infer(self.grid, [(f, w, h)])[0]
        if "yolo" in self.names:
            det = self.model.predict(
                im,
                imgsz=SIDE,
                augment=False,
                rect=False,
                device=self.device,
                conf=0.001,
                iou=0.65,
                verbose=False,
            )[0]
            b = candidates(det.boxes.data.cpu().tolist(), w, h)
            pred["yolo"] = b[b[:, 5] < 3]
        if "pointer" in self.names:
            p = lines.encode(text, w, h)
            pred["pointer"] = (
                lines.predict(self.pointer, [p])[0] if p else np.empty((0, 6))
            )
        if "detail" in self.names:
            pred["detail"] = detail.infer(
                self.detail, [(detail.raster(im), w, h)], self.device
            )[0]
        return Page(pred, text, w, h, ink.raster(im))


def parse(images, out, policy, device):
    start = time.perf_counter()
    pin = read(PIN)
    spec = pin["policies"][policy]
    old = read(ROOT / "artifacts/crossfit/sealed.json")
    book = {**pin["hashes"], **old["hashes"]}
    files = {
        k: v
        for k, v in book.items()
        if k.startswith(
            (
                "hardmine/",
                "crossfit/",
                "models/",
                "papermind/",
                "stage2/",
                "vendor/",
                "scripts/",
                "generalize/",
            )
        )
    }
    paths = set()
    for name in required(spec["branches"]):
        if name == "yolo":
            paths.add(str(weight("average").relative_to(ROOT)))
        else:
            tag = {"grid": "dense", "pointer": "compose", "detail": "detail"}[name]
            paths.add(f"artifacts/crossfit/{tag}/best.pt")
        if name == "grid":
            files[str(vision.WEIGHT)] = old["encoder"]
    for br in spec["branches"]:
        if br == "detail":
            continue
        if ":" not in br:
            tag = br.rsplit("-", 1)[0]
            paths.update(f"artifacts/crossfit/{tag}/net{seed}.pt" for seed in [42, 73])
            continue
        mode, kind = br.split(":")
        if kind.startswith(("verified-", "hard")):
            arm = kind.removeprefix("verified-")
            paths.add(f"artifacts/hardmine/{arm}-42/best.pt")
            kind = "blend" if kind.startswith("verified-") else "swap"
        if kind in ("blend", "blend-rank", "swap"):
            paths.update(
                f"artifacts/crossfit/{mode}-held/net{seed}.pt" for seed in [42, 73]
            )
        if kind in ("blend", "blend-rank", "mine"):
            paths.update(
                f"artifacts/hardmine/{mode}-mine/net{seed}.pt" for seed in [42, 73]
            )
        if kind not in ("swap", "mine"):
            tag = kind if kind in ("context", "robust") else "plus"
            paths.add(f"artifacts/hardmine/{mode}-{tag}/best.pt")
    files.update({k: book[k] for k in sorted(paths)})
    for p, h in files.items():
        if sha(ROOT / p) != h:
            raise ValueError(f"File changed: {p}")
    model = Generator(spec["branches"], device)
    config = {
        **spec,
        "device": device,
        "layoutSize": SIDE,
        "lineLongSide": 1600,
        "augment": False,
        "sources": model.names,
        "yoloPasses": int("yolo" in model.names),
        "gridPasses": int("grid" in model.names),
        "detailPasses": int("detail" in model.names),
    }
    prov = Provenance(
        layer="prediction",
        source="local",
        deploymentId="papermind-hardmine-" + policy,
        bundleId=digest([config, files]),
        parameters=config,
        modelHashes=files,
    )
    out.mkdir(parents=True, mode=0o700)
    (out / "crops").mkdir()
    pages = [load_page(path, i, out) for i, path in enumerate(images)]
    paths = [(out / page.canonical.uri).resolve() for page in pages]
    subprocess.run(
        [
            ROOT / ".ocr/bin/python",
            "-m",
            "papermind.ocr",
            "--visual",
            "--out",
            (out / "ocr").resolve(),
            *paths,
        ],
        cwd=ROOT,
        check=True,
    )
    edges = []
    for page, path in zip(pages, paths, strict=True):
        im = cv2.imread(str(path))
        page.modelInputs = model_transforms(im.shape[1], im.shape[0], SIDE)
        sample = model.page(im, read(out / "ocr" / f"{page.pageId}.json"))
        _, page.nodes, links, _, _ = sample.document(page.pageId, spec)
        edges.extend(links)
        for n in page.nodes:
            n.crop = crop_asset(out, page, im, n)
    doc = Document(
        documentId=digest([p.original.sha256 for p in pages]),
        snapshotId=str(uuid.uuid4()),
        pages=pages,
        edges=edges,
        provenance=prov,
        attributes={"wallSeconds": time.perf_counter() - start},
    )
    doc.save(out / "document.json")
    return verify(out / "document.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--policy", default="independent", choices=["assisted", "independent", "two"]
    )
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    print(parse(a.images, a.out, a.policy, a.device).attributes)
