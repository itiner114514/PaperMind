"""Parse images with the locked independent or assisted models."""

import argparse
import json
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from crossfit import dense, detail, ink, lines, vision
from crossfit.folds import OUT, SIDE
from crossfit.runtime import RAW, Page, required
from crossfit.sources import MODEL_NAMES
from generalize.cache import weight
from papermind.document import Document, Provenance, digest, sha
from papermind.geometry import model_transforms
from papermind.pipeline import crop_asset, load_page, verify
from scripts.math_split import ROOT, read
from stage2.refine import candidates


def parse(paths, out, policy="free", device="cpu"):
    pin = read(OUT / "sealed.json")
    spec = pin["policies"][policy]
    needed = required(spec["branches"])
    size = SIDE
    hashes = {
        k: v
        for k, v in pin["hashes"].items()
        if k.startswith(
            (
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
    for name in needed:
        if name == "yolo":
            path = str(weight("average").relative_to(ROOT))
            hashes[path] = pin["hashes"][path]
        else:
            path = str((OUT / MODEL_NAMES[name] / "best.pt").relative_to(ROOT))
            hashes[path] = pin["hashes"][path]
    if "grid" in needed:
        hashes[str(vision.WEIGHT)] = pin["encoder"]
    for branch in spec["branches"]:
        if branch not in RAW:
            folder = branch.rsplit("-", 1)[0]
            for s in [42, 73]:
                path = str((OUT / folder / f"net{s}.pt").relative_to(ROOT))
                hashes[path] = pin["hashes"][path]

    def check():
        if any(sha(ROOT / p) != v for p, v in hashes.items()):
            raise ValueError("Required files changed")

    check()
    start = time.perf_counter()
    config = {
        **spec,
        "sources": needed,
        "device": device,
        "layoutSize": size,
        "lineLongSide": 1600,
        "yoloPasses": int("yolo" in needed),
        "detailPasses": int("detail" in needed),
        "gridPasses": int("grid" in needed),
        "augment": False,
    }
    prov = Provenance(
        layer="prediction",
        source="local",
        deploymentId="papermind-crossfit-" + policy,
        bundleId=digest([config, hashes]),
        parameters=config,
        modelHashes=hashes,
    )
    model = YOLO(weight("average")) if "yolo" in needed else None
    if "grid" in needed:
        visual = vision.encoder()
        grid = dense.load()
    if "detail" in needed:
        hi = detail.load().to(device)
    pointer = {
        name: lines.load(MODEL_NAMES[name])
        for name in needed
        if name in ["pointer", "plain"]
    }
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    (out / "crops").mkdir()
    pages = [load_page(path, i, out) for i, path in enumerate(paths)]
    files = [(out / page.canonical.uri).resolve() for page in pages]
    subprocess.run(
        [
            ROOT / ".ocr/bin/python",
            "-m",
            "papermind.ocr",
            "--visual",
            "--out",
            (out / "ocr").resolve(),
            *files,
        ],
        cwd=ROOT,
        check=True,
    )
    edges = []
    for page, path in zip(pages, files, strict=True):
        text = read(out / "ocr" / f"{page.pageId}.json")
        im = cv2.imread(str(path))
        h, w = im.shape[:2]

        page.modelInputs = model_transforms(w, h, size)
        choices = {}
        for name, net in pointer.items():
            p = lines.encode(text, w, h)
            choices[name] = lines.predict(net, [p])[0] if p else np.empty((0, 6))
        if "grid" in needed:
            x = dense.feature(vision.image_feature(visual, im), text, w, h)
            choices["grid"] = dense.infer(grid, [(x, w, h)])[0]
        if "detail" in needed:
            choices["detail"] = detail.infer(hi, [(detail.raster(im), w, h)], device)[0]
        if model is not None:
            result = model.predict(
                im,
                imgsz=size,
                augment=False,
                rect=False,
                device=device,
                conf=0.001,
                iou=0.65,
                verbose=False,
            )[0]
            raw = candidates(result.boxes.data.cpu().tolist(), w, h)
            choices["yolo"] = raw[raw[:, 5] < 3]
        sample = Page(choices, text, w, h, raster=ink.raster(im))
        _, page.nodes, links, _, _ = sample.document(page.pageId, spec)
        edges.extend(links)
        for n in page.nodes:
            n.crop = crop_asset(out, page, im, n)
    check()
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
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", default="free")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    document = parse(args.images, args.out, args.policy, args.device)
    print(
        json.dumps(
            {
                "pages": len(document.pages),
                "edges": len(document.edges),
                **document.attributes,
            }
        )
    )
