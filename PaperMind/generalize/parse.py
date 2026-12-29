"""Parse new pages with a sealed second-stage configuration."""

import argparse
import json
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from generalize.cache import weight
from generalize.detector import SIZES, TAGS, WORK
from generalize.runtime import Inference
from papermind.document import Document, Provenance, digest, sha
from papermind.geometry import model_transforms
from papermind.pipeline import crop_asset, load_page, verify
from scripts.math_split import ROOT, RUN, read
from stage2.refine import candidates


def parse(paths, out, policy="primary", device="cpu"):
    pin = read(WORK / "sealed.json")
    spec = pin["policies"][policy]
    tag = spec["tag"]
    model_path = weight(tag)
    size = SIZES[tag]
    head = RUN / "rec/best.pdparams"
    older = read(ROOT / "artifacts/stage2/sealed.json")
    original = read(RUN / "lock.json")
    if sha(RUN / "lock.json") != older["comparison"]:
        raise ValueError("Original pin mismatch")
    hashes = dict(pin["hashes"])
    hashes.update(
        {
            p: v
            for p, v in older["hashes"].items()
            if p.startswith(
                ("stage2/", "models/", "vendor/", "artifacts/stage2/mixed/")
            )
            or p.endswith(("structure.pt", "best.pdparams"))
        }
    )
    hashes.update(
        {p: v for p, v in original["code"].items() if p.startswith("papermind/")}
    )

    def check():
        if any(sha(ROOT / p) != d for p, d in hashes.items()):
            raise ValueError("Model or source changed")

    check()
    start = time.perf_counter()
    config = dict(
        **spec,
        device=device,
        nmsIoU=0.65,
        proposalMin=0.001,
        layoutSize=size,
        lineLongSide=1600,
        detectorPasses=1,
        augment=False,
    )
    prov = Provenance(
        layer="prediction",
        source="local",
        deploymentId="papermind-generalize-" + policy,
        bundleId=digest([config, hashes]),
        parameters=config,
        modelHashes=hashes,
    )
    model = YOLO(model_path)
    if tuple(model.names.values()) != TAGS:
        raise ValueError("Unexpected classes")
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
            "--head",
            head,
            "--out",
            (out / "ocr").resolve(),
            *files,
        ],
        cwd=ROOT,
        check=True,
    )
    edges = []
    for page, path in zip(pages, files, strict=True):
        lines = read(out / "ocr" / f"{page.pageId}.json")
        im = cv2.imread(str(path))
        h, w = im.shape[:2]

        page.modelInputs = model_transforms(w, h, size)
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
        sample = Inference(tag, raw, lines, w, h)
        _, page.nodes, links = sample.document(page.pageId, spec, explain=True)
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
    p.add_argument("--policy", default="primary")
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
