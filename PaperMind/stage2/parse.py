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

from papermind.document import Document, Provenance, digest, sha
from papermind.geometry import model_transforms
from papermind.pipeline import LABELS, crop_asset, load_page, verify
from scripts.math_split import ROOT, RUN, read
from stage2.cache import WEIGHTS, WORK
from stage2.refine import candidates
from stage2.runtime import analyze, assemble, networks, structure


def parse(paths, out, policy="primary", device="cpu"):
    pin = read(WORK / "sealed.json")
    spec = pin["policy"][policy]
    names = {view.split(":")[0] for view in spec["views"]}
    weights = {tag: WEIGHTS[tag] for tag in names}
    head = RUN / "rec/best.pdparams"
    required = {
        str(f.relative_to(ROOT))
        for f in [
            *weights.values(),
            head,
            RUN / "full/structure.pt",
            *[WORK / n for n in spec["networks"]],
        ]
    }
    hashes = {
        p: v
        for p, v in pin["hashes"].items()
        if p in required or p.startswith(("models/", "vendor/", "stage2/"))
    }
    assert required.issubset(hashes)
    original = read(RUN / "lock.json")
    hashes.update(
        {k: h for k, h in original["code"].items() if k.startswith("papermind/")}
    )

    def check():
        if sha(RUN / "lock.json") != pin["comparison"] or any(
            sha(ROOT / p) != v for p, v in hashes.items()
        ):
            raise ValueError("Sealed inference code or weight mismatch")

    check()
    start = time.perf_counter()
    config = dict(
        **spec, device=device, nmsIoU=0.65, proposalMin=0.001, lineLongSide=1600
    )
    prov = Provenance(
        layer="prediction",
        source="local",
        deploymentId="papermind-stage2-" + policy,
        bundleId=digest([config, hashes]),
        modelHashes=hashes,
        parameters=config,
    )
    models = {tag: YOLO(p) for tag, p in weights.items()}
    for model in models.values():
        if tuple(model.names.values()) != LABELS:
            raise ValueError("Label order mismatch")
    nets = networks(WORK, spec)
    net = structure(WORK)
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
        views = {}
        for idx, key in enumerate(spec["views"]):
            tag, size = key.split(":")
            transforms = model_transforms(w, h, int(size))
            if idx == 0:
                page.modelInputs = transforms
            else:
                page.modelInputs[key] = transforms["layout"]
            pred = models[tag].predict(
                im,
                imgsz=int(size),
                rect=False,
                device=device,
                conf=0.001,
                iou=0.65,
                verbose=False,
            )[0]
            b = candidates(pred.boxes.data.cpu().tolist(), w, h)
            views[key] = analyze(nets, b, lines, w, h)
        _, page.nodes, links = assemble(page.pageId, views, lines, w, h, net, spec)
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
