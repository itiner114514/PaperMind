"""Local PaperMind inference; no held predictions, labels or training set are read."""

import argparse
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import torch

from advance import OUT, ROOT, read, sha
from advance.pipeline import Live, weight
from papermind.document import Document, Provenance, digest
from papermind.geometry import model_transforms
from papermind.pipeline import crop_asset, load_page, verify
from sharing.portable import preview
from unify.parse import Parser, manifest


class ParserV8(Parser):
    def __init__(self, device, spec):
        self.profile = "advance"
        self.detector = Live(spec, device)
        self.cut = spec["cut"]

    def predict(self, im, text):
        (boxes, _origins), page, links = self.detector(im, text)
        return boxes, page, links


def parse(images, out, device="cpu"):
    start = time.monotonic()
    path = OUT / "sealed.json"
    seal = read(path)
    spec = seal["spec"]
    _, files = manifest("primary")
    files[str(path.relative_to(ROOT))] = sha(path)
    tags = set(spec["plan"]) - {"v7"}
    paths = [weight(spec["detector"]), *list((ROOT / "advance").glob("*.py"))]
    paths += [OUT / t / "reader.pt" for arm in tags for t in spec["arms"][arm]]
    if tags & {"both", "zh", "mix", "tiny"}:
        paths.extend([OUT / "zh/vocab.txt", OUT / "zh/model.safetensors"])
    for p in paths:
        name = str(p.relative_to(ROOT))
        if sha(p) != seal["hashes"][name]:
            raise RuntimeError("File mismatch: " + name)
        files[name] = seal["hashes"][name]
    engine = ParserV8(device, spec)
    out = out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "crops").mkdir()
    pages = [load_page(p, i, out) for i, p in enumerate(images)]
    paths = [out / page.canonical.uri for page in pages]
    subprocess.run(
        [
            ROOT / ".ocr/bin/python",
            "-m",
            "papermind.ocr",
            "--visual",
            "--out",
            out / "ocr",
            *paths,
        ],
        check=True,
        cwd=ROOT,
    )
    edges = []
    for page, path in zip(pages, paths, strict=True):
        im = cv2.imread(str(path))
        page.modelInputs = model_transforms(im.shape[1], im.shape[0], 1280)
        text = read(out / "ocr" / f"{page.pageId}.json")
        page.nodes, links = engine.document(page.pageId, im, text)
        edges.extend(links)
        for node in page.nodes:
            node.crop = crop_asset(out, page, im, node)
    assert engine.detector.calls == len(images)
    config = {
        "profile": "advance",
        "detector": spec["detector"],
        "branches": spec["plan"],
        "threshold": spec["cut"],
        "layoutSize": 1280,
        "augment": False,
        "device": device,
        "passes": engine.detector.calls,
    }
    prov = Provenance(
        layer="prediction",
        source="local",
        deploymentId="papermind-advance",
        bundleId=digest([config, files]),
        parameters=config,
        modelHashes=files,
    )
    doc = Document(
        documentId=digest([p.original.sha256 for p in pages]),
        snapshotId=str(uuid.uuid4()),
        pages=pages,
        edges=edges,
        provenance=prov,
        attributes={"wallSeconds": time.monotonic() - start},
    )
    doc.save(out / "document.json")
    verify(out / "document.json")
    preview(out)
    print(out, config, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    parse(a.images, a.out, a.device)
