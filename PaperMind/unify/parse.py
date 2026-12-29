"""Single-scale runtime for native three-class parsing and printed exam question regions."""

import argparse
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch

from crossfit import dense, ink, lines, vision
from hardmine.parse import Generator
from hardmine.runtime import Page
from papermind.document import Document, Edge, Provenance, digest, sha
from papermind.geometry import model_transforms
from papermind.pipeline import crop_asset, load_page, verify
from papermind.structure import reconstruct
from scripts.math_split import ROOT, read
from unify import BASE, adapt, graph, model, short, train
from unify.precompute import branch, old, raw
from unify.project import project
from unify.relations import relate
from unify.runtime import combine, leaves, resolve, schemes


class Parser:
    def __init__(self, profile, device, pin):
        self.device = device
        self.profile = profile
        self.names = set()
        self.visual = {}
        self.old = "assisted" if profile == "primary" else "independent"
        if profile == "print":
            tag = pin["printModel"]
            self.specs = [tag]
            self.cut = [pin["printCuts"][tag], 1.0, 1.0]
            self.names.add(tag)
        else:
            opts = schemes(self.old)
            self.specs = [opts[t] for t in pin["specs"][profile]]
            self.names = set.union(*(leaves(op) for op in self.specs))
            self.cut = pin["cuts"][profile]
        for tag in self.names:
            if tag in model.MODES:
                self.visual[tag] = train.load(tag)
            if tag in adapt.TUNED:
                self.visual[tag] = adapt.load(tag)
        if profile == "primary":
            assert not self.visual
            self.yolo = Generator(["edges:verified-hard-recover"], device)
        else:
            self.backbone = vision.encoder().to(device)
            if profile == "free":
                self.grid = dense.load()
                self.pointer = lines.load("compose")
        self.calls = {"yolo": 0, "backbone": 0}

    @torch.inference_mode()
    def predict(self, im, text):
        h, w = im.shape[:2]
        cache = {}
        if self.profile == "primary":
            page = self.yolo.page(im, text)
            self.calls["yolo"] += 1
        else:

            def backbone(t):
                f = self.backbone(t.to(self.device))
                return {k: f[k].cpu() for k in ["0", "1"]}

            visual = vision.image_feature(backbone, im)
            self.calls["backbone"] += 1
            for tag, net in self.visual.items():
                x = torch.from_numpy(project(visual))
                if tag in adapt.TUNED:
                    x = adapt.features(x, text, w, h)
                out = net(x[None].contiguous(memory_format=torch.channels_last))[0][0]
                b = model.predict(
                    net, out, w, h, self.profile == "print" and tag == "hierarchy"
                )
                cache[tag] = raw(b)
            if self.profile == "print":
                a = cache[self.specs[0]][0]
                return a[a[:, 5] == 0], None, None
            f = dense.feature(visual, text, w, h)
            line_input = lines.encode(text, w, h)
            pointer = (
                lines.predict(self.pointer, [line_input])[0]
                if line_input
                else np.empty((0, 6))
            )
            page = Page(
                {"grid": dense.infer(self.grid, [(f, w, h)])[0], "pointer": pointer},
                text,
                w,
                h,
                ink.raster(im),
            )
        p = graph.record(text, w, h, page.raster)
        b, probs = graph.predict(graph.load("g-transfer"), p)
        cache["g-transfer"] = raw(b)
        if self.old in self.names:
            cache[self.old] = page.combine(old()[self.old]["branches"])
        for mode in ["edges", "ink"]:
            key = mode + "-g-transfer"
            if key in self.names:
                cache[key] = branch(page, b, mode)
        if "short" in self.names:
            cache["short"] = raw(short.predict(p, text))
        a, _ = combine([resolve(cache, s) for s in self.specs])
        return a, p, probs

    def document(self, key, im, text):
        h, w = im.shape[:2]
        a, p, probs = self.predict(im, text)
        boxes = a[a[:, 4] >= np.array(self.cut)[a[:, 5].astype(int)]].copy()
        links, details = relate(boxes, p.q if p is not None else None, probs)
        boxes[:, :4] *= [w, h, w, h]
        nodes, edges = reconstruct(key, text, boxes.tolist(), w, h)
        for i, node in enumerate(nodes[: len(boxes)]):
            node.producer = "unify-" + self.profile
            node.attributes.update(details.get(i, {}))
        for i, j, score in links:
            edges.append(
                Edge(
                    source=nodes[i].nodeId,
                    target=nodes[j].nodeId,
                    kind="governedBy" if boxes[i, 5] == 0 else "answerFor",
                    producer="unify-graph",
                    confidence=score,
                    status="selected" if score >= 0.45 else "candidate",
                )
            )
        return nodes, edges


def manifest(profile):
    path = BASE / "sealed.json"
    z = read(path)
    files = {str(path.relative_to(ROOT)): sha(path)}
    hashes = dict(z["hashes"])
    if profile != "print":
        for folder in ["crossfit", "hardmine"]:
            parent = ROOT / "artifacts" / folder / "sealed.json"
            hashes.update(read(parent)["hashes"])
    for name, value in hashes.items():
        if name.endswith(
            (".pt", ".py", ".npy", "vocab.json", "sealed.json", ".pdparams")
        ):
            if sha(ROOT / name) != value:
                raise ValueError("changed model or source " + name)
            files[name] = value
    if profile != "primary":
        files[str(vision.WEIGHT)] = vision.DIGEST
    return z["decision"], files


def parse(images, out, profile, device="cpu"):
    start = time.monotonic()
    pin, files = manifest(profile)
    engine = Parser(profile, device, pin)
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    (out / "crops").mkdir()
    pages = [load_page(path, i, out) for i, path in enumerate(images)]
    paths = [(out / page.canonical.uri).resolve() for page in pages]
    if profile != "print":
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
        page.modelInputs = model_transforms(im.shape[1], im.shape[0], 1280)
        text = [] if profile == "print" else read(out / "ocr" / f"{page.pageId}.json")
        page.nodes, links = engine.document(page.pageId, im, text)
        edges.extend(links)
        for n in page.nodes:
            n.crop = crop_asset(out, page, im, n)
    config = {
        "profile": profile,
        "branches": engine.specs,
        "threshold": engine.cut,
        "layoutSize": 1280,
        "augment": False,
        "device": device,
        "passes": engine.calls,
    }
    prov = Provenance(
        layer="prediction",
        source="local",
        deploymentId="papermind-unify-" + profile,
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
    return verify(out / "document.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", default="free", choices=["primary", "free", "print"])
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    doc = parse(args.images, args.out, args.profile, args.device)
    print(doc.provenance.parameters, len(doc.edges), doc.attributes)
