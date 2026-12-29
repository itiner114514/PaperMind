"""Single invocation = immutable multi-page prediction snapshot."""

import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .document import Asset, Document, Page, Provenance, digest, sha
from .geometry import model_transforms, rectify, upright_matrix

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT / "artifacts/layout/weights/best.pt"
HEAD = ROOT / "artifacts/recognition/best.pdparams"
MODELS = {
    "layout": LAYOUT,
    "lineDetection": ROOT / "models/PP-OCRv5_mobile_det_infer/inference.pdiparams",
    "lineGraph": ROOT / "models/PP-OCRv5_mobile_det_infer/inference.json",
    "recognitionBase": ROOT / "models/PP-OCRv5_mobile_rec_pretrained.pdparams",
    "dictionary": ROOT / "vendor/ppocr/utils/dict/ppocrv5_dict.txt",
    "architecture": ROOT / "vendor/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml",
}
LABELS = ("question", "instruction", "response_slot")


def provenance(layout, head, params, structure=None):
    files = {**MODELS, "layout": layout}
    if head is not None:
        files["recognitionHead"] = head
    if structure is not None:
        files["structure"] = structure
    hashes = {label: sha(path) for label, path in files.items()}
    code = {p.name: sha(p) for p in (ROOT / "papermind").glob("*.py")}
    params = {**params, "pipelineHash": digest(code)}
    return Provenance(
        layer="prediction",
        source="local",
        deploymentId="local-development",
        bundleId=digest([hashes, params]),
        modelHashes=hashes,
        parameters=params,
    )


def load_page(src, index, folder):
    with Image.open(src) as raw:
        orient = raw.getexif().get(274, 1)
        w, h = raw.size
        canonical = ImageOps.exif_transpose(raw).convert("RGB")
    rawhash = sha(src)
    ident = f"p{index:04}-{rawhash[:12]}"
    original = folder / (ident + ".original" + src.suffix.lower())
    shutil.copyfile(src, original)
    path = folder / (ident + ".png")
    Image.fromarray(np.asarray(canonical)).save(path)
    cw, ch = canonical.size
    page = Page(
        pageId=ident,
        pageIndex=index,
        original=Asset(uri=original.name, sha256=rawhash, width=w, height=h),
        canonical=Asset(uri=path.name, sha256=sha(path), width=cw, height=ch),
        rawToCanonical=upright_matrix(w, h, orient),
        modelInputs=model_transforms(cw, ch),
        nodes=[],
        attributes={"exifOrientation": orient},
    )
    return page


def crop_asset(out, page, im, node):
    x, y, r, b = node.bbox
    if node.kind == "text_line":
        crop = rectify(im, node.quad)
    else:
        crop = im[int(y) : int(np.ceil(b)), int(x) : int(np.ceil(r))]
    path = out / "crops" / f"{node.nodeId}.png"
    if not cv2.imwrite(str(path), crop):
        raise OSError(str(path))
    h, w = crop.shape[:2]
    return Asset(uri=str(path.relative_to(out)), sha256=sha(path), width=w, height=h)


def predict_page(page, model, lines, out, params, net=None):
    im = cv2.imread(str(out / page.canonical.uri))
    result = model.predict(
        source=im,
        imgsz=params["layoutSize"],
        conf=params["detConf"],
        iou=params["nmsIoU"],
        device=params["device"],
        rect=False,
        verbose=False,
    )[0]
    from .structure import reconstruct

    boxes = [
        b for b in result.boxes.data.tolist() if b[2] - b[0] >= 1 and b[3] - b[1] >= 1
    ]
    h, w = im.shape[:2]
    page.nodes, edges = reconstruct(
        page.pageId, lines, boxes, w, h, net, params.get("settings")
    )
    for node in page.nodes:
        node.crop = crop_asset(out, page, im, node)
    return edges


def bundle_files(name):
    budget, method = name.split("-")
    if budget not in {"cold", "full"} or method not in {"v1", "c"}:
        raise ValueError(name)
    root = ROOT / "artifacts/comparison"
    config = json.loads((ROOT / "configs/comparison.json").read_text())[budget]
    layout = LAYOUT if budget == "cold" else root / "layout/weights/best.pt"
    head = HEAD if budget == "cold" else root / "rec/best.pdparams"
    structure = root / budget / "structure.pt" if method == "c" else None
    return layout, head, structure, config


def parse(
    paths, out, layout=LAYOUT, head=HEAD, device="cpu", confidence=0.25, bundle=None
):
    from ultralytics import YOLO

    if not paths or not 0 < confidence < 1:
        raise ValueError("Provide images and a threshold in (0, 1)")
    structure = None
    config = {"size": 1280, "settings": {}}
    if bundle:
        if head != HEAD or layout != LAYOUT:
            raise ValueError("Bundle pins layout and recognition weights")
        layout, head, structure, config = bundle_files(bundle)
    params = {
        "layoutSize": config["size"],
        "lineLongSide": 1600,
        "device": device,
        "detConf": confidence,
        "nmsIoU": 0.65,
        "recognitionHeight": 48,
        "geometry": "structure-v3" if structure else "geometry-v1",
        "settings": config["settings"] if structure else {},
        "rawLineOrder": "topLeftYX",
    }
    prov = provenance(layout, head, params, structure)
    start = time.perf_counter()
    net = None
    if structure:
        from .structure import load_net

        net = load_net(structure)
    model = YOLO(layout)
    if tuple(model.names[i] for i in range(len(model.names))) != LABELS:
        raise ValueError("Expected three PaperMind classes in label order")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    (out / "crops").mkdir()
    pages = [load_page(src, i, out) for i, src in enumerate(paths)]
    for page in pages:
        page.modelInputs = model_transforms(
            page.canonical.width, page.canonical.height, params["layoutSize"]
        )
    # Paddle and PyTorch stay in different processes and Python environments.
    cmd = [
        str(ROOT / ".ocr/bin/python"),
        "-m",
        "papermind.ocr",
        "--out",
        str(out.resolve() / "ocr"),
    ]
    if head is not None:
        cmd.extend(["--head", str(head.resolve())])
    if net is not None:
        cmd.append("--visual")
    cmd.extend(str(out.resolve() / p.canonical.uri) for p in pages)
    subprocess.run(cmd, check=True, cwd=ROOT)
    edges = []
    for page in pages:
        lines = json.loads((out / "ocr" / f"{page.pageId}.json").read_text())
        edges.extend(predict_page(page, model, lines, out, params, net))
    if prov != provenance(layout, head, params, structure):
        raise RuntimeError(
            "Model or code changed while inferring; cannot seal snapshot"
        )
    doc = Document(
        documentId=digest([p.original.sha256 for p in pages]),
        snapshotId=str(uuid.uuid4()),
        pages=pages,
        edges=edges,
        provenance=prov,
        attributes={"wallSeconds": time.perf_counter() - start},
    )
    doc.save(out / "document.json")
    verify(out / "document.json")
    return doc


def verify(path):
    doc = Document.read(path)
    for page in doc.pages:
        for asset in (
            page.original,
            page.canonical,
            *(n.crop for n in page.nodes if n.crop),
        ):
            target = (path.parent / asset.uri).resolve()
            if (
                not target.is_relative_to(path.parent.resolve())
                or sha(target) != asset.sha256
            ):
                raise ValueError(f"Asset hash/path mismatch: {asset.uri}")
            with Image.open(target) as im:
                if im.size != (asset.width, asset.height):
                    raise ValueError(f"Image size mismatch: {asset.uri}")
    return doc
