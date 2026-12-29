"""Lossless Task 2 metadata adapter. No prediction model reads this layer."""

import json
from pathlib import Path

from .document import (
    Asset,
    Document,
    Edge,
    Node,
    Page,
    Provenance,
    digest,
    rectangle,
    sha,
)
from .geometry import upright_matrix

CLASSES = {
    "Question": "question",
    "Instruction": "instruction",
    "ResponseSlot": "response_slot",
}


def from_task2(path: Path) -> Document:
    raw = json.loads(path.read_text())
    w, h = raw["image_width"], raw["image_height"]
    page_id = raw["sample_id"]
    img = path.with_suffix(".jpg")
    if sha(img) != raw["sha256"]:
        raise ValueError(f"Checksum failed: {path.name}")
    asset = Asset(uri=img.name, sha256=raw["sha256"], width=w, height=h)
    if raw["gt"]["coordinate_system"] != "normalized_1000":
        raise ValueError("Unknown coordinate system")
    nodes, edges = [], []
    for e in raw["gt"]["elements"]:
        typ = e["element_type"]
        x, y, r, b = e["bbox"]
        node = Node.from_quad(
            quad=rectangle((w * x / 1000, h * y / 1000, w * r / 1000, h * b / 1000)),
            nodeId=page_id + "/" + e["element_id"],
            kind=CLASSES.get(typ, typ.lower()),
            text=e.get("text"),
            producer="ExamOCRBench/Task2",
            status="source",
            attributes={"upstream": e},
        )
        nodes.append(node)
        if e["parent_id"]:
            edges.append(
                Edge(
                    source=node.nodeId,
                    target=page_id + "/" + e["parent_id"],
                    kind="belongsTo",
                    producer=node.producer,
                    status="verified",
                )
            )
    page = Page(
        pageId=page_id,
        pageIndex=0,
        original=asset,
        canonical=asset,
        rawToCanonical=upright_matrix(w, h, 1),
        nodes=nodes,
        attributes={"subject": raw["subject"]},
    )
    return Document(
        documentId="dev-" + page_id,
        snapshotId=digest(raw),
        pages=[page],
        edges=edges,
        provenance=Provenance(
            layer="annotation",
            source="ExamOCRBench/Task2",
            parameters={
                "revision": raw["revision"],
                "coordinateSystem": "normalized_1000",
            },
        ),
    )


def layout_labels(page: Page):
    rows = []
    w, h = page.canonical.width, page.canonical.height
    for node in page.nodes:
        if node.kind not in CLASSES.values():
            continue
        if not node.attributes["upstream"]["attributes"]["layout_evaluation_eligible"]:
            raise ValueError("quarantine incomplete annotation")
        x, y, r, b = node.bbox
        cls = list(CLASSES.values()).index(node.kind)
        rows.append(
            f"{cls} {(x + r) / (2 * w):.8f} {(y + b) / (2 * h):.8f} {(r - x) / w:.8f} {(b - y) / h:.8f}"
        )
    return rows


def add_development_lines(doc: Document, rows):
    """The machine-reviewed lines are a separate layer, never human gold."""
    from .fusion import associate

    page = doc.pages[0]
    for r in rows:
        page.nodes.append(
            Node.from_quad(
                quad=r["quad"],
                nodeId=page.pageId + "/line/" + r["id"],
                kind="text_line",
                producer="ai-visual-transcription-v1",
                status="source",
                text=r["text"],
                attributes={"humanVerified": False, "reviewId": r["id"]},
            )
        )
    # Keep geometric alignment explicitly separate from the original annotation tree.
    guesses = associate(page.nodes)
    for n in page.nodes:
        if n.kind == "text_line":
            n.status = "source"
    for e in guesses:
        e.status = "candidate"
    doc.edges.extend(guesses)
    doc.snapshotId = digest([doc.snapshotId, rows])
    return doc
