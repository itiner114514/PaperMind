import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from papermind.document import Asset, Document, Edge, Node, Page, Provenance, rectangle
from papermind.fusion import associate
from papermind.geometry import model_transforms, upright_matrix
from papermind.pipeline import load_page, verify


def node(id="a", kind="question", box=(0, 0, 50, 50), score=0.95):
    return Node.from_quad(
        nodeId=id,
        kind=kind,
        producer="test",
        quad=rectangle(box),
        confidence=score,
        text="数学" if kind == "text_line" else None,
    )


def document(nodes, edges=()):
    asset = Asset(uri="pg.jpg", sha256="0" * 64, width=100, height=100)
    pg = Page(
        pageId="p",
        pageIndex=0,
        original=asset,
        canonical=asset,
        rawToCanonical=upright_matrix(100, 100, 1),
        nodes=nodes,
    )
    return Document(
        documentId="d",
        snapshotId="v",
        pages=[pg],
        edges=list(edges),
        provenance=Provenance(layer="annotation", source="unit-test"),
    )


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_maps_corners_and_inverts(orientation):
    t = upright_matrix(30, 40, orientation)
    corners = np.array([[0, 30, 30, 0], [0, 0, 40, 40], [1, 1, 1, 1]])
    mapped = t.matrix @ corners
    assert set(zip(mapped[0], mapped[1])) == set(rectangle((0, 0, t.width, t.height)))
    np.testing.assert_allclose(t.inverse @ mapped, corners)


def test_native_orientation_and_asset_verification(tmp_path):
    im = Image.new("RGB", (16, 22))
    exif = Image.Exif()
    exif[274] = 6
    im.save(tmp_path / "in.jpg", exif=exif)
    doc = document([])
    page = load_page(tmp_path / "in.jpg", 0, tmp_path)
    assert page.canonical.width == 22 and page.canonical.height == 16
    doc.pages = [page]
    path = tmp_path / "doc.json"
    doc.save(path)
    assert verify(path) == doc
    with pytest.raises(FileExistsError):
        doc.save(path)
    (tmp_path / page.canonical.uri).write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(path)


def test_model_input_dimensions():
    transforms = model_transforms(1250, 2010)
    assert transforms["layout"].width == 1280
    assert max(transforms["lines"].width, transforms["lines"].height) == 1600


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("question", "accepted"),
        ("instruction", "accepted"),
        ("response_slot", "unprocessed"),
    ],
)
def test_assignment(kind, expected):
    line = node("l", "text_line", (1, 2, 20, 10))
    edges = associate([line, node(kind=kind)])
    assert line.status == expected
    assert edges[0].status == "selected" and edges[0].confidence == 1


def test_overlaps_low_confidence_and_orphans():
    line = node("l", "text_line", (2, 1, 20, 10))
    assert associate([line]) == [] and line.status == "unassigned"
    edges = associate([node(), node("b", "response_slot"), line])
    assert len(edges) == 2 and all(e.status == "candidate" for e in edges)
    assert line.status == "review"
    line.confidence = 0.1
    associate([node(), line])
    assert line.status == "review"


def test_schema_integrity():
    with pytest.raises(ValidationError):
        document([node(), node()])
    with pytest.raises(ValidationError):
        document([node(box=(-1, 0, 5, 8))])
    with pytest.raises(ValidationError):
        node(score=1.1)
    with pytest.raises(ValidationError):
        node(score=float("nan"))
    with pytest.raises(ValidationError):
        Node.from_quad(
            nodeId="a", kind="foo", producer="x", quad=[(0, 0), (2, 2), (2, 0), (0, 2)]
        )
    with pytest.raises(ValidationError):
        Provenance(layer="prediction", source="bad")
    with pytest.raises(ValidationError):
        Provenance(layer="revision", source="bad")


def test_cycles_and_cross_page_extension():
    def link(a, b, kind="belongsTo"):
        return Edge(source=a, target=b, kind=kind, status="selected", producer="test")

    with pytest.raises(ValidationError):
        document([node()], [link("a", "b")])
    with pytest.raises(ValidationError):
        document([node(), node("b")], [link("a", "b"), link("b", "a")])
    doc = document([node()])
    page = doc.pages[0].model_copy(
        update={"pageId": "p2", "pageIndex": 1, "nodes": [node("f", "formula")]}
    )
    doc.pages.append(page)
    doc.edges.append(link("a", "f", "continuesOn"))
    assert Document.model_validate_json(doc.model_dump_json()) == doc
    doc.edges = [link("a", "f")]
    with pytest.raises(ValidationError):
        Document.model_validate_json(doc.model_dump_json())


def test_json_schema_current():
    assert (
        json.loads(Path("configs/document.schema.json").read_text())
        == Document.model_json_schema()
    )


def test_formula_routes_to_review():
    line = node("l", "text_line", (1, 2, 20, 10))
    line.text = "2=×=3"
    associate([node(), line])
    assert (
        line.status == "review"
        and line.attributes["reviewReason"] == "possible_formula"
    )
