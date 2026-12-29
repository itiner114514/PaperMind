"""Versioned interchange format. Coordinates always refer to the upright page."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Id = Annotated[str, Field(min_length=1, max_length=256)]
Sha = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Score = Annotated[float, Field(ge=0, le=1)]
Point = tuple[float, float]
Quad = tuple[Point, Point, Point, Point]
Matrix = tuple[
    tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]
IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(payload) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def rectangle(box):
    x, y, r, b = box
    if not (x < r and y < b):
        raise ValueError("Invalid xyxy")
    return ((x, y), (r, y), (r, b), (x, b))


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Asset(Record):
    uri: Id
    sha256: Sha
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class Node(Record):
    # The vocabulary is open: a newer producer may introduce a formula or a chart.
    nodeId: Id
    kind: Id
    quad: Quad
    bbox: tuple[float, float, float, float]
    producer: Id
    confidence: Score | None = None
    text: str | None = None
    status: Literal[
        "candidate", "accepted", "review", "unassigned", "unprocessed", "source"
    ] = "candidate"
    crop: Asset | None = None
    derivedFrom: list[Id] = Field(default_factory=list)
    attributes: dict[str, JsonValue] = Field(default_factory=dict)

    @classmethod
    def from_quad(cls, quad, **kwargs):
        xs, ys = zip(*quad)
        return cls(quad=quad, bbox=(min(xs), min(ys), max(xs), max(ys)), **kwargs)

    @model_validator(mode="after")
    def geometry(self):
        pts = self.quad * 2
        for i in range(4):
            a, b, c = pts[i : i + 3]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cross <= 0:
                raise ValueError("Expected convex clockwise quad in image coordinates")
        xs, ys = zip(*self.quad)
        box = (min(xs), min(ys), max(xs), max(ys))
        if any(abs(a - b) > 1e-4 for a, b in zip(box, self.bbox)):
            raise ValueError("bbox disagrees with quad")
        if self.kind == "text_line" and self.text is None:
            raise ValueError("text_line needs a transcription, possibly empty")
        return self


class Edge(Record):
    # References are snapshot-wide so continuesOn may cross pages.
    source: Id
    target: Id
    kind: Id
    producer: Id
    confidence: Score | None = None
    status: Literal["candidate", "selected", "verified"] = "candidate"
    attributes: dict[str, JsonValue] = Field(default_factory=dict)


class Transform(Record):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    matrix: Matrix
    inverse: Matrix

    @model_validator(mode="after")
    def validate_inverse(self):
        for i in range(3):
            for j in range(3):
                val = sum(self.matrix[i][k] * self.inverse[k][j] for k in range(3))
                if abs(val - int(i == j)) > 1e-5:
                    raise ValueError("Invalid inverse matrix")
        return self


class Page(Record):
    pageId: Id
    pageIndex: int = Field(ge=0)
    original: Asset
    canonical: Asset
    rawToCanonical: Transform
    modelInputs: dict[str, Transform] = Field(default_factory=dict)
    nodes: list[Node]
    attributes: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def bounds(self):
        w, h = self.canonical.width, self.canonical.height
        if (w, h) != (self.rawToCanonical.width, self.rawToCanonical.height):
            raise ValueError("Canonical dimensions and transform disagree")
        for n in self.nodes:
            if any(not (0 <= x <= w and 0 <= y <= h) for x, y in n.quad):
                raise ValueError(f"Off-page node {n.nodeId}")
        return self


class Provenance(Record):
    layer: Literal["prediction", "annotation", "revision"]
    source: Id
    bundleId: Id | None = None
    deploymentId: Id | None = None
    parentSnapshotId: Id | None = None
    modelHashes: dict[str, Sha] = Field(default_factory=dict)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def requirements(self):
        if self.layer == "prediction" and not (
            self.bundleId and self.modelHashes and self.deploymentId
        ):
            raise ValueError("Prediction must pin its deployed bundle")
        if self.layer == "revision" and not self.parentSnapshotId:
            raise ValueError("Missing parent snapshot")
        return self


class Document(Record):
    schemaVersion: Literal["1.0"] = "1.0"
    documentId: Id
    snapshotId: Id
    createdAt: datetime = Field(default_factory=lambda: datetime.now(UTC))
    provenance: Provenance
    pages: list[Page] = Field(min_length=1)
    edges: list[Edge] = Field(default_factory=list)
    attributes: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def integrity(self):
        if self.createdAt.tzinfo is None:
            raise ValueError("Timezone required")
        if len({p.pageId for p in self.pages}) != len(self.pages):
            raise ValueError("Duplicate pageId")
        if [p.pageIndex for p in self.pages] != list(range(len(self.pages))):
            raise ValueError("Pages must have contiguous zero-based indices")
        ids = {}
        for p in self.pages:
            for n in p.nodes:
                if n.nodeId in ids:
                    raise ValueError("Duplicate nodeId")
                ids[n.nodeId] = p.pageId
        chosen = {}
        seen = set()
        for e in self.edges:
            key = e.source, e.target, e.kind
            if (
                key in seen
                or e.source == e.target
                or e.source not in ids
                or e.target not in ids
            ):
                raise ValueError(f"Bad edge {key}")
            seen.add(key)
            if e.kind == "belongsTo":
                if ids[e.source] != ids[e.target]:
                    raise ValueError("belongsTo cannot cross pages")
                if e.status != "candidate":
                    if e.source in chosen:
                        raise ValueError("Multiple selected parents")
                    chosen[e.source] = e.target
        for source, child in chosen.items():
            visited = {source}
            while child in chosen:
                if child in visited:
                    raise ValueError("Parent cycle")
                visited.add(child)
                child = chosen[child]
        return self

    def save(self, path: Path):
        # Revalidate mutable containers at the boundary, never replace a snapshot.
        validated = Document.model_validate(self.model_dump())
        with path.open("x", encoding="utf-8") as f:
            f.write(validated.model_dump_json(indent=2) + "\n")

    @classmethod
    def read(cls, path: Path):
        return cls.model_validate_json(path.read_bytes())
