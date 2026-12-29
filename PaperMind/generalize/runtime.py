"""One detector prediction at one size per image. All methods share the same OCR lines."""

from functools import lru_cache

import numpy as np

from generalize import anchors, elements
from generalize.detector import WORK
from papermind.document import Edge, Node, rectangle
from papermind.structure import KINDS, load_net, reconstruct
from scripts.math_split import ROOT, RUN, read
from stage2 import refine


@lru_cache
def structure():
    return load_net(RUN / "full/structure.pt")


@lru_cache
def old_refiners():
    return [
        refine.load(ROOT / "artifacts/stage2/mixed" / f"net{s}.pt")
        for s in (42, 73, 101)
    ]


@lru_cache
def learned(tag):
    return [elements.load(WORK / f"graph-{tag}" / "net42.pt")]


@lru_cache
def settings():
    return read(ROOT / "configs/comparison.json")["full"]["settings"]


@lru_cache
def line_model():
    return anchors.load(WORK / "anchors.pt")


class Inference:
    def __init__(self, tag, raw, lines, w, h):
        self.tag, self.raw, self.lines, self.w, self.h = tag, raw, lines, w, h
        self.b = raw[raw[:, 5] < 3].copy()
        self.old = None
        self.graph = None
        self.rel = None
        self.records = {}
        self.text = None

    def ranked(self, method):
        if method in self.records:
            return self.records[method]
        b = self.b
        if method == "C":
            out = b.copy()
        elif method in ("anchored", "line_graph"):
            base = self.ranked("blend" if method == "anchored" else "graph")
            if self.lines:
                if self.text is None:
                    self.text = anchors.boxes(
                        line_model(), *anchors.encode(self.lines, self.w, self.h)
                    )
                out = anchors.corroborate(base, self.text)
            else:
                out = base
        elif method == "S2":
            if not len(b):
                return b.copy()
            if self.old is None:
                self.old = refine.predict(
                    old_refiners(), refine.encode(b, self.lines, self.w, self.h)
                )
            out = refine.adjust(b, *self.old, 0.5, (b[:, 5] != 2)[:, None], 1.0)
        else:
            if self.graph is None:
                self.graph = elements.view(
                    self.raw, self.lines, self.w, self.h, structure()
                )
                if self.graph is None:
                    return b.copy()
                self.rel = elements.predict(learned(self.tag), self.graph)
            p = self.graph.proposals
            q, d, _ = self.rel
            if method == "graph":
                a, t = [0.60, 0.65, 0.32], [0.9, 0.8, 0.25]
            elif method == "rank":
                a, t = [0.6, 0.65, 0.32], [0.0, 0.0, 0.0]
            elif method == "context":
                a, t = [0.78, 0.85, 0.48], [0.9, 0.8, 0.25]
            elif method == "blend":
                if len(b):
                    self.ranked("S2")
                    q = q.copy()
                    d = d.copy()
                    q[: len(b)] = 0.6 * q[: len(b)] + 0.4 * self.old[0]
                    d[: len(b)] = 0.6 * d[: len(b)] + 0.4 * self.old[1]
                a, t = [0.68, 0.73, 0.40], [1.0, 0.85, 0.12]
            else:
                raise ValueError(method)
            out = refine.adjust(
                p,
                q,
                d,
                np.choose(p[:, 5].astype(int), a),
                np.choose(p[:, 5].astype(int), t)[:, None],
                1.35,
            )
        self.records[method] = out
        return out

    def document(self, k, policy, explain=False):
        method = policy["method"]
        b = self.ranked(method)
        raw = refine.pixels(b, self.w, self.h)
        threshold = policy["threshold"]
        idx = [i for i, r in enumerate(raw) if r[4] >= threshold[int(r[5])]]
        boxes = [raw[i] for i in idx]
        nodes, edges = reconstruct(
            k, self.lines, boxes, self.w, self.h, structure(), settings()
        )
        for node in nodes:
            if node.producer == "layout":
                node.producer = "generalize-" + method
        if explain and self.graph is not None and method not in ("C", "S2"):
            # Export typed links for directly matched elements. No ground truth lookup.
            self.explain(k, b, idx, nodes, edges)
        return raw, nodes, edges

    def explain(self, k, b, idx, nodes, edges):
        g = self.graph
        dims = np.array([self.w, self.h, self.w, self.h])
        scaled = b[:, :4] * dims
        good = (scaled[:, 2] - scaled[:, 0] >= 1) & (scaled[:, 3] - scaled[:, 1] >= 1)
        pos = np.flatnonzero(good)[idx]
        targets = {p: nodes[i] for i, p in enumerate(pos)}
        mapping = {}
        for i, element in enumerate(g.elements):
            typ = int(element[5])
            if typ == 0:
                mapping[i] = f"{k}-l{i:03}"
            elif typ == 1:
                exact = np.flatnonzero(
                    (self.b[:, :4] == element[:4]).all(1) & (self.b[:, 5] == 2)
                )
                if len(exact) and exact[0] in targets:
                    mapping[i] = targets[exact[0]].nodeId
            elif typ == 2 and element[4] >= 0.25:
                name = f"{k}-figure{i:03}"
                nodes.append(
                    Node.from_quad(
                        nodeId=name,
                        kind="figure",
                        producer="generalize-layout",
                        quad=rectangle(element[:4] * dims),
                        confidence=element[4],
                    )
                )
                mapping[i] = name
        for i, node in targets.items():
            if node.kind not in KINDS[:2]:
                continue
            node.attributes["proposal"] = "ocr" if i >= g.original else "detector"
            if i >= len(g.edges):
                node.attributes["proposal"] = "line_anchor"
                continue
            for j, el in enumerate(g.edges[i]):
                score, inside = self.rel[2][i, j]
                if el not in mapping or score < 0.5:
                    continue
                edges.append(
                    Edge(
                        source=mapping[el],
                        target=node.nodeId,
                        kind="elementOf",
                        status="candidate",
                        confidence=float(score),
                        producer="generalize-relations",
                        attributes={"jointMembershipAndInclusion": float(inside)},
                    )
                )
