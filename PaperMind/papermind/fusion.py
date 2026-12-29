"""Line membership is geometric evidence, distinct from OCR confidence."""

import cv2
import numpy as np

from .document import Edge, Node


def coverage(line, region):
    q = np.float32(line.quad)
    area, _ = cv2.intersectConvexConvex(q, np.float32(region.quad))
    return max(0.0, min(1.0, area / cv2.contourArea(q)))


def associate(nodes: list[Node]) -> list[Edge]:
    regions = [
        n for n in nodes if n.kind in ("question", "instruction", "response_slot")
    ]
    edges = []
    for line in (n for n in nodes if n.kind == "text_line"):
        scores = sorted(((coverage(line, r), r) for r in regions), key=lambda p: -p[0])
        candidates = [(v, r) for v, r in scores if v >= 0.25]
        binding = None
        if not candidates or candidates[0][0] < 0.55:
            status = "unassigned"
        elif len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.12:
            status = "review"
        else:
            binding = candidates[0][1]
            if binding.kind == "response_slot":
                status = "unprocessed"
            elif not line.text or (line.confidence or 0) < 0.70:
                status = "review"
            else:
                status = "accepted"
        # Flag likely mathematical notation; we do not reconstruct 2-D formulae.
        text = (line.text or "").strip()
        if status == "accepted" and (
            any(v in text for v in ("$", chr(92), "=×", "÷比", "^"))
            or text.startswith(("×", "÷", "="))
        ):
            status = "review"
            line.attributes["reviewReason"] = "possible_formula"
        line.status = status
        for frac, r in candidates:
            edges.append(
                Edge(
                    source=line.nodeId,
                    target=r.nodeId,
                    kind="belongsTo",
                    producer="geometry-v1",
                    confidence=frac,
                    status="selected" if r is binding else "candidate",
                    attributes={"measure": "intersectionOverLineArea"},
                )
            )
    return edges
