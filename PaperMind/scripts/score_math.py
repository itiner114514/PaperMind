"""One-to-one page scoring. Labels are consumed only after predictions exist."""

import re
import unicodedata
from collections import Counter

import numpy as np

from papermind.structure import KINDS, area, intersection, line_boxes, overlap
from scripts.math_split import CLASSES
from scripts.train_structure import targets


def norm(text):
    return re.sub(
        r"\s+",
        "",
        unicodedata.normalize("NFKC", re.sub(r"\{[^{}]*区域[^{}]*\}", "", text or "")),
    )


def plain(e):
    text = e.get("text") or ""
    return (
        e["element_type"] in ("Question", "Instruction")
        and e["content_format"] == "plain_text"
        and e["attributes"].get("text_evaluation_eligible")
        and not re.search(r"<[^>]+>|\$", text)
        and len(norm(text)) >= 2
    )


def match(boxes, truth):
    """Confidence-ordered one-to-one matching (no GT reuse at IoU .50)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 6)
    iou = overlap(boxes[:, :4], truth[:, :4])
    iou[boxes[:, 5, None] != truth[None, :, 4]] = 0
    hits = {}
    for i in np.argsort(-boxes[:, 4], kind="stable"):
        j = int(iou[i].argmax())
        if iou[i, j] >= 0.5:
            hits[int(i)] = j
            iou[:, j] = 0
    return hits


def ap50(pairs, n):
    if not n or not pairs:
        return 0.0
    hits = np.array([v for _, v in sorted(pairs, key=lambda item: -item[0])]).cumsum()
    precision = hits / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    # COCO-style 101-point precision envelope, one IoU threshold.
    idx = np.searchsorted(hits / n, np.linspace(0, 1, 101), side="left")
    return float(np.r_[envelope, 0][idx].mean())


def rate(tp, pred, gt):
    return {
        "correct": tp,
        "predicted": pred,
        "reference": gt,
        "precision": tp / max(pred, 1),
        "recall": tp / max(gt, 1),
        "f1": 2 * tp / max(1, pred + gt),
    }


def page_score(gt, lines, raw, nodes, edges, w, h):
    truth = np.array(
        [[*e["bbox"], list(CLASSES).index(e["element_type"])] for e in gt], float
    )
    truth[:, :4] *= np.array([w, h, w, h]) / 1000
    regions = [n for n in nodes if n.kind in KINDS]
    ocr = [n for n in nodes if n.kind == "text_line"]
    b = [[*r.bbox, r.confidence, KINDS.index(r.kind)] for r in regions]
    hits = match(b, truth)
    extra = [
        box for box, r in zip(b, regions, strict=True) if r.producer == "structure-v3"
    ]
    ranked = raw + extra
    found = match(ranked, truth)
    ap = [
        [(v[4], int(j in found)) for j, v in enumerate(ranked) if v[5] == c]
        for c in range(3)
    ]
    m = Counter(
        layout_tp=len(hits), layout_pred=len(b), layout_gt=len(gt), added=len(extra)
    )
    for c, kind in enumerate(KINDS):
        m[kind + "_gt"] = int(sum(truth[:, 4] == c))
        m[kind + "_tp"] = int(sum(truth[j, 4] == c for j in hits.values()))
        m[kind + "_pred"] = sum(v[5] == c for v in b)
    indices = {r.nodeId: i for i, r in enumerate(regions)}
    binding = {
        e.source: indices[e.target]
        for e in edges
        if e.kind == "belongsTo" and e.status == "selected"
    }
    # Group text in reading order. Small baseline jitter must not invert options.
    by_region = {}
    for i, l in enumerate(ocr):
        if l.nodeId in binding and l.status == "accepted":
            by_region.setdefault(binding[l.nodeId], []).append(i)
    reverse = {j: i for i, j in hits.items()}
    a = line_boxes(lines, w, h)
    cover = intersection(a, truth[:, :4] / [w, h, w, h]) / area(a)[:, None]
    for j, e in enumerate(gt):
        if not plain(e):
            continue
        ref = norm(e["text"])
        m["plain"] += 1
        # The subset for OCR alone is defined by geometry, never OCR confidence/text.
        loc = np.flatnonzero(cover[:, j] >= 0.55)
        if len(loc) == 1:
            m["single"] += 1
            m["single_exact"] += int(norm(lines[loc[0]]["text"]) == ref)
        if j not in reverse:
            m["unmatched"] += 1
            continue
        ii = by_region.get(reverse[j], [])
        if not ii:
            m["no_text"] += 1
            continue
        med = np.median(a[ii, 3] - a[ii, 1])
        order = sorted(ii, key=lambda i: a[i, 1])
        rows = []
        for i in order:
            if not rows or a[i, 1] - a[rows[-1][0], 1] > 0.55 * med:
                rows.append([])
            rows[-1].append(i)
        text = "".join(
            ocr[i].text for row in rows for i in sorted(row, key=lambda i: a[i, 0])
        )
        if norm(text) == ref:
            m["exact"] += 1
        else:
            m["mismatch"] += 1
    # Geometric assignment to GT regions is weak supervision, not a human line label.
    roles, owners = targets(lines, w, h, gt)
    for i, line in enumerate(ocr):
        if roles[i] < 0:
            continue
        printed = roles[i] in (0, 1)
        m["attach_gt"] += int(printed)
        if line.status != "accepted":
            continue
        m["attach_pred"] += 1
        j = binding.get(line.nodeId)
        if printed and hits.get(j) == owners[i]:
            m["attach_tp"] += 1
    return {"counts": dict(m), "ap": ap}


def aggregate(rows):
    counts = Counter()
    for r in rows:
        counts.update(r["counts"])
    ap = [
        ap50([v for r in rows for v in r["ap"][i]], counts[k + "_gt"])
        for i, k in enumerate(KINDS)
    ]
    scores = {
        k: rate(*(counts[k + "_" + v] for v in ["tp", "pred", "gt"]))
        for k in ("layout", "attach", *KINDS)
    }
    assert counts["plain"] == sum(
        counts[k] for k in ["unmatched", "no_text", "mismatch", "exact"]
    )
    return dict(
        pages=len(rows),
        mAP50=float(np.mean(ap)),
        AP50=dict(zip(KINDS, ap)),
        **scores,
        plainRecall=counts["exact"] / max(1, counts["plain"]),
        singleOCR=counts["single_exact"] / max(1, counts["single"]),
        counts=dict(counts),
    )
