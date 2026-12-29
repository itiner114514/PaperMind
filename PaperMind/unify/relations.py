"""Predict links between detected regions. A missing OCR anchor never invents a parent."""

import numpy as np

from papermind.structure import area, intersection


def relate(a, q, prob, geometry=False):
    if prob is None or not len(a):
        return [], {}
    cov = intersection(a[:, :4], q) / area(q)[None, :]
    anchors = {}
    info = {}
    for i, row in enumerate(a):
        c = int(row[5])
        ids = np.flatnonzero(cov[i] >= 0.5)
        if not len(ids):
            continue
        d = np.abs(q[ids, :2] - row[:2])
        start = ids[np.argmin(d[:, 0] + 1.65 * d[:, 1])]
        anchors[i] = start
        if c == 0:
            last = ids[prob["end"][ids].argmax()]
            info[i] = {
                "firstLine": int(start),
                "lastLineCandidate": int(last),
                "endScore": float(prob["end"][last]),
            }
    result = []
    for i, h in anchors.items():
        c = int(a[i, 5])
        if c == 1:
            continue
        col = int(c == 2)
        ids = [j for j in anchors if a[j, 5] == 1 - col]
        if not ids:
            continue
        child = a[i, :4]
        values = []
        for j in ids:
            r = a[j, :4]
            gap = np.maximum(0, np.maximum(child[:2] - r[2:], r[:2] - child[2:]))
            dy = max(r[1] - child[1] - 0.01, 0)
            distance = 2 * gap[0] + gap[1] + dy * 3 + 0.25 * abs(child[0] - r[0])
            if col:
                distance += 0.8 * abs(child[1] - r[1])
                distance -= 0.08 * float(
                    intersection(child[None], r[None])[0, 0] / area(child[None])[0]
                )
            prior = np.exp(-max(distance, 0) / 0.12)
            edge = prob["parents"][h, col, anchors[j]]
            values.append(prior if geometry else 0.15 * prior + 0.85 * edge)
        best = int(np.argmax(values))
        result.append((i, ids[best], float(values[best])))
    return result, info
