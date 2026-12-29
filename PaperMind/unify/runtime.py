"""Detection fusion at a fixed input size. Weights are fixed across pages."""

import numpy as np

from papermind.structure import overlap


def fuse(left, right, alpha=0.4, extra=0.72):
    """Match one to one, adjust compatible boxes, keep discounted new evidence."""
    a, s = left
    b, t = right
    if not len(a):
        return b.copy(), t.copy()
    if not len(b):
        return a.copy(), s.copy()
    out = a.copy()
    iou = overlap(a[:, :4], b[:, :4])
    iou[a[:, 5, None] != b[:, 5]] = 0
    out[:, 4] *= 1 - alpha * 0.6
    best = iou.max(axis=0)
    for i in np.argsort(-a[:, 4], kind="stable"):
        j = iou[i].argmax()
        v = iou[i, j]
        if v < 0.32:
            continue
        w = (v / 0.7).clip(max=1.0)
        c, d = a[i, 4], b[j, 4]
        out[i, 4] = (1 - alpha) * c + alpha * (d * w + 0.4 * c * (1 - w))
        frac = alpha * d / max((1 - alpha) * c + alpha * d, 0.001)
        out[i, :4] = (1 - frac) * a[i, :4] + frac * b[j, :4]
        iou[:, j] = 0
    keep = best < 0.32
    new = b[keep].copy()
    new[:, 4] *= extra * alpha
    return np.vstack([out, new]), np.r_[s, t[keep]]


def confirm(left, right, weight):
    """Score with the strongest compatible evidence without moving a good anchor."""
    a, s = left
    b, t = right
    if not len(a) or not len(b):
        return left
    iou = overlap(a[:, :4], b[:, :4])
    iou[a[:, 5, None] != b[:, 5]] = 0
    support = (((iou - 0.25) / 0.5).clip(0, 1) * b[None, :, 4]).max(1)
    out = a.copy()
    out[:, 4] = (1 - weight) * a[:, 4] + weight * support
    keep = iou.max(0) < 0.28
    new = b[keep].copy()
    new[:, 4] *= 0.65 * weight
    return np.vstack([out, new]), np.r_[s, t[keep]]


def combine(pairs):
    a = np.vstack([v[v[:, 5] == c] for c, (v, s) in enumerate(pairs)])
    o = np.concatenate([s[v[:, 5] == c] for c, (v, s) in enumerate(pairs)])
    return a, o


def schemes(family):
    base, group = (
        ("assisted", "edges") if family == "assisted" else ("independent", "ink")
    )
    new = group + "-g-transfer"
    return {
        base: base,
        new: new,
        base + "-confirm": [base, new, {"support": 0.33}],
        base + "-agreement": [
            [base, new, {"support": 0.33}],
            "short",
            {"support": 0.2},
        ],
        base + "-vote": [base, new, 0.48],
        base + "-line": [base, "g-transfer", 0.27],
        base + "-short": [base, "short", 0.26],
        base + "-both": [[base, new, 0.48], "short", 0.24],
        **(
            {
                base + "-tuned-confirm": [base, "tuned-unified", {"support": 0.31}],
                base + "-print-confirm": [base, "unified", {"support": 0.31}],
                base + "-tuned": [base, "tuned-unified", 0.26],
                base + "-print": [base, "unified", 0.24],
                base + "-layer": [base, "hierarchy", 0.24],
                base + "-all": [[base, new, 0.48], "hierarchy", 0.22],
            }
            if group == "ink"
            else {}
        ),
    }


def resolve(cache, spec):
    if isinstance(spec, str):
        return cache[spec]
    a, b, w = spec
    if isinstance(w, dict):
        return confirm(resolve(cache, a), resolve(cache, b), w["support"])
    return fuse(resolve(cache, a), resolve(cache, b), w)


def leaves(spec):
    if isinstance(spec, str):
        return {spec}
    return leaves(spec[0]) | leaves(spec[1])
