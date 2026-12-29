"""Rescreen all external train/validation/test pairs for shared content behind similar templates."""

import json
from functools import lru_cache

import cv2
import numpy as np

from scripts.math_split import read
from unify import BASE


@lru_cache(maxsize=32)
def descriptors(k):
    im = cv2.imread(str(BASE / f"cc/{k}.jpg"), cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    xy, d = cv2.SIFT_create(nfeatures=1900).detectAndCompute(im, None)
    return np.float32([p.pt for p in xy]), d


def screen(a, b):
    xy, u = descriptors(a)
    ab, v = descriptors(b)
    if u is None or v is None:
        return (0, 0, 0)
    match = cv2.FlannBasedMatcher(
        {"algorithm": 1, "trees": 4}, {"checks": 50}
    ).knnMatch(u, v, k=2)
    good = [x for x, y in match if x.distance < 0.69 * y.distance]
    if len(good) < 5:
        return (len(good), 0, 0)
    p = xy[[v.queryIdx for v in good]]
    q = ab[[v.trainIdx for v in good]]
    _, m = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
    if m is None:
        return (len(good), 0, 0)
    pts = p[m.ravel() == 1]
    span = cv2.contourArea(cv2.convexHull(pts)) if len(pts) > 3 else 0
    return (len(good), int(m.sum()), int(span))


def run():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    checks = read(BASE / "checks.json")
    out = []
    for d, a, b in checks["protected_review"]:
        n, m, s = screen(a, b)
        out.append([a, b, d, n, m, s])
    (BASE / "pairs.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)

    # Dense similarity screen across all partitions, irrespective of perceptual hash.
    def pixels(k):
        im = cv2.imread(str(BASE / f"cc/{k}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        im = cv2.resize(im, (80, 80), interpolation=cv2.INTER_AREA).astype("float32")
        f = im.ravel() - im.mean()
        return f / max(1.0, np.linalg.norm(f))

    data = [
        r for split in ["test", "val", "train"] for r in read(BASE / f"cc-{split}.json")
    ]
    z = np.stack([pixels(r["page_id"]) for r in data])
    m = z @ z.T
    held = m[29:, :29]
    ids = np.unravel_index(held.argmax(), held.shape)
    high = [
        (data[i + 29]["page_id"], data[j]["page_id"], float(held[i, j]))
        for i, j in zip(*np.where(held > 0.76), strict=True)
    ]
    internal = np.triu(m[29:, 29:], 1)
    print("max", held[ids], len(high), int((internal > 0.90).sum()), flush=True)
    compare = [[a, b, r, *screen(a, b)] for a, b, r in high]
    res = {
        "correlation_max": float(held.max()),
        "internal90": int((internal > 0.90).sum()),
        "protected": compare,
        "hash_pairs": out,
    }
    (BASE / "similarity.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    run()
