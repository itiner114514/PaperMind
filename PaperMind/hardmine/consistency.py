"""Compare annotations on independently photographed copies of a training page."""

import csv
from collections import Counter, defaultdict
from functools import lru_cache

import cv2
import numpy as np

from hardmine import BASE
from papermind.structure import overlap
from scripts.math_split import LOCK, SRC, annotations, read
from scripts.score_math import norm
from stage2.evaluate import save


@lru_cache(maxsize=4)
def detect(k):
    img = cv2.imread(
        str(SRC / f"{k}.jpg"), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
    )
    h, w = img.shape
    gray = cv2.resize(
        img,
        (round(1024 * w / max(w, h)), round(1024 * h / max(w, h))),
        interpolation=cv2.INTER_AREA,
    )
    pts, v = cv2.SIFT_create(nfeatures=2200).detectAndCompute(gray, None)
    return np.asarray([p.pt for p in pts], dtype="float32") / [
        gray.shape[1] / 1000,
        gray.shape[0] / 1000,
    ], v


def alignment(a, b):
    p, x = detect(a)
    q, y = detect(b)
    if x is None or y is None:
        return None
    cand = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 60}).knnMatch(
        x, y, k=2
    )
    pairs = [l for l, r in cand if l.distance < 0.7 * r.distance]
    if len(pairs) < 25:
        return None
    u = p[[v.queryIdx for v in pairs]]
    v = q[[v.trainIdx for v in pairs]]
    H, mask = cv2.findHomography(u, v, cv2.RANSAC, 4.0)
    if H is None or mask.sum() < 25 or mask.mean() < 0.45:
        return None
    pts = u[mask.ravel() == 1]
    if cv2.contourArea(cv2.convexHull(pts.astype("float32"))) < 120000:
        return None
    return H, pts


def project(b, H):
    x, y, r, d = b
    z = np.array([[x, y], [x, d], [r, y], [r, d]], np.float32)
    p = cv2.perspectiveTransform(z[None], H)[0]
    return np.r_[p.min(0), p.max(0)]


def candidates(g):
    ids = defaultdict(list)
    for e in g:
        text = norm(e.get("text"))
        if len(text) >= 5 and e["element_type"] in ("Question", "Instruction"):
            ids[(e["element_type"], text)].append(e)
    return {k: v[0] for k, v in ids.items() if len(v) == 1}


def audit():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    groups = read(LOCK)["pages"]
    ref = {r["group"]: r["key"] for r in groups if r["split"] == "full"}
    pairs = sorted(
        (ref[r["group"]], r["key"])
        for r in groups
        if r["split"] == "near_duplicate" and r["group"] in ref
    )
    rows = []
    count = Counter(pairs=len(pairs))
    for a, b in pairs:
        match = alignment(a, b)
        if not match:
            continue
        count["registered"] += 1
        H, pts = match
        old = candidates(annotations(a))
        new = candidates(annotations(b))
        for key in sorted(old.keys() & new.keys()):
            e, f = old[key], new[key]
            src = np.asarray(e["bbox"])
            x, y, r, d = src
            if (
                ((pts >= [x - 45, y - 45]) & (pts <= [r + 45, d + 45])).all(1)
            ).sum() < 3:
                continue
            want = np.array(f["bbox"])
            box = project(src, H)
            q = overlap(box[None], want[None]).item()
            count[key[0]] += 1
            count[key[0] + "_below50"] += int(q < 0.5)
            rows.append(
                [a, e["element_id"], b, f["element_id"], key[0], round(q, 5), len(pts)]
            )
    with (BASE / "copies.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reference", "id1", "copy", "id2", "type", "iou", "inliers"])
        w.writerows(sorted(rows, key=lambda r: r[5]))
    save(BASE / "copies.json", count)
    print(count)


if __name__ == "__main__":
    audit()
