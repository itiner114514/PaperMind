"""Local-only visual inspection of box labels on the duplicate audit list."""

import csv

import cv2
import numpy as np

from hardmine import BASE
from scripts.math_split import LOCK, SRC, annotations, read


def panel(k, eid):
    elements = annotations(k)
    e = next(v for v in elements if v["element_id"] == eid)
    group = [e] + [v for v in elements if v["parent_id"] == eid]
    im = cv2.imread(
        str(SRC / f"{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    h, w = im.shape[:2]
    b = np.rint(np.asarray([v["bbox"] for v in group]) * [w, h, w, h] / 1000).astype(
        int
    )
    padding = np.array([int(w * 0.035), int(h * 0.022)])
    lo = np.maximum(b[:, :2].min(0) - padding, 0)
    r, d = np.minimum(b[:, 2:].max(0) + padding, [w, h])
    crop = im[lo[1] : d, lo[0] : r]
    scale = min(570 / crop.shape[1], 215 / crop.shape[0])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for j, v in enumerate(b):
        x, y, z, t = np.rint((v - np.tile(lo, 2)) * scale).astype(int)
        cv2.rectangle(
            crop, (x, y), (z, t), (35, 177, 32) if not j else (31, 43, 220), 2
        )
    frame = np.full((258, 590, 3), 247, np.uint8)
    frame[33 : 33 + crop.shape[0], 10 : 10 + crop.shape[1]] = crop
    cv2.putText(
        frame,
        k + "  " + eid,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.59,
        (88, 62, 34),
        1,
        cv2.LINE_AA,
    )
    return frame


def review():
    from hardmine.audit import preview

    preview(["955", "313"])
    data = read(LOCK)["pages"]
    allowed = {r["group"] for r in data if r["split"] == "full"}
    lookup = {r["key"]: r["group"] for r in data}
    frames = []
    with (BASE / "copies.csv").open() as f:
        for row in csv.DictReader(f):
            u, v = row["reference"], row["copy"]
            if (u, v) not in [("003", "398"), ("045", "311"), ("270", "1938")] or float(
                row["iou"]
            ) >= 0.25:
                continue
            assert lookup[u] == lookup[v] and lookup[u] in allowed
            frames.append(np.hstack([panel(u, row["id1"]), panel(v, row["id2"])]))
    dest = BASE / "review"
    dest.mkdir(exist_ok=True)
    assert len(frames) == 3
    cv2.imwrite(str(dest / "pairs.jpg"), np.vstack(frames))


if __name__ == "__main__":
    review()
