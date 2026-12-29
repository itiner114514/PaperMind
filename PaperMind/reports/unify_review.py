"""Local visual QA of the coordinate changes. Never include any of these outputs in the release."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/unify"


def examples():
    with (BASE / "edits.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        a, b = [np.array(json.loads(row[k])) for k in ("before", "after")]
        ratio = np.prod(b[2:] - b[:2]) / np.prod(a[2:] - a[:2])
        category = (
            "large"
            if ratio > 5
            else "manual"
            if any(
                k in row["action"]
                for k in ("repair_slot", "remove_work", "printed_review")
            )
            else "other"
        )
        yield category, float(ratio), row, a, b


def card(item):
    _, ratio, r, a, b = item
    im = cv2.imread(str(ROOT / f"data/math/{r['page']}.jpg"))
    h, w = im.shape[:2]
    scale = [w, h, w, h]
    u = np.r_[np.minimum(a[:2], b[:2]) - 0.023, np.maximum(a[2:], b[2:]) + 0.023].clip(
        0, 1
    )
    x, y, t, d = (u * scale).astype(int)
    out = im[y:d, x:t]
    z = min(356 / (t - x), 210 / (d - y))
    out = cv2.resize(out, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    for box, color in [(a, (20, 80, 232)), (b, (74, 150, 0))]:
        v = np.rint((box * scale - [x, y, x, y]) * z).astype(int)
        cv2.rectangle(out, v[:2], v[2:], color, 2)
    cell = np.full((246, 368, 3), 249, np.uint8)
    left = (368 - out.shape[1]) // 2
    cell[28 : 28 + out.shape[0], left : left + out.shape[1]] = out
    cv2.putText(
        cell,
        f"{r['page']}  {r['id']}  x{ratio:.2f}",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (60, 55, 40),
        1,
        cv2.LINE_AA,
    )
    return cell


if __name__ == "__main__":
    data = list(examples())
    for tag in ["large", "manual", "other"]:
        group = sorted((v for v in data if v[0] == tag), key=lambda v: -v[1])
        for start in range(0, len(group), 20):
            p = BASE / "review" / f"{tag}-{start // 20:02}.jpg"
            if p.exists():
                continue
            p.parent.mkdir(exist_ok=True)
            block = np.full((1230, 1472, 3), 255, np.uint8)
            for i, rec in enumerate(group[start : start + 20]):
                y, x = divmod(i, 4)
                block[y * 246 : (y + 1) * 246, x * 368 : (x + 1) * 368] = card(rec)
            assert cv2.imwrite(str(p), block)
            print(p.name, flush=True)
