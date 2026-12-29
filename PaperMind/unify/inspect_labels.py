"""Local QA previews, never shipped as training data."""

import cv2
import numpy as np

from scripts.math_split import SRC, annotations, keys
from unify import BASE


def proposed():
    for k in keys("full"):
        a = annotations(k)
        for q in a:
            if q["element_type"] != "Question" or q["attributes"].get(
                "response_form"
            ) not in ("free_form_text", "calculation_steps"):
                continue
            slots = [r for r in a if r["parent_id"] == q["element_id"]]
            if len(slots) != 1:
                continue
            x, y, r, d = q["bbox"]
            u, t, c, b = slots[0]["bbox"]
            if (
                0.10 < (t - y) / (d - y) < 0.84
                and 0.65 < (b - y) / (d - y) < 1.23
                and (c - u) / (r - x) > 0.16
                and (b - t) > 16
                and min(d - t, b - t) > 0.2 * (d - y)
            ):
                yield k, q, slots[0]


def run():
    marks = []
    folder = BASE / "review"
    folder.mkdir(exist_ok=True)
    last = None
    for i, (k, q, slot) in enumerate(proposed()):
        if last != k:
            im = cv2.imread(
                str(SRC / f"{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            im = cv2.resize(im, (1000, 1000), interpolation=cv2.INTER_AREA)
            last = k
        if i % 30 == 0:
            page = np.full((10 * 114, 3 * 320, 3), 245, np.uint8)
        x, y, r, d = np.rint(q["bbox"]).astype(int)
        u, t, c, b = np.rint(slot["bbox"]).astype(int)
        crop = im.copy()
        cv2.rectangle(crop, (x, y), (r, d), (10, 170, 30), 2)
        cv2.rectangle(crop, (u, t), (c, b), (0, 30, 220), 2)
        crop = crop[max(0, y - 5) : d + 6, max(0, x - 5) : r + 6]
        scale = min(314 / crop.shape[1], 94 / crop.shape[0])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        j = i % 30
        top = (j // 3) * 114 + 16
        left = (j % 3) * 320 + 2
        page[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
        cv2.putText(
            page,
            str(i) + " " + k + " " + q["element_id"],
            (left, top - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (10, 50, 90),
            1,
            cv2.LINE_AA,
        )
        if j == 29:
            cv2.imwrite(str(folder / f"block{i // 30}.jpg"), page)
        marks.append([k, q["element_id"], x, y, r, d, t])
    cv2.imwrite(str(folder / f"block{(len(marks) - 1) // 30}.jpg"), page)
    print("inspect", len(marks))


if __name__ == "__main__":
    run()
