"""Generate numbered strips to transcribe from images, without model text."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from papermind.geometry import rectify

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/review"


def candidates(key):
    page = cv2.imread(str(ROOT / f"data/dev/{key}.jpg"))
    h, w = page.shape[:2]
    elems = json.loads((ROOT / f"data/dev/{key}.json").read_text())["gt"]["elements"]
    boxes = [
        np.array(e["bbox"]) * [w, h, w, h] / 1000
        for e in elems
        if e["element_type"] in ("Question", "Instruction")
    ]
    lines = json.loads((ROOT / "data/ocr_raw" / (key + ".json")).read_text())
    for i, line in enumerate(lines):
        q = np.float32(line["quad"])
        x, y = q.mean(axis=0)
        if not any(a <= x <= c and b <= y <= d for a, b, c, d in boxes):
            continue
        crop = rectify(page, q)
        if crop.shape[1] / crop.shape[0] >= 3:
            yield f"{key}-{i}", crop


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    records = []
    for key in sys.argv[1:]:
        for label, crop in candidates(key):
            h, w = crop.shape[:2]
            s = min(38 / h, 640 / w)
            img = cv2.resize(
                crop, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA
            )
            strip = np.full((42, 740, 3), 245, np.uint8)
            cv2.putText(strip, label, (2, 27), 0, 0.57, (20, 20, 20), 1, cv2.LINE_AA)
            strip[1 : 1 + img.shape[0], 92 : 92 + img.shape[1]] = img
            records.append(strip)
    for i in range(0, len(records), 64):
        group = records[i : i + 64]
        if len(group) % 2:
            group.append(np.full_like(group[0], 255))
        img = np.hstack([np.vstack(col) for col in np.split(np.array(group), 2)])
        print(i // 64, len(group))
        cv2.imwrite(str(OUT / f"{sys.argv[1]}-{i // 64}.png"), img)
