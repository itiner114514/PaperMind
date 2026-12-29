"""Frozen teachers, offline. Only training pages get pseudo-labels."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
from ultralytics import YOLO

from advance import BASE, OLD, OUT, ROOT, data, keys, read, save, sha
from scripts.math_split import SRC


def infer(rows, path, file, ext, size):
    if file.exists():
        assert read(file)["hash"] == sha(path)
        return
    m = YOLO(path)
    print("teacher", path, size, m.names, flush=True)
    assert list(m.names.values())[:3] == ["question", "instruction", "response_slot"]
    result = {}

    def load(r):
        pic = (BASE / "cc" if ext else SRC) / (r["id"] + ".jpg")
        im = cv2.imread(str(pic), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        assert im is not None
        h, w = im.shape[:2]
        if max(w, h) > size * 1.25:
            im = cv2.resize(
                im,
                (round(w * size / max(w, h)), round(h * size / max(w, h))),
                interpolation=cv2.INTER_AREA,
            )
        return im

    start = time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for j in range(0, len(rows), 6):
            batch = rows[j : j + 6]
            out = m.predict(
                list(pool.map(load, batch)),
                device="mps",
                imgsz=size,
                conf=0.055,
                classes=[1, 2],
                iou=0.55,
                rect=False,
                augment=False,
                verbose=False,
            )
            for r, p in zip(batch, out):
                b = p.boxes
                result[r["id"]] = (
                    torch.cat([b.xyxyn, b.conf[:, None], b.cls[:, None]], 1)
                    .cpu()
                    .tolist()
                )
            if j % 120 == 0:
                print(j, round(time.monotonic() - start, 2), flush=True)
    save(file, {"hash": sha(path), "size": size, "boxes": result})
    print(
        file.name,
        len(result),
        sum(len(x) for x in result.values()),
        time.monotonic() - start,
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    a, b = data()
    for tag, weight, size in [
        ("mean", OLD, 1280),
        ("fold0", ROOT / "artifacts/crossfit/yolo0/weights/best.pt", 1152),
        ("fold1", ROOT / "artifacts/crossfit/yolo1/weights/best.pt", 1280),
    ]:
        infer(b, weight, OUT / f"{tag}-cc.json", True, size)
        infer(
            [{"id": k} for k in keys("val")],
            weight,
            OUT / f"{tag}-val.json",
            False,
            size,
        )
