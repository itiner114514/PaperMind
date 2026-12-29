"""Same-scale ink density, whitespace and rule evidence for proposed boundaries."""

import argparse

import cv2
import numpy as np

from crossfit.folds import OUT
from crossfit.vision import geometry
from scripts.math_split import keys
from stage2.replay import prefetch

MODES_WITH_INK = ("ink", "edges")


def raster(im):
    rw, rh, _, _ = geometry(im.shape[1], im.shape[0])
    gray = cv2.cvtColor(cv2.resize(im, (rw, rh)), cv2.COLOR_BGR2GRAY)
    blur = cv2.blur(gray, (21, 21))
    return cv2.subtract(blur, gray)


def read(k):
    im = cv2.imread(str(OUT / "ink" / f"{k}.png"), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(k)
    return im


def describe(b, im):
    h, w = im.shape
    coords = b[:, :4] * [w, h, w, h]
    x, y, r, d = coords.T
    dx = (r - x).clip(1)
    dy = (d - y).clip(1)
    parts = []
    mask = (im > 16).astype("uint8")
    for src in [
        mask,
        cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 11), "uint8")),
    ]:
        arr = cv2.integral(src, sdepth=cv2.CV_32S)

        def pool(a, t, u, v, arr=arr):
            a = np.rint(a).clip(0, w - 1).astype(int)
            u = np.maximum(a + 1, np.rint(u).clip(0, w).astype(int))
            t = np.rint(t).clip(0, h - 1).astype(int)
            v = np.maximum(t + 1, np.rint(v).clip(0, h).astype(int))
            val = arr[v, u] + arr[t, a] - arr[v, a] - arr[t, u]
            return np.sqrt(np.maximum(val / ((v - t) * (u - a)), 0))

        border = np.clip(dy * 0.15, 2, 10)
        parts.append(pool(x, y, r, d))
        for step in [-2, -1, 0, 1]:
            off = border * step
            for edge in [x, r]:
                parts.append(pool(edge + off, y, edge + off + border, d))
            for edge in [y, d]:
                parts.append(pool(x, edge + off, r, edge + off + border))
        for row in range(4):
            for col in range(6):
                parts.append(
                    pool(
                        x + dx * col / 6,
                        y + dy * row / 4,
                        x + dx * (col + 1) / 6,
                        y + dy * (row + 1) / 4,
                    )
                )
    return np.column_stack(parts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    split = p.parse_args().split
    if split == "test":
        from crossfit.evaluate import check

        check()
    folder = OUT / "ink"
    folder.mkdir(exist_ok=True, parents=True)
    ids = keys("test") if split == "test" else keys("full") + keys("val")
    cv2.setNumThreads(1)
    for k, im in prefetch([k for k in ids if not (folder / f"{k}.png").exists()]):
        assert cv2.imwrite(str(folder / f"{k}.png"), raster(im))
