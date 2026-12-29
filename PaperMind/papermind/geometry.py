import cv2
import numpy as np


def rectify(image, quad):
    p = np.asarray(quad, "float32")
    lengths = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
    w, h = max(2, round(max(lengths[1::2]))), max(2, round(max(lengths[::2])))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.warpPerspective(
        image,
        cv2.getPerspectiveTransform(p, dst),
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def transform(matrix, width, height):
    from .document import Transform

    m = np.asarray(matrix, dtype=np.float64)
    return Transform(
        matrix=m.tolist(), inverse=np.linalg.inv(m).tolist(), width=width, height=height
    )


def upright_matrix(w, h, orientation):
    """Matrices use continuous image-edge coordinates (right boundary = w)."""
    mats = {
        1: [[1, 0, 0], [0, 1, 0]],
        2: [[-1, 0, w], [0, 1, 0]],
        3: [[-1, 0, w], [0, -1, h]],
        4: [[1, 0, 0], [0, -1, h]],
        5: [[0, 1, 0], [1, 0, 0]],
        6: [[0, -1, h], [1, 0, 0]],
        7: [[0, -1, h], [-1, 0, w]],
        8: [[0, 1, 0], [-1, 0, w]],
    }
    dims = (h, w) if orientation in (5, 6, 7, 8) else (w, h)
    return transform([*mats.get(orientation, mats[1]), [0, 0, 1]], *dims)


def model_transforms(w, h, size=1280):
    scale = size / max(h, w)
    iw, ih = round(w * scale), round(h * scale)
    letterbox = transform(
        [[iw / w, 0, (size - iw) // 2], [0, ih / h, (size - ih) // 2], [0, 0, 1]],
        size,
        size,
    )
    scale = min(1.0, 1600 / max(w, h))
    dw, dh = [max(32, round(d * scale / 32) * 32) for d in (w, h)]
    return {
        "layout": letterbox,
        "lines": transform([[dw / w, 0, 0], [0, dh / h, 0], [0, 0, 1]], dw, dh),
    }
