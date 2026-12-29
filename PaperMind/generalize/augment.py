"""Train-only page warps. Raster and target box edges use inverse mappings."""

import cv2
import numpy as np


def knots(rng, intervals, spread):
    weights = rng.uniform(1 - spread, 1 + spread, size=intervals)
    mapped = np.r_[0.0, weights.cumsum()]
    return np.linspace(0, 1, intervals + 1), mapped / mapped[-1]


def warp(image, coords, xmap, ymap):
    h, w = image.shape[:2]
    x = np.interp((np.arange(w) + 0.5) / w, *xmap[::-1]) * w - 0.5
    y = np.interp((np.arange(h) + 0.5) / h, *ymap[::-1]) * h - 0.5
    mx, my = np.meshgrid(x.astype("float32"), y.astype("float32"))
    out = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    boxes = coords.copy()
    boxes[:, ::2] = np.interp(coords[:, ::2], *xmap)
    boxes[:, 1::2] = np.interp(coords[:, 1::2], *ymap)
    return out, boxes


class PageAugment:
    """Vary row spacing, column widths, lighting, compression and defocus."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(5, dtype=int)

    def __call__(self, labels):
        self.counts[0] += 1
        im = labels["img"]
        rng = self.rng
        if rng.random() < 0.72:
            inst = labels["instances"]
            assert inst.normalized and not len(inst.segments)
            inst.convert_bbox("xyxy")
            im, boxes = warp(im, inst.bboxes, knots(rng, 4, 0.18), knots(rng, 8, 0.30))
            inst.update(boxes)
            inst.convert_bbox("xywh")
            self.counts[1] += 1
        if rng.random() < 0.45:
            h, w = im.shape[:2]
            grid = rng.uniform(0.75, 1.12, (3, 3)).astype("float32")
            lighting = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
            im = cv2.multiply(im, cv2.merge([lighting] * 3), dtype=cv2.CV_8U)
            self.counts[2] += 1
        if rng.random() < 0.22:
            im = cv2.GaussianBlur(im, (3, 3), rng.uniform(0.4, 0.95))
            self.counts[3] += 1
        if rng.random() < 0.25:
            ok, buf = cv2.imencode(
                ".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 91))]
            )
            if ok:
                im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                self.counts[4] += 1
        labels["img"] = im
        return labels


def install(trainer):
    import json

    aug = PageAugment(trainer.args.seed + 219)
    trainer.train_loader.dataset.transforms.insert(0, aug)

    def save(t):
        (t.save_dir / "augmentation.json").write_text(
            json.dumps(
                dict(
                    zip(
                        ["inputs", "page_warp", "lighting", "blur", "jpeg"],
                        aug.counts.tolist(),
                        strict=True,
                    )
                )
            )
        )

    trainer.add_callback("on_train_epoch_end", save)
