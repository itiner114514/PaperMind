"""Paired-page layout augmentation of the OCR verifier, using only out-of-fold data.
Re-render training layouts, remap OCR and the two sets of held proposals and labels together.
"""

import cv2
import numpy as np
import torch

from advance import OUT, ROOT, read, reader, regions, save
from crossfit import ink, sources
from stage2.train import truth


def join(a, b, j):
    ims = [ink.read(k) for k in (a, b)]
    axis = 1 if j % 3 else 0
    thick = 18
    shapes = np.array([im.shape for im in ims])
    scale = 1280 / max(shapes[:, axis].sum() + thick, shapes[:, 1 - axis].max())
    sizes = np.round(shapes * scale).astype(int)
    offsets = np.zeros_like(sizes)
    offsets[1, axis] = sizes[0, axis] + int(thick * scale)
    h, w = (sizes + offsets).max(axis=0)
    canvas = np.zeros((h, w), np.uint8)
    labels = []
    lines = []
    embeddings = []
    preds = {"pointer": [], "yolo": []}
    for k, (y, x), (nh, nw), im in zip([a, b], offsets, sizes, ims):
        det, text, pw, ph = sources.inputs(k, "held", ["yolo", "pointer"])
        canvas[y : y + nh, x : x + nw] = cv2.resize(im, (nw, nh))
        for line in text:
            q = np.array(line["quad"]) * [nw / pw, nh / ph] + [x, y]
            lines.append(dict(line, quad=q.tolist()))
        embeddings.append(np.load(OUT / f"emb/{k}.npy"))

        def remap(arr, nw=nw, nh=nh, x=x, y=y):
            t = arr.copy()
            t[:, :4] = (t[:, :4] * [nw, nh, nw, nh] + [x, y, x, y]) / [w, h, w, h]
            return t

        for name, proposals in preds.items():
            proposals.append(remap(det[name]))
        labels.append(remap(truth(k)))
    pred = {k: np.vstack(v) for k, v in preds.items()}
    d = regions.features(
        "compose-" + a + "-" + b, pred, lines, w, h, canvas, np.vstack(embeddings)
    )
    return regions.training_labels(d, lines, w, h, np.vstack(labels))


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    train, dev = [
        torch.load(OUT / f"{s}-features.pt", map_location="cpu", weights_only=False)
        for s in ("full", "val")
    ]
    for d in dev:
        d.g = truth(d.key)
    # Pair pages from the same held fold. No detector has seen either source.
    folds = read(ROOT / "artifacts/crossfit/folds.json")["folds"]
    rng = np.random.default_rng(613)
    pairs = []
    for fold in folds:
        v = rng.permutation(fold)
        pairs.extend(zip(v[:28], v[28:56]))
    save(OUT / "compositions.json", pairs)
    new = {a: join(a, b, j) for j, (a, b) in enumerate(pairs)}
    rows = [new.get(d.key, d) for d in train]
    print("composed", len(new), len(rows), sum(len(d.b) for d in rows), flush=True)
    for s in [42, 73, 137]:
        for arm in ["mix", "tiny"]:
            reader.fit(f"{arm}-{s}", rows, dev, epochs=10)


if __name__ == "__main__":
    main()
