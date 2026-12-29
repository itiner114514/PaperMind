"""Diagnostic only. For every postprocessor prediction, check agreement with its own detector.
Uses validation predictions only. Does not train, change the test protocol, or see any test label.
"""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from advance import OUT, save
from advance.evaluate import score, unpack
from papermind.structure import overlap


def diagnose(det):
    src = unpack(OUT / det / "val-det.npz")
    dst = unpack(OUT / det / "val-cascade.npz")
    adjust = {}
    for k, (a, s) in dst.items():
        b = src[k][0]
        mat = overlap(a[:, :4], b[:, :4]) * (a[:, 5, None] == b[None, :, 5])
        q = mat.max(1)
        idx = mat.argmax(1)
        v = a.copy()
        # Same geometry, no new boxes, restore 25% of raw confidence on aligned regions.
        rate = 0.25 * np.clip((q - 0.5) / 0.25, 0, 1)
        v[:, 4] = (1 - rate) * a[:, 4] + rate * b[idx, 4]
        adjust[k] = (v, s)
    out = {
        name: score(x)[0]
        for name, x in [("raw", src), ("post", dst), ("restore", adjust)]
    }
    print(det, *[round(out[n]["mAP50"] * 100, 3) for n in out], flush=True)
    return out


if __name__ == "__main__":
    result = {
        d: diagnose(d)
        for d in ["original", "repeat", "transfer", "half", "pseudo", "average"]
        if (OUT / d / "val-cascade.npz").exists()
    }
    save(OUT / "diagnosis-val.json", result)
