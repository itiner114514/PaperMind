"""Assemble class-specific hypotheses, preserving each proposed region's origin."""

import numpy as np

from crossfit.rank import correct, estimate
from crossfit.sources import CHANNELS, MODES
from papermind.structure import reconstruct

PRESETS = {
    "fixed": (0.70, 0.75, 2.5),
    "strong": (0.90, 0.75, 3.5),
    "prior": (0.48, 0.45, 2.5),
    "rank": (0.75, 0.0, 3.0),
}
RAW = ("plain", "pointer", "grid", "yolo", "detail")
ORIGINS = (*CHANNELS, "detail")


def policies():
    specs = {name: [name] * 3 for name in RAW}
    for mode in MODES:
        for how in ("held", "seen"):
            tag = f"{mode}-{how}"
            specs[tag] = [tag + "-fixed"] * 3
    return specs


def required(policy):
    names = set()
    for v in policy:
        names.update([v] if v in RAW else MODES[v.split("-")[0]])
    return sorted(names)


class Page:
    def __init__(self, pred, text, w, h, raster=None):
        self.raster = raster
        self.pred, self.text, self.w, self.h = pred, text, w, h
        self.features = {}
        self.outputs = {}

    def get(self, branch):
        if branch in self.outputs:
            return self.outputs[branch]
        if branch in RAW:
            b = self.pred[branch]
            origin = np.full(
                len(b), ORIGINS.index(branch) if branch != "plain" else 0, dtype=int
            )
        else:
            mode, how, preset = branch.split("-")
            if (mode, how) not in self.features:
                self.features[mode, how] = estimate(
                    self.pred, self.text, self.w, self.h, mode, how, self.raster
                )
            b, origin = correct(self.features[mode, how], *PRESETS[preset])
        ok = ((b[:, 2] - b[:, 0]) * self.w >= 1) & ((b[:, 3] - b[:, 1]) * self.h >= 1)
        self.outputs[branch] = b[ok], origin[ok]
        return self.outputs[branch]

    def combine(self, spec):
        pairs = [self.get(branch) for branch in spec]
        b = np.vstack([a[a[:, 5] == i] for i, (a, _) in enumerate(pairs)])
        origin = np.concatenate([o[a[:, 5] == i] for i, (a, o) in enumerate(pairs)])
        return b, origin

    def document(self, k, policy):
        b, origin = self.combine(policy["branches"])
        cutoff = np.array(policy["threshold"])[b[:, 5].astype(int)]
        keep = b[:, 4] >= cutoff
        boxes = b.copy()
        boxes[:, :4] *= [self.w, self.h, self.w, self.h]
        nodes, edges = reconstruct(k, self.text, boxes[keep].tolist(), self.w, self.h)
        for node, source in zip(nodes, origin[keep]):
            node.producer = "crossfit-" + ORIGINS[source]
            node.attributes["proposal"] = ORIGINS[source]
        return boxes.tolist(), nodes, edges, b[keep], origin[keep]
