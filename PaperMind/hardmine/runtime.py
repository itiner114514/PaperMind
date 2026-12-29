"""Single-scale inference. This module never looks up target boxes."""

from functools import lru_cache

import numpy as np

from crossfit import lines, rank
from crossfit.runtime import PRESETS
from crossfit.runtime import Page as OldPage
from crossfit.runtime import required as old_required
from crossfit.sources import MODES
from hardmine import BASE, context, pointer
from papermind.structure import reconstruct
from stage2 import refine

ARMS = ("hard", "hard-repeat", "hard-recover", "hard-transfer")
ORIGINS = ("pointer", "grid", "yolo", "detail", "slot-left")


@lru_cache
def generator(arm):
    return pointer.load(arm + "-42")


@lru_cache
def miners(mode):
    return [refine.load(BASE / f"{mode}-mine/net{s}.pt") for s in [42, 73]]


def required(branches):
    names = set()
    for branch in branches:
        if ":" not in branch:
            names.update(old_required([branch]))
            continue
        mode, kind = branch.split(":")
        if mode == "line":
            continue
        alternative = kind in ARMS or kind.startswith("verified-")
        names.update(n for n in MODES[mode] if not alternative or n != "pointer")
    return sorted(names)


class Page(OldPage):
    def generated(self, arm):
        if arm not in self.features:
            p = lines.encode(self.text, self.w, self.h)
            self.features[arm] = (
                lines.predict(generator(arm), [p])[0] if p else np.empty((0, 6))
            )
        return self.features[arm]

    def branch(self, mode, kind):
        if mode == "line":
            a = self.generated(kind)
            return a, np.zeros(len(a), dtype=int)
        if kind.startswith("verified-"):
            arm = kind.removeprefix("verified-")
            other = Page(
                dict(self.pred, pointer=self.generated(arm)),
                self.text,
                self.w,
                self.h,
                self.raster,
            )
            return other.get(mode + ":blend")
        if kind in ARMS:
            p = dict(self.pred, pointer=self.generated(kind))
            return rank.correct(
                rank.estimate(p, self.text, self.w, self.h, mode, "held", self.raster),
                *PRESETS["strong" if mode == "ink" else "fixed"],
            )
        b, origin = rank.merge(self.pred, mode)
        if not len(b):
            return b, origin
        if mode not in self.features:
            x = rank.encode(b, origin, self.text, self.w, self.h, self.raster)
            self.features[mode] = x
        x = self.features[mode]
        if kind == "mine":
            return rank.correct(
                (b, origin, *refine.predict(miners(mode), x)),
                *PRESETS["strong" if mode == "ink" else "fixed"],
            )
        plus = kind in ("plus", "blend", "blend-rank", "robust")
        tag = mode + ("-plus" if plus else "-context")
        if kind == "robust":
            tag = mode + "-robust"
        if tag not in self.features:
            a, s, f, c = context.represent(
                b, origin, self.text, self.w, self.h, self.raster, mode, plus
            )
            q, d = context.predict(context.load(tag), f, c)
            self.features[tag] = a, np.where(s == 3, 4, s), q, d
        a, s, q, d = self.features[tag]
        if kind in ("blend", "blend-rank"):
            if (mode, "joint") not in self.features:
                u, v = refine.predict(rank.models(mode, "held") + miners(mode), x)
                qq, dd = q.copy(), d.copy()
                qq[: len(b)] = 0.50 * q[: len(b)] + 0.50 * u
                dd[: len(b)] = 0.50 * d[: len(b)] + 0.50 * v
                self.features[mode, "joint"] = qq, dd
            q, d = self.features[mode, "joint"]
        return rank.correct((a, s, q, d), 0.84, 0 if kind == "blend-rank" else 0.75, 3)

    def get(self, branch):
        if ":" not in branch:
            return super().get(branch)
        if branch not in self.outputs:
            a, s = self.branch(*branch.split(":"))
            keep = ((a[:, 2] - a[:, 0]) * self.w >= 1) & (
                (a[:, 3] - a[:, 1]) * self.h >= 1
            )
            self.outputs[branch] = a[keep], s[keep]
        return self.outputs[branch]

    def document(self, k, policy):
        a, s = self.combine(policy["branches"])
        keep = a[:, 4] >= np.array(policy["threshold"])[a[:, 5].astype(int)]
        boxes = a.copy()
        boxes[:, :4] *= [self.w, self.h, self.w, self.h]
        nodes, edges = reconstruct(k, self.text, boxes[keep].tolist(), self.w, self.h)
        for n, o in zip(nodes, s[keep]):
            n.producer = "hardmine-" + ORIGINS[o]
            n.attributes["proposal"] = ORIGINS[o]
        return boxes.tolist(), nodes, edges, a[keep], s[keep]
