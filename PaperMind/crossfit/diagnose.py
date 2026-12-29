"""Measure which targets are gained, lost, and beyond the raw detector's proposals."""

from collections import Counter

import numpy as np
import torch

from crossfit import ink
from crossfit.evaluate import check
from crossfit.folds import OUT
from crossfit.runtime import RAW, Page
from crossfit.sources import inputs
from generalize.cache import page as old_page
from generalize.detector import WORK
from generalize.learn import annotations
from generalize.runtime import Inference
from papermind.structure import overlap
from scripts.math_split import keys, read
from scripts.score_math import match
from stage2.evaluate import save
from stage2.train import truth


def old_hits(k, q, policy):
    data = Inference("average", *old_page("average", k))
    _, nodes, _ = data.document(k, policy)
    boxes = np.array(
        [[*n.bbox, n.confidence, 0] for n in nodes if n.kind == "question"]
    ).reshape(-1, 6)
    boxes[:, :4] /= [data.w, data.h, data.w, data.h]
    return set(match(boxes, q).values()) if len(q) else set()


def diagnose(split, specs):
    prev = read(WORK / "sealed.json")["policies"]["primary"]
    names = [
        "free",
        "free_plus",
        "one",
        "all",
        "slot_only",
        "light",
        "independent-held",
        "ink-held",
        "single-held",
    ]
    stats = {n: Counter() for n in names}
    slots = {n: Counter() for n in ["grid", "detail", "yolo", "free", "free_plus"]}
    for k in keys(split):
        page = Page(*inputs(k, "final", RAW), raster=ink.read(k))
        gt = truth(k)
        q = gt[gt[:, 4] == 0]
        ans = gt[gt[:, 4] == 2]
        old = old_hits(k, q, prev)
        yolo = page.pred["yolo"]
        raw = yolo[yolo[:, 5] == 0]
        eligible = set(
            np.flatnonzero(overlap(raw[:, :4], q[:, :4]).max(axis=0, initial=0) >= 0.5)
        )
        art = {
            e.get("parent_id") for e in annotations(k) if e["element_type"] == "Figure"
        }
        fig = {
            j
            for j, e in enumerate(
                x for x in annotations(k) if x["element_type"] == "Question"
            )
            if e["element_id"] in art
        }
        for name in names:
            cfg = specs[name]
            b, origin = page.combine(cfg["branches"])
            mask = b[:, 5] == 0
            boxes = b[mask]
            idx = origin[mask]
            show = boxes[:, 4] >= cfg["threshold"][0]
            selected = boxes[show]
            pairs = match(selected, q) if len(q) else {}
            final = set(pairs.values())
            ranked = boxes[np.argsort(-boxes[:, 4], kind="stable")]
            all_hits = set(match(ranked, q).values()) if len(q) else set()
            top = len(match(ranked[: len(q)], q)) if len(q) else 0
            independent = {j for i, j in pairs.items() if idx[show][i] != 2}
            stats[name].update(
                {
                    "total": len(q),
                    "correct": len(final),
                    "previous": len(old),
                    "gained": len(final - old),
                    "lost": len(old - final),
                    "newIndependentOrigins": len((final - old) & independent),
                    "beyondRawYOLO": len(final - eligible),
                    "covered": len(all_hits),
                    "topN": top,
                    "illustrated": len(fig),
                    "illustratedHits": len(final & fig),
                    "oldIllustrated": len(old & fig),
                }
            )
        if len(ans):
            wh = (
                (ans[:, 2:4] - ans[:, :2])
                * [page.w, page.h]
                * 1280
                / max(page.w, page.h)
            )
            tiny = set(np.flatnonzero(wh.max(1) <= 32))
            for name, counts in slots.items():
                b = page.combine(specs[name]["branches"])[0]
                selected = b[(b[:, 5] == 2) & (b[:, 4] >= specs[name]["threshold"][2])]
                hit = set(match(selected, ans).values())
                counts.update(
                    {
                        "total": len(ans),
                        "small": len(tiny),
                        "smallHit": len(hit & tiny),
                        "hit": len(hit),
                    }
                )
    results = read(OUT / f"{split}.json")
    for n, d in stats.items():
        assert d["correct"] == results[n]["question"]["correct"]
        assert d["beyondRawYOLO"] == results[n]["details"].get("unique", 0)
        assert (
            d["previous"]
            == read(WORK / f"{split}.json")["primary"]["question"]["correct"]
        )
    for n, d in slots.items():
        assert d["hit"] == results[n]["response_slot"]["correct"]
    return {"question": stats, "slot": slots}


if __name__ == "__main__":
    torch.set_num_threads(1)
    specs = check()
    save(
        OUT / "diagnostics.json",
        {split: diagnose(split, specs) for split in ["val", "test"]},
    )
