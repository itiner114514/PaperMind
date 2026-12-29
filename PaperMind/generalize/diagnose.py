"""Read-only attribution and ranking analysis for the frozen one-pass experiment."""

from collections import Counter, defaultdict

import numpy as np
import torch

from generalize.cache import page
from generalize.detector import SIZES, WORK
from generalize.evaluate import check
from generalize.learn import annotations, ground
from generalize.runtime import Inference
from papermind.structure import KINDS, overlap
from scripts.math_split import keys, read
from scripts.score_math import ap50, match
from stage2.evaluate import POLICY, save
from stage2.evaluate import WORK as PREVIOUS
from stage2.runtime import analyze, assemble, networks, structure
from stage2.train import page as old_page


def raw_detector(tag, split):
    data = [[] for _ in range(4)]
    counts = np.zeros(4, dtype=int)
    for k in keys(split):
        pred = page(tag, k)[0]
        gt = ground(annotations(k))
        counts += np.bincount(gt[:, 4].astype(int), minlength=4)
        hit = match(pred, gt)
        for i, row in enumerate(pred):
            data[int(row[5])].append((row[4], int(i in hit)))
    ap = [ap50(p, n) for p, n in zip(data, counts, strict=True)]
    if split == "val":
        assert np.allclose(ap[:3], read(WORK / f"{tag}-calibration.json")["rawAP"])
    return {"mAP50": float(np.mean(ap[:3])), "AP50": ap, "counts": counts.tolist()}


def breakdown(cfg, split):
    groups = defaultdict(Counter)
    examples = []
    totals = Counter()
    ap75 = []
    ap = [[] for _ in KINDS]
    sources = {kind: Counter() for kind in KINDS}
    old = read(POLICY)["single"]
    assert old["views"] == ["base:896"]
    models = networks(PREVIOUS, old)
    struct = structure(PREVIOUS)
    tag = cfg["tag"]
    for k in keys(split):
        sample = Inference(tag, *page(tag, k))
        raw, nodes, _ = sample.document(k, cfg, explain=True)
        regions = [r for r in nodes if r.kind in KINDS]
        box = np.asarray(
            [[*r.bbox, r.confidence, KINDS.index(r.kind)] for r in regions], float
        ).reshape(-1, 6)
        entries = annotations(k)
        gt = ground(entries)
        gt = gt[gt[:, 4] < 3]
        dims = np.array([sample.w, sample.h, sample.w, sample.h])
        gt[:, :4] *= dims
        hit = match(box, gt)
        for i, r in enumerate(regions):
            if i in hit:
                origin = (
                    r.attributes.get("proposal", "detector")
                    if r.producer != "structure-v3"
                    else "structure"
                )
                sources[r.kind][origin] += 1
        extra = [
            a.tolist()
            for a, r in zip(box, regions, strict=True)
            if r.producer == "structure-v3"
        ]
        ranked = np.array(raw + extra, float).reshape(-1, 6)
        hits = match(ranked, gt)
        for i, r in enumerate(ranked):
            ap[int(r[5])].append((r[4], int(i in hits)))
        a = ranked[ranked[:, 5] == 0]
        a = a[np.argsort(-a[:, 4], kind="stable")]
        g = gt[gt[:, 4] == 0]
        if not len(g):
            continue
        m = overlap(a[:, :4], g[:, :4])
        shown = box[box[:, 5] == 0]
        sm = overlap(shown[:, :4], g[:, :4])
        accepted = set(match(shown, g).values())
        det, lines, w, h = old_page(k, "base", 896)
        assert (w, h) == (sample.w, sample.h)
        initial = {"base:896": analyze(models, det, lines, w, h)}
        _, prior, _ = assemble(k, initial, lines, w, h, struct, old)
        previous = [[*r.bbox, r.confidence, 0] for r in prior if r.kind == "question"]
        old_hit = set(match(previous, g).values())
        all_hits = set(match(a, g).values())
        totals.update(
            questions=len(g),
            candidates=len(a),
            top=len(match(a[: len(g)], g)),
            covered=len(all_hits),
            high=int((m.max(axis=0, initial=0) >= 0.75).sum()),
            shown=len(accepted),
        )
        figures = {e.get("parent_id") for e in entries if e["element_type"] == "Figure"}
        for j, e in enumerate(x for x in entries if x["element_type"] == "Question"):
            present = int(j in accepted)
            for name in [
                "withFigure" if e["element_id"] in figures else "withoutFigure",
                "short" if e["bbox"][3] - e["bbox"][1] <= 50 else "tall",
            ]:
                groups[name].update(
                    total=1,
                    shown=present,
                    covered=int(j in all_hits),
                    previous=int(j in old_hit),
                    gained=int(present and j not in old_hit),
                    lost=int(not present and j in old_hit),
                )
            if not present:
                totals[
                    "missWithCandidate"
                    if m[:, j].max(initial=0) >= 0.5
                    else "missNoCandidate"
                ] += 1
            target = {"037": (21, 265), "340": (204, 742), "971": (8, 774)}.get(k)
            if target and np.abs(np.array(e["bbox"][:2]) - target).max() < 3:
                examples.append(
                    {
                        "key": k,
                        "iou": float(sm[:, j].max(initial=0)),
                        "hit": bool(present),
                    }
                )
        for row, score in zip(m, a[:, 4], strict=True):
            good = row.max(initial=0) >= 0.75
            if good:
                m[:, row.argmax()] = 0
            ap75.append((score, int(good)))
    score = read(WORK / f"{split}.json")["primary"]
    for c, kind in enumerate(KINDS):
        assert ap50(ap[c], score[kind]["reference"]) == score["AP50"][kind]
        assert sum(sources[kind].values()) == score[kind]["correct"]
    assert totals["shown"] == score["question"]["correct"]
    assert (
        groups["withFigure"]["previous"] + groups["withoutFigure"]["previous"]
        == read(PREVIOUS / f"{split}.json")["single"]["question"]["correct"]
    )
    return {
        "totals": totals,
        "groups": groups,
        "sources": sources,
        "examples": examples,
        "AP75": ap50(ap75, totals["questions"]),
    }


if __name__ == "__main__":
    config = check()["primary"]
    torch.set_num_threads(1)
    result = {}
    for split in ["full", "val", "test"]:
        raw = {name: raw_detector(name, split) for name in SIZES}
        result[split] = {"detectors": raw, "primary": breakdown(config, split)}
        print(split, result[split]["primary"], flush=True)
    check()
    save(WORK / "diagnostics.json", result)
