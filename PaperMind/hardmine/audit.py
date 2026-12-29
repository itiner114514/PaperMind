"""Train-only checks and OOF diagnostics. Never mutate the source records."""

import csv
from collections import Counter, defaultdict

import cv2
import numpy as np

from crossfit import rank
from crossfit.sources import MODES, inputs
from hardmine import BASE
from papermind.document import digest, sha
from papermind.structure import area, intersection, line_boxes, overlap
from scripts.math_split import CLASSES, LOCK, SRC, keys, read
from scripts.score_math import match
from stage2.evaluate import save
from stage2.train import truth


def error_type(b, gt):
    if not len(b):
        return []
    q = gt[gt[:, 4] == 0, :4]
    if not len(q):
        return ["background"] * len(b)
    inter = intersection(b[:, :4], q)
    iou = overlap(b[:, :4], q).max(1)
    captured = inter / area(q)
    purity = inter / area(b[:, :4])[:, None]
    return [
        "duplicate"
        if iou[i] >= 0.5
        else "merge"
        if (captured[i] > 0.6).sum() >= 2
        else "fragment"
        if purity[i].max() > 0.8
        else "oversize"
        if captured[i].max() > 0.8
        else "boundary"
        if iou[i] >= 0.1
        else "background"
        for i in range(len(b))
    ]


def audit():
    plan = read(LOCK)["pages"]
    byid = {r["key"]: r for r in plan}
    counts = Counter()
    strata = defaultdict(Counter)
    flags = []
    confusions = Counter()
    rows = []
    for k in keys("full"):
        doc = read(SRC / f"{k}.json")["gt"]
        assert (
            digest(doc) == byid[k]["annotation"]
            and sha(SRC / f"{k}.jpg") == byid[k]["sha256"]
        )
        elements = doc["elements"]
        ids = {e["element_id"]: e for e in elements}
        counts["id_collision"] += len(elements) - len(ids)
        grouped = defaultdict(list)
        for e in elements:
            if e["parent_id"]:
                grouped[e["parent_id"]].append(e)
                counts["orphan"] += int(e["parent_id"] not in ids)
        actual = [e for e in elements if e["element_type"] in CLASSES]
        gt = truth(k)
        g = gt[:, :4]
        counts["invalid"] += int(
            (
                ~np.isfinite(g).all(1)
                | (g < 0).any(1)
                | (g > 1).any(1)
                | (g[:, 2:] <= g[:, :2]).any(1)
            ).sum()
        )
        counts["ineligible"] += sum(
            not e["attributes"].get("layout_evaluation_eligible") for e in actual
        )
        counts.update(e["element_type"] for e in actual)
        counts["duplicate_excess"] += len(gt) - len(np.unique(gt, axis=0))
        same = gt[:, None, 4] == gt[None, :, 4]
        for i, j in zip(*np.where(np.triu(overlap(g, g) * same, 1) > 0.7), strict=True):
            counts["high_overlap_pairs"] += 1
            flags.append(
                [
                    k,
                    actual[i]["element_id"],
                    actual[j]["element_id"],
                    "exact_duplicate" if np.array_equal(gt[i], gt[j]) else "overlap",
                ]
            )
        pred, text, w, h = inputs(k, "held", MODES["ink"])
        b, origin = rank.merge(pred, "ink")
        q = b[b[:, 5] == 0]
        o = origin[b[:, 5] == 0]
        m = overlap(q[:, :4], g)
        idx = np.flatnonzero(gt[:, 4] == 0)
        l = line_boxes(text, w, h)
        cov = intersection(g, l) / area(l)[None, :]
        hits = set(match(q, gt).values())
        # Raw OOF proposals, before using any reranker trained on these pages.
        strong = q[q[:, 4] >= 0.5]
        matched = match(strong, gt)
        types = error_type(strong, gt)
        for j, r in enumerate(strong):
            if j not in matched:
                confusions[types[j]] += 1
                rows.append([k, types[j], round(float(r[4]), 5), *np.round(r[:4], 5)])
        counts["high_score_hits"] += len(matched)
        for j in idx:
            e = actual[j]
            name = e["element_id"]
            children = grouped[name]
            tags = ["all", e["attributes"]["question_completeness"]]
            tags += ["marked" if e.get("visible_marker") else "no_marker"]
            if len(idx) >= 14:
                tags.append("dense14")
            if not (cov[j] > 0.5).any():
                tags.append("no_line")
                flags.append([k, name, "", "no_ocr_line"])
            for kind in ["ResponseSlot", "Figure", "Table"]:
                parts = [ch for ch in children if ch["element_type"] == kind]
                if not parts:
                    if kind == "Figure":
                        tags.append("no_figure")
                    continue
                z = np.array([p["bbox"] for p in parts]) / 1000
                cover = intersection(g[[j]], z)[0] / area(z)
                for a, p in zip(cover, parts, strict=True):
                    counts[f"{kind}_children"] += 1
                    if a <= 0.5:
                        counts[f"{kind}_outside"] += 1
                    if a < 0.2 and kind != "ResponseSlot":
                        flags.append([k, name, p["element_id"], "external_" + kind])
                tags.append(kind + ("_outside" if cover.min() <= 0.5 else "_inside"))
            for tag in tags:
                r = strata[tag]
                r["n"] += 1
                r["covered"] += int((m[:, j] >= 0.5).any())
                r["pointer"] += int((m[o == 0, j] >= 0.5).any())
                r["grid"] += int((m[o == 1, j] >= 0.5).any())
                r["matched"] += int(j in hits)
                r["strong_tp"] += int(j in matched.values())
            if not (m[:, j] >= 0.5).any():
                flags.append([k, name, "", "missed_by_both"])
    output = {
        "pages": len(keys("full")),
        "counts": counts,
        "strata": strata,
        "confusions": confusions,
        "split": Counter(r["split"] for r in plan),
    }
    save(BASE / "audit.json", output)
    for name, header, body in [
        ("review", ["page", "element", "related", "reason"], flags),
        (
            "false",
            ["page", "type", "confidence", "x0", "y0", "x1", "y1"],
            sorted(rows, key=lambda r: -r[2]),
        ),
    ]:
        with (BASE / f"{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(body)
    print(counts, confusions, flush=True)


def preview(ids):
    dest = BASE / "review"
    dest.mkdir(exist_ok=True)
    for k in ids:
        assert k in keys("full")
        im = cv2.imread(
            str(SRC / f"{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        h, w = im.shape[:2]
        im = cv2.resize(
            im,
            (round(w * 840 / max(h, w)), round(h * 840 / max(h, w))),
            interpolation=cv2.INTER_AREA,
        )
        colors = {
            "Question": (25, 165, 30),
            "Figure": (245, 70, 20),
            "ResponseSlot": (30, 45, 225),
            "Instruction": (140, 20, 170),
        }
        for e in read(SRC / f"{k}.json")["gt"]["elements"]:
            if e["element_type"] not in colors:
                continue
            rect = np.rint(
                np.asarray(e["bbox"])
                * [im.shape[1], im.shape[0], im.shape[1], im.shape[0]]
                / 1000
            ).astype(int)
            cv2.rectangle(
                im, tuple(rect[:2]), tuple(rect[2:]), colors[e["element_type"]], 2
            )
        cv2.imwrite(str(dest / f"{k}.jpg"), im)


if __name__ == "__main__":
    preview(["2317", "006", "024", "046", "000"])
    audit()
