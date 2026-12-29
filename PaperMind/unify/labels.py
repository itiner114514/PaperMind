"""Versioned, non-destructive training views. No validation/test annotations in this module's converters."""

import csv
from collections import Counter, defaultdict

import numpy as np

from hardmine import BASE as HM
from papermind.document import digest, sha
from scripts.math_split import CLASSES, LOCK, SRC, keys, read
from stage2.evaluate import save
from unify import BASE

# Normalized to 1000. Only unambiguous edits from the local visual review.
FIX = {
    ("2317", "S001-Q002-U001"): [265, 274, 537, 397],
    ("2317", "S001-Q003-U001"): [294, 452, 716, 591],
    ("003", "S002-Q001"): [31, 323, 525, 358],
    ("045", "S002-Q002"): [150, 490, 925, 514],
    ("045", "S002-Q003"): [152, 547, 462, 572],
}
TRIM = {
    ("049", "S001-Q001"): 214,
    ("079", "S001-Q001"): 223,
    ("079", "S001-Q004"): 739,
    ("103", "S004-Q001"): 545,
    ("941", "S002-Q002"): 485,
    ("941", "S002-Q003"): 514,
    ("941", "S002-Q001"): 534,
    ("941", "S002-Q004"): 595,
    ("2292", "S001-Q001"): 197,
    ("2298", "S001-Q001"): 137,
    ("2298", "S002-Q001"): 324,
    ("2298", "S003-Q001"): 469,
    ("2345", "S001-Q001"): 153,
    ("2369", "S003-Q001"): 608,
    ("2369", "S003-Q002"): 605,
}


# Study-specific standard: printed item including its direct graphics, excluding separate work.
def union(a, b):
    return np.r_[np.minimum(a[:2], b[:2]), np.maximum(a[2:], b[2:])]


def valid(a):
    return bool(
        np.isfinite(a).all()
        and (a >= 0).all()
        and (a <= 1).all()
        and (a[2:] > a[:2]).all()
    )


def guarded_join(box, figure, others):
    out = union(box, figure)
    gap = np.maximum(box[:2] - figure[2:], figure[:2] - box[2:]).clip(min=0)
    if gap.max() > 0.075 or np.prod(out[2:] - out[:2]) > 10 * np.prod(
        box[2:] - box[:2]
    ):
        return None
    for other in others:
        center = (other[2:] + other[:2]) / 2
        if (
            (center > out[:2]).all()
            and (center < out[2:]).all()
            and not ((center > box[:2]).all() and (center < box[2:]).all())
        ):
            return None
    return out


def primary(k):
    if k not in keys("full"):
        raise ValueError("only the training partition can be normalized")
    doc = read(SRC / f"{k}.json")
    elem = doc["gt"]["elements"]
    records = []
    by_parent = defaultdict(list)
    for e in elem:
        if e["element_type"] in ["Figure", "Table"] and e.get("bbox"):
            by_parent[e["parent_id"]].append(e)
    items = [z for z in elem if z["element_type"] in CLASSES]
    for e in items:
        name = e["element_id"]
        code = (k, name)
        cls = list(CLASSES).index(e["element_type"])
        old = np.array(e["bbox"], float) / 1000
        adjusted = old.copy()
        change = []
        if code in FIX:
            change.append("repair_slot" if cls == 2 else "printed_review")
            adjusted = np.asarray(FIX[code], float) / 1000
        if code in TRIM:
            change.append("remove_work")
            adjusted[3] = TRIM[code] / 1000
        linked = []
        if cls == 0:
            others = [
                np.array(z["bbox"]) / 1000
                for z in items
                if z["element_type"] in ["Question", "Instruction"]
                and z["element_id"] != name
            ]
            for graphic in by_parent[name]:
                b = np.asarray(graphic["bbox"]) / 1000
                if not valid(b):
                    continue
                merged = guarded_join(adjusted, b, others)
                if merged is not None and np.prod(
                    merged[2:] - merged[:2]
                ) > 10 * np.prod(old[2:] - old[:2]):
                    merged = None
                linked.append(
                    {
                        "id": graphic["element_id"],
                        "box": b.tolist(),
                        "included": merged is not None,
                    }
                )
                if merged is None:
                    change.append("defer_graphic")
                elif not np.array_equal(merged, adjusted):
                    change.append("include_graphic")
                    adjusted = merged
        assert valid(adjusted)
        records.append(
            {
                "id": name,
                "parent": e["parent_id"],
                "c": cls,
                "original": old.tolist(),
                "box": adjusted.tolist(),
                "actions": change,
                "graphics": linked,
            }
        )
    return {
        "id": k,
        "mask": [True, True, True],
        "width": doc["image_width"],
        "height": doc["image_height"],
        "items": records,
    }


def external(row):
    if row["split"] != "train":
        raise ValueError("external training only")
    w, h = row["width"], row["height"]
    items = []
    for j, (box, qid, kind) in enumerate(
        zip(row["bboxes"], row["question_ids"], row["kinds"], strict=True)
    ):
        b = np.array(box, float) / [w, h, w, h]
        assert valid(b)
        # Keep page fragments separate, including continuations with a shared question id.
        group = (
            row["source_id"] + "/" + qid
            if "unknown" not in qid
            else row["page_id"] + "/unknown/" + str(j)
        )
        items.append(
            {
                "id": row["page_id"] + "/" + str(j),
                "parent": group,
                "c": 0,
                "original": b.tolist(),
                "box": b.tolist(),
                "kind": kind,
                "actions": [],
                "graphics": [],
            }
        )
    return {
        "id": row["page_id"],
        "width": w,
        "height": h,
        "mask": [True, False, False],
        "group": row["split_group"],
        "items": items,
    }


def boxes(row, field="box"):
    return np.asarray([[*i[field], i["c"]] for i in row["items"]], float).reshape(-1, 5)


def build():
    sim = read(BASE / "similarity.json")
    assert not sim["protected"] and not read(BASE / "checks.json")["invalid"]
    assert all(
        m / max(n, 1) < 0.5 or m < 25 or span < 80000
        for _, _, _, n, m, span in sim["hash_pairs"]
    )
    rows = [primary(k) for k in keys("full")]
    cc = [external(r) for r in read(BASE / "cc-train.json")]
    assert len(rows) == 336 and len(cc) == 882
    assert len({x["id"] for x in rows + cc}) == 1218
    seen = {(r["id"], v["id"]) for r in rows for v in r["items"]}
    assert (set(FIX) | set(TRIM)) <= seen
    counts = Counter(a for r in rows for i in r["items"] for a in i["actions"])
    changed = sum(
        not np.array_equal(i["original"], i["box"]) for r in rows for i in r["items"]
    )
    pairs = defaultdict(set)
    for p in cc:
        for v in p["items"]:
            pairs[v["parent"]].add(v["id"])
    conflict = set()
    with (HM / "copies.csv").open() as f:
        for rr in csv.DictReader(f):
            if rr["type"] == "Question" and float(rr["iou"]) < 0.5:
                conflict.add((rr["reference"], rr["id1"]))
    with (BASE / "edits.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["page", "id", "action", "before", "after", "conflict"])
        for p in rows:
            for it in p["items"]:
                flagged = (p["id"], it["id"]) in conflict
                if it["actions"] or flagged:
                    writer.writerow(
                        [
                            p["id"],
                            it["id"],
                            "+".join(it["actions"]) or "retained_after_review",
                            it["original"],
                            it["box"],
                            int(flagged),
                        ]
                    )
    out = {
        "version": "print-v1",
        "math_lock": sha(LOCK),
        "cc_manifest": sha(BASE / "cc-train.json"),
        "counts": counts,
        "changed": changed,
        "conflicts": len(conflict),
        "fragments": sum(len(s) > 1 for s in pairs.values()),
        "rows": rows + cc,
    }
    save(BASE / "train.json", out)
    print(
        "changes",
        counts,
        changed,
        len(conflict),
        out["fragments"],
        len(pairs),
        digest(out),
    )


if __name__ == "__main__":
    build()
