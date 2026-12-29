"""Seal a group-disjoint mathematics split before learning any parameters."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from papermind.document import digest, sha
from papermind.source import CLASSES

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/math"
DST = ROOT / "data/benchmark"
RUN = ROOT / "artifacts/comparison"
LOCK = ROOT / "configs/math-v1.json"


def read(p):
    return json.loads(p.read_text())


def annotations(key):
    return [
        e
        for e in read(SRC / f"{key}.json")["gt"]["elements"]
        if e["element_type"] in CLASSES
    ]


def keys(split):
    plan = read(LOCK)
    if split not in ("cold", "full", "val", "test"):
        raise ValueError(split)
    return [
        r["key"]
        for r in plan["pages"]
        if (r["cold"] if split == "cold" else r["split"] == split)
    ]


def extract(job):
    key, exp = job
    path = SRC / f"{key}.jpg"
    raw = read(path.with_suffix(".json"))
    assert sha(path) == exp["image_sha256"] == raw["sha256"]
    assert (
        raw["sample_id"] == exp["sample_id"]
        and raw["gt"]["coordinate_system"] == "normalized_1000"
    )
    im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    h, w = im.shape[:2]
    assert (w, h) == (raw["image_width"], raw["image_height"])
    pixel = hashlib.sha256(im).hexdigest()
    small = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype("float32"))[:8, :8]
    ph = int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")
    elems = annotations(key)
    counts = Counter(e["element_type"] for e in elems)
    text = re.sub(
        r"\{[^}]*区域[^}]*\}|[^a-zA-Z0-9一-龥]",
        "",
        "".join(e["text"] or "" for e in elems if e["element_type"] == "Question"),
    )
    grams = {text[j : j + 6] for j in range(len(text) - 5)}
    labels = []
    for e in elems:
        b = e["bbox"]
        if not b or not e["attributes"].get("layout_evaluation_eligible"):
            break
        x, y, r, v = b
        if not (0 <= x < r <= 1000 and 0 <= y < v <= 1000):
            break
        labels.append(
            f"{list(CLASSES).index(e['element_type'])} {(x + r) / 2000:.8f} {(y + v) / 2000:.8f} {(r - x) / 1000:.8f} {(v - y) / 1000:.8f}"
        )
    valid = bool(labels) and len(labels) == len(elems)
    if valid:
        scale = 1280 / max(w, h)
        im = cv2.resize(
            im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
        if not cv2.imwrite(
            str(DST / "images" / path.name), im, [cv2.IMWRITE_JPEG_QUALITY, 96]
        ):
            raise OSError(path)
        (DST / "labels" / f"{key}.txt").write_text("\n".join(labels) + "\n")
    return {
        "key": key,
        "id": raw["sample_id"],
        "sha256": raw["sha256"],
        "annotation": digest(raw["gt"]),
        "pixel": pixel,
        "phash": f"{ph:016x}",
        "counts": counts,
        "split": "full" if valid else "quarantine",
    }, grams


def seal():
    for k in ["images", "labels"]:
        (DST / k).mkdir(exist_ok=True, parents=True)
    jobs = [
        (f"{i:03}", json.loads(l))
        for i, l in enumerate((SRC / "task2.jsonl").read_text().splitlines())
        if json.loads(l)["subject"] == "Mathematics"
    ]
    seen = {
        json.loads(l)["image_sha256"]
        for l in (SRC / "task1.jsonl").read_text().splitlines()[:100]
    }
    original = {r["key"]: r["split"] for r in read(ROOT / "data/layout/manifest.json")}
    assert len(jobs) == 694
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        rows, grams = zip(*pool.map(extract, jobs))
    groups = list(range(len(rows)))

    def find(i):
        while i != groups[i]:
            groups[i] = groups[groups[i]]
            i = groups[i]
        return i

    for i, a in enumerate(rows):
        for j in range(i):
            b = rows[j]
            sim = len(grams[i] & grams[j])
            if (
                a["pixel"] == b["pixel"]
                or (int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count() <= 6
                or (sim >= 12 and sim >= 0.58 * min(len(grams[i]), len(grams[j])))
                or (sim >= 6 and sim >= 0.8 * max(len(grams[i]), len(grams[j])))
            ):
                groups[find(i)] = find(j)
    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        r["group"] = rows[find(i)]["key"]
        r["cold"] = original.get(r["key"]) == "train"
        buckets[r["group"]].append(r)
    pool = []
    for group in buckets.values():
        members = [r for r in group if r["split"] == "full"]
        if not members:
            continue
        members.sort(
            key=lambda r: (
                0 if r["cold"] else 1 if original.get(r["key"]) == "val" else 2
            )
        )
        leader = members[0]
        if any(r["cold"] for r in members[1:]):
            raise ValueError("duplicate D0", [r["key"] for r in members])
        for r in members[1:]:
            r["split"] = "near_duplicate"
        if leader["cold"]:
            if any(original.get(r["key"]) == "val" for r in members):
                raise ValueError("old train/val overlap")
        elif original.get(leader["key"]) == "val":
            leader["split"] = "val"
        elif not any(r["key"] in original or r["sha256"] in seen for r in group):
            pool.append(leader)
    random.Random(42).shuffle(pool)
    for r in pool[:120]:
        r["split"] = "test"
    for r in pool[120 : 200 - sum(r["split"] == "val" for r in rows)]:
        r["split"] = "val"
    assert sum(r["cold"] and r["split"] == "full" for r in rows) == 30
    revision = read(SRC / "000.json")["revision"]
    plan = {
        "revision": revision,
        "seed": 42,
        "source": "ExamOCRBench/Task2",
        "pages": rows,
    }
    if LOCK.exists() and digest(read(LOCK)) != digest(plan):
        raise ValueError("split already locked")
    LOCK.write_text(json.dumps(plan, indent=2))
    print(digest(plan), Counter(r["split"] for r in rows))
    for split in ["cold", "full", "val"]:
        (DST / f"{split}.txt").write_text(
            "".join(f"./images/{k}.jpg\n" for k in keys(split))
        )
    (DST / "full.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(DST),
                "train": "full.txt",
                "val": "val.txt",
                "names": list(CLASSES.values()),
            }
        )
    )


if __name__ == "__main__":
    seal()
