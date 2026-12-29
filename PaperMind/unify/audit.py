"""Check identities, near duplicates and geometry before allowing training."""

import json
from collections import Counter

import cv2
import numpy as np

from hardmine import BASE as HM
from papermind.document import sha
from scripts.math_split import LOCK, read
from unify import BASE


def fingerprint(path):
    a = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    b = cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype("float32"))[:8, :8]
    return a.shape[:2], int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")


def scan():
    records = read(LOCK)["pages"]
    refs = [(r["key"], int(r["phash"], 16)) for r in records]
    files = {r["sha256"] for r in records}
    for k in read(HM / "pool.json")["transfer"]:
        p = HM / f"extra/{k}.jpg"
        refs.append((k, fingerprint(p)[1]))
        files.add(sha(p))
    stats = Counter()
    groups = {}
    seen = []
    duplicates = []
    overlap = []
    protected = []
    geometry = []
    for split in ["test", "val", "train"]:
        data = read(BASE / f"cc-{split}.json")
        if split == "train":
            fixed = list(refs)
        groups[split] = {r["split_group"] for r in data}
        for r in data:
            k = r["page_id"]
            path = BASE / f"cc/{k}.jpg"
            assert sha(path) == r["image_sha256"] and r["image_sha256"] not in files
            files.add(r["image_sha256"])
            (h, w), d = fingerprint(path)
            assert [w, h] == [r["width"], r["height"]]
            if split != "train":
                refs.append((k, d))
                continue
            dist, near = min(((d ^ a).bit_count(), v) for v, a in fixed)
            protected.append([dist, k, near])
            for v, a in seen:
                if (d ^ a).bit_count() <= 6:
                    duplicates.append([k, v, (d ^ a).bit_count()])
            seen.append((k, d))
            b = np.array(r["bboxes"])
            assert (
                len(b) == len(r["kinds"]) == len(r["question_ids"])
                and not r["human_verified"]
            )
            stats.update(r["kinds"])
            stats["landscape"] += int(w > h)
            stats["multi_fragment_pages"] += int(len(set(r["question_ids"])) < len(b))
            stats["repeated_box"] += len(b) - len(np.unique(b, axis=0))
            invalid = (
                ~np.isfinite(b).all(1)
                | (b < 0).any(1)
                | (b > [w, h, w, h]).any(1)
                | (b[:, 2:] <= b[:, :2]).any(1)
            )
            for j in np.where(invalid)[0]:
                geometry.append([k, int(j), b[j].tolist()])
            z = b[:, None]
            inter = (
                (
                    np.minimum(z[:, :, 2:], b[None, :, 2:])
                    - np.maximum(z[:, :, :2], b[None, :, :2])
                )
                .clip(0)
                .prod(-1)
            )
            areas = (b[:, 2:] - b[:, :2]).prod(-1)
            frac = inter / np.minimum(areas[:, None], areas[None, :]).clip(1)
            for i, j in zip(*np.where(np.triu(frac, 1) > 0.30), strict=True):
                overlap.append([k, int(i), int(j), round(float(frac[i, j]), 4)])
    assert sum(map(len, groups.values())) == len(set.union(*groups.values()))
    out = {
        "stats": stats,
        "protected_nearest": min(protected),
        "protected_review": [v for v in protected if v[0] <= 6],
        "internal_review": duplicates,
        "invalid": geometry,
        "overlap": overlap,
    }
    (BASE / "checks.json").write_text(json.dumps(out, indent=2))
    print(
        stats,
        min(protected),
        len(out["protected_review"]),
        len(duplicates),
        len(geometry),
        len(overlap),
    )


if __name__ == "__main__":
    scan()
