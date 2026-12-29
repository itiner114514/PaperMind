"""CTC labels from training-page transcriptions, with OCR only guiding alignment."""

import itertools
import json
import re

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from papermind.pipeline import HEAD
from scripts.math_split import ROOT, RUN, SRC, annotations, keys, read
from scripts.train_rec import train

OUT = RUN / "rec"
LABELS = OUT / "labels.json"


def align(line, elems, w, h):
    t = re.sub(r"\s", "", line["text"])
    if len(t) < 5 or not re.search("[一-龥]", t):
        return
    q = np.array(line["quad"]) * [1000 / w, 1000 / h]
    a, b = q.min(0), q.max(0)
    candidates = set()
    for e in elems:
        if e["element_type"] == "ResponseSlot" or not e["attributes"].get(
            "text_evaluation_eligible"
        ):
            continue
        box = np.array(e["bbox"])
        if (
            np.maximum(0, np.minimum(b, box[2:]) - np.maximum(a, box[:2])).prod()
            < 0.5 * (b - a).prod()
        ):
            continue
        # Never teach a placeholder, formula or markup as visible text.
        for segment in re.split(
            r"\{[^}]*区域[^}]*\}|\$[^$]*\$|<[^>]+>", e["text"] or ""
        ):
            ref = re.sub(r"\s", "", segment)
            if len(ref) < 5:
                continue
            hit = fuzz.partial_ratio_alignment(t, ref)
            y = ref[hit.dest_start : hit.dest_end]
            # No partial alignment that truncates either end of the actual crop.
            if hit.src_start or hit.src_end != len(t) or len(y) != len(t):
                continue
            if re.search(r"[\uff08(][^\uff08\uff09()]{1,3}[)\uff09]", t) and re.search(
                r"[\uff08(][)\uff09]", y
            ):
                continue
            # Only length-preserving changes. Placeholder fragments are too noisy.
            if (
                len(y) >= 5
                and sum(a != b for a, b in zip(t, y, strict=True))
                <= max(1, len(t) // 8)
                and Levenshtein.normalized_similarity(t, y) >= 0.8
            ):
                candidates.add(y)
    if len(candidates) == 1:
        return candidates.pop()


def sample(rec):
    rows = []
    samples = []
    reviewed = {r["id"]: r for r in read(ROOT / "configs/lines.json")}
    dev = {r["key"]: r["split"] for r in read(ROOT / "data/layout/manifest.json")}
    for k in keys("full") + [k for k in keys("val") if dev.get(k) == "val"]:
        val = dev.get(k) == "val"
        raw = read(SRC / f"{k}.json")
        elems = annotations(k)
        lines = read(RUN / "cold/lines" / f"{k}.json")["lines"]
        with np.load(ROOT / f"data/features/{k}.npz") as cache:
            for i, line in enumerate(lines):
                ident = f"{k}-{i}"
                if ident in reviewed:
                    assert reviewed[ident]["quad"] == line["quad"]
                    target = reviewed[ident]["text"]
                    source = "review"
                elif val:
                    continue
                else:
                    target = align(line, elems, raw["image_width"], raw["image_height"])
                    source = "aligned"
                if not target or (
                    not val and not all(c in rec.decoder.dict for c in target)
                ):
                    continue
                x = cache[str(i)]
                if not val and len(target) + sum(
                    a == b for a, b in itertools.pairwise(target)
                ) > len(x):
                    continue
                row = {
                    "id": ident,
                    "page": k,
                    "text": target,
                    "source": source,
                    "split": "val" if val else "train",
                }
                rows.append(row)
                samples.append((row, x))
    assert sum(r["split"] == "val" for r in rows) == 58
    print(len(rows), len({r["page"] for r in rows}), flush=True)
    LABELS.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    return samples


if __name__ == "__main__":
    train(
        out=OUT, label_file=LABELS, sampler=sample, head=HEAD, steps=600, interval=100
    )
