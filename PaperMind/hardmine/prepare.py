"""Deduplicate real supplemental pages before any training. File names identify retained pages."""

import hashlib
import json
import re
from collections import defaultdict

import cv2
import numpy as np

from hardmine import BASE
from scripts.math_split import LOCK, SRC, read


def grams(raw):
    text = re.sub(
        r"\{[^}]*区域[^}]*\}|[^a-zA-Z0-9一-龥]",
        "",
        "".join(
            e["text"] or ""
            for e in raw["gt"]["elements"]
            if e["element_type"] == "Question"
        ),
    )
    return {text[i : i + 6] for i in range(len(text) - 5)}


def duplicate(a, b):
    if a[0] == b[0] or (a[1] ^ b[1]).bit_count() <= 6:
        return True
    n = len(a[2] & b[2])
    return (n >= 12 and n >= 0.58 * min(len(a[2]), len(b[2]))) or (
        n >= 6 and n >= 0.8 * max(len(a[2]), len(b[2]))
    )


def accepted():
    pages = read(LOCK)["pages"]
    groups = defaultdict(list)
    known = []
    for r in pages:
        groups[r["group"]].append(r)
        known.append(
            (r["sha256"], int(r["phash"], 16), grams(read(SRC / (r["key"] + ".json"))))
        )
    recover = [
        rs[0]["key"]
        for rs in groups.values()
        if {r["split"] for r in rs} == {"quarantine"}
    ]
    transfer = []
    extra = sorted((BASE / "extra").glob("x*.json"))
    assert len(extra) == 192
    for p in extra:
        raw = read(p)
        img = p.with_suffix(".jpg")
        assert hashlib.sha256(img.read_bytes()).hexdigest() == raw["image_sha256"]
        im = cv2.imread(str(img), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        assert list(im.shape[:2]) == [raw["image_height"], raw["image_width"]]
        small = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
        d = cv2.dct(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype("float32"))[:8, :8]
        ph = int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")
        key = (raw["image_sha256"], ph, grams(raw))
        if not any(duplicate(key, ref) for ref in known):
            transfer.append(p.stem)
        known.append(key)
    return {"recover": recover, "transfer": transfer}


def run(worker=None):
    from papermind.document import sha
    from papermind.ocr import RECOG, Detector, Recognizer, rectify

    det, rec = Detector(), Recognizer()
    head = sha(RECOG)
    folder = BASE / "prepared"
    folder.mkdir(exist_ok=True)
    selected = accepted()
    print({k: len(ids) for k, ids in selected.items()}, flush=True)
    pool = defaultdict(list)
    for tag, ids in selected.items():
        if worker is not None:
            if tag == "recover":
                continue
            ids = list(reversed(ids[worker::4]))
        for k in ids:
            directory = SRC if tag == "recover" else BASE / "extra"
            raw = read(directory / f"{k}.json")
            dest = folder / f"{k}.json"
            if not dest.exists():
                types = ["Question", "Instruction"]
                el = [e for e in raw["gt"]["elements"] if e["element_type"] in types]

                def ok(e):
                    a = e["attributes"]
                    if (
                        not e["bbox"]
                        or not a.get("layout_evaluation_eligible")
                        or a.get("bbox_quality") != "exact"
                    ):
                        return False
                    x, y, r, b = e["bbox"]
                    return 0 <= x < r <= 1000 and 0 <= y < b <= 1000

                if not el or not all(map(ok, el)):
                    continue
                target = [
                    [
                        *(np.asarray(e["bbox"]) / 1000).tolist(),
                        types.index(e["element_type"]),
                    ]
                    for e in el
                ]
                im = cv2.imread(
                    str(directory / f"{k}.jpg"),
                    cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
                )
                assert (raw["image_height"], raw["image_width"]) == im.shape[:2]
                quads = det.predict(im)
                if not quads or len(quads) > 220:
                    continue
                pred = rec.predict([rectify(im, q) for q in quads], with_visual=True)
                lines = [
                    {"quad": q, "text": p[0], "score": p[1], "visual": p[2]}
                    for q, p in zip(quads, pred, strict=True)
                ]
                data = {
                    "lines": lines,
                    "targets": target,
                    "head": head,
                    "width": im.shape[1],
                    "height": im.shape[0],
                    "subject": raw.get("subject", "Mathematics"),
                    "sha": sha(directory / f"{k}.jpg"),
                }
                tmp = dest.with_suffix(f".{worker}.tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
                tmp.replace(dest)
            assert read(dest)["head"] == head
            pool[tag].append(k)
            print(tag, k, len(pool[tag]), flush=True)
        if worker is not None:
            continue
        (BASE / "pool.json").write_text(json.dumps(pool, indent=2))


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]) if len(sys.argv) > 1 else None)
