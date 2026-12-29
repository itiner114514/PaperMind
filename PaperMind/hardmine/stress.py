"""Evaluate external sources separately. Never perform validation or training on their predictions."""

import argparse
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch

from hardmine import BASE
from hardmine.evaluate import check
from hardmine.parse import Generator
from papermind.document import sha
from scripts.math_split import LOCK, read
from scripts.score_math import ap50, match
from stage2.evaluate import save


def targets():
    a = read(BASE / "hilex-test.json")
    by = defaultdict(list)
    for v in a["annotations"]:
        by[v["image_id"]].append(v)
    for v in a["images"]:
        k = f"h{v['id']:03}"
        g = {"HiLEx-Question_Block": [], "HiLEx-Question_Answer_Block": []}
        for r in by[v["id"]]:
            if r["category_id"] not in (4, 5):
                continue
            x, y, w, h = r["bbox"]
            tag = (
                "HiLEx-Question_Block"
                if r["category_id"] == 5
                else "HiLEx-Question_Answer_Block"
            )
            g[tag].append([x, y, x + w, y + h])
        yield k, BASE / f"hilex/{k}.jpg", v, g
    for k, r in read(BASE / "cc-labels.json").items():
        yield k, BASE / f"cc/{k}.jpg", r, {"Chinese-Exam-Question-Regions": r["bboxes"]}


def score(a, g, cut):
    g = np.asarray(g, dtype=float).reshape(-1, 4)
    hits = match(a, np.c_[g, np.zeros(len(g))]) if len(g) else {}
    return {
        "gt": len(g),
        "pred": int((a[:, 4] >= cut).sum()),
        "correct": sum(int(a[j, 4] >= cut) for j in hits),
        "ap": [[float(r[4]), int(j in hits)] for j, r in enumerate(a)],
    }


def run(device):
    policies = check()
    tags = ["free", "independent", "one", "assisted"]
    required = sorted({policies[t]["branches"][0] for t in tags})
    net = Generator(required, device)
    root = BASE / "stress"
    root.mkdir(exist_ok=True)
    frozen = sha(BASE / "sealed.json")
    prev = read(LOCK)["pages"]
    seen = {r["sha256"] for r in prev}
    phashes = [int(r["phash"], 16) for r in prev]
    for k in read(BASE / "pool.json")["transfer"]:
        path = BASE / f"extra/{k}.jpg"
        seen.add(sha(path))
        phashes.append(phash(cv2.imread(str(path))))
    results = defaultdict(list)
    missing = 0
    for i, (k, path, ref, labels) in enumerate(targets()):
        ocr = BASE / f"{k[0]}ocr/{k}.json"
        if not ocr.is_file():
            missing += 1
            continue
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        assert (w, h) == (ref["width"], ref["height"])
        assert sha(path) not in seen
        code = phash(im)
        dist = min((code ^ v).bit_count() for v in phashes)
        out = root / f"{k}.json"
        if not out.exists():
            page = net.page(im, read(ocr))
            rows = {}
            for tag in tags:
                branch = policies[tag]["branches"][0]
                a, _ = page.get(branch)
                b = a[a[:, 5] == 0].copy()
                b[:, :4] *= [w, h, w, h]
                rows[tag] = {
                    key: score(b, g, policies[tag]["threshold"][0])
                    for key, g in labels.items()
                }
            save(
                out,
                {
                    "seal": frozen,
                    "image": sha(path),
                    "ocr": sha(ocr),
                    "rows": rows,
                    "min_phash": dist,
                },
            )
        row = read(out)
        assert (
            row["seal"] == frozen
            and row["image"] == sha(path)
            and row["ocr"] == sha(ocr)
        )
        for key in labels:
            results[key].append(row)
        if (i + 1) % 25 == 0:
            print("processed", i + 1, flush=True)
    if missing:
        print("remaining OCR", missing)
        return
    output = {}
    for key, rows in results.items():
        entry = {"pages": len(rows), "min_phash": min(r["min_phash"] for r in rows)}
        for tag in tags:
            parts = [r["rows"][tag][key] for r in rows]
            counts = Counter()
            for r in parts:
                counts.update({k: r[k] for k in ["gt", "pred", "correct"]})
            entry[tag] = {
                "AP50": ap50([p for r in parts for p in r["ap"]], counts["gt"]),
                **dict(counts),
            }
        output[key] = entry
        print(key, entry, flush=True)
    save(BASE / "external.json", output)


def phash(im):
    small = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype("float32"))[:8, :8]
    return int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--device", default="mps")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(arg.parse_args().device)
