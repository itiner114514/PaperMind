"""Single-scale transfer and OCR-aware completeness experiments."""

import json

from papermind.document import sha
from scripts.math_split import LOCK, ROOT, keys, read

OUT = ROOT / "artifacts/advance"
BASE = ROOT / "artifacts/unify"
OLD = ROOT / "artifacts/generalize/average/weights/best.pt"
OUT.mkdir(exist_ok=True)


def save(path, v):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(".new")
    t.write_text(json.dumps(v, ensure_ascii=False, allow_nan=False, indent=1))
    t.replace(path)


def data():
    d = read(BASE / "train.json")
    assert d["math_lock"] == sha(LOCK) and d["cc_manifest"] == sha(
        BASE / "cc-train.json"
    )
    assert not read(BASE / "similarity.json")["protected"]
    a, b = d["rows"][:336], d["rows"][336:]
    assert [x["id"] for x in a] == keys("full")
    assert len(b) == 882 and sum(len(x["items"]) for x in b) == 7854
    assert not ({x["id"] for x in a + b} & set(keys("val") + keys("test")))
    assert not (
        {p["split_group"] for p in read(BASE / "cc-train.json")}
        & {
            p["split_group"]
            for s in ("val", "test")
            for p in read(BASE / f"cc-{s}.json")
        }
    )
    return a, b
