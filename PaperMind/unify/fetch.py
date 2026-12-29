"""Private local use of jz315 annotations, pinned to the same release as the earlier stress test."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
import requests

from hardmine import BASE as OLD
from hardmine.cc import REV, URL
from scripts.math_split import read
from unify import BASE

ROOT = BASE / "cc"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def take(spec):
    name = spec["path"]
    path = ROOT / name
    if name.startswith("test-"):
        path = OLD / "cc-test.parquet"
    if not path.exists() or digest(path) != spec["lfs"]["oid"]:
        assert not name.startswith("test-")
        tmp = path.with_suffix(".partial")
        for attempt in range(5):
            try:
                with requests.get(URL + name, stream=True, timeout=110) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as f:
                        for buf in r.iter_content(2**20):
                            f.write(buf)
                if (
                    tmp.stat().st_size != spec["size"]
                    or digest(tmp) != spec["lfs"]["oid"]
                ):
                    raise ValueError("checksum")
                tmp.replace(path)
                break
            except (ValueError, requests.RequestException) as exc:
                print(name, attempt, type(exc).__name__, flush=True)
                time.sleep(2**attempt)
        else:
            raise RuntimeError(name)
    assert digest(path) == spec["lfs"]["oid"]
    part = {"validation": "val", "train": "train", "test": "test"}[name.split("-")[0]]
    profiles = {
        k: g
        for g in read(OLD / "sources.json")
        if g["subject"] == "math" and g["split"] == part
        for k in g["page_ids"]
    }
    out = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=12):
        for r in batch.to_pylist():
            if r["subject"] != "math":
                continue
            src = profiles[r["page_id"]]
            assert (
                src["split_group"] == r["split_group"]
                and src["source_id"] == r["source_id"]
            )
            raw = r.pop("image")["bytes"]
            assert hashlib.sha256(raw).hexdigest() == r["image_sha256"]
            k = r["page_id"]
            assert k.replace("-", "").isalnum()
            (ROOT / f"{k}.jpg").write_bytes(raw)
            r.pop("yolo_labels")
            out.append(dict(r, split=part))
    (ROOT / path.with_suffix(".json").name).write_text(json.dumps(out))
    print(name, len(out), flush=True)
    return out


def main():
    BASE.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True, mode=0o700)
    tree = BASE / "tree.json"
    if not tree.exists():
        r = requests.get(
            f"https://huggingface.co/api/datasets/ccace/chinese-exam-question-regions/tree/{REV}",
            timeout=60,
        )
        r.raise_for_status()
        tree.write_bytes(r.content)
    files = [f for f in read(tree) if f["path"].endswith(".parquet")]
    assert len(files) == 13
    with ThreadPoolExecutor(4) as pool:
        allrows = [r for part in pool.map(take, files) for r in part]
    assert len(allrows) == len({r["page_id"] for r in allrows}) == 911
    sets = {}
    for split, size in [("train", 882), ("val", 15), ("test", 14)]:
        rows = sorted(
            [r for r in allrows if r["split"] == split], key=lambda x: x["page_id"]
        )
        assert len(rows) == size
        sets[split] = {r["split_group"] for r in rows}
        (BASE / f"cc-{split}.json").write_text(json.dumps(rows))
        print(
            split,
            len(rows),
            len(sets[split]),
            sum(len(r["bboxes"]) for r in rows),
            flush=True,
        )
    assert sum(len(a) for a in sets.values()) == len(set.union(*sets.values()))


if __name__ == "__main__":
    main()
