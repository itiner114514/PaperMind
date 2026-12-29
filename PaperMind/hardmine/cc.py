"""Local cross-domain check on jz315 / Chinese Exam Question Regions (labels CC BY 4.0)."""

import hashlib
import json

import pyarrow.parquet as pq

from hardmine import BASE
from hardmine.external import download
from scripts.math_split import LOCK, read

REV = "7accd6f1957c1e1128f2f4dfd0c46ae323cbac28"
URL = f"https://huggingface.co/datasets/ccace/chinese-exam-question-regions/resolve/{REV}/"


def unpack():
    path = BASE / "cc-test.parquet"
    if not path.exists():
        path.write_bytes(download(URL + "test-00000-of-00001.parquet"))
    sources = BASE / "sources.json"
    if not sources.exists():
        sources.write_bytes(download(URL + "sources.json"))
    profiles = read(sources)
    hold = {
        p
        for r in profiles
        if r["subject"] == "math" and r["split"] == "test"
        for p in r["page_ids"]
    }
    full = {r["sha256"] for r in read(LOCK)["pages"]}
    dest = BASE / "cc"
    dest.mkdir(exist_ok=True)
    info = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
        for r in batch.to_pylist():
            if r["page_id"] not in hold:
                continue
            assert r["subject"] == "math" and not r["human_verified"]
            img = r.pop("image")["bytes"]
            assert (
                hashlib.sha256(img).hexdigest() == r["image_sha256"]
                and r["image_sha256"] not in full
            )
            key = f"c{len(info):03}"
            (dest / f"{key}.jpg").write_bytes(img)
            info[key] = {
                k: r[k]
                for k in [
                    "page_id",
                    "source_id",
                    "split_group",
                    "bboxes",
                    "width",
                    "height",
                    "image_sha256",
                    "kinds",
                ]
            }
    assert {r["page_id"] for r in info.values()} == hold
    (BASE / "cc-labels.json").write_text(json.dumps(info))
    print(
        len(info),
        len({r["split_group"] for r in info.values()}),
        sum(len(r["bboxes"]) for r in info.values()),
    )


if __name__ == "__main__":
    unpack()
