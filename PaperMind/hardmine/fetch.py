"""Read a fixed cross-subject sample locally. Each row is checked against the manifest."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryFile

import pyarrow.parquet as pq
import requests

from hardmine import BASE
from scripts.fetch_dev import NAME, REV
from scripts.math_split import SRC

DEST = BASE / "extra"
GROUPS = (21, 24, 36, 46, 68, 34)
SIZE = 7171681639
URL = f"https://huggingface.co/datasets/{NAME}/resolve/{REV}/data/task2/train-00000-of-00001.parquet"


def get(a, b):
    for attempt in range(5):
        try:
            with requests.get(
                URL, headers={"Range": f"bytes={a}-{b - 1}"}, stream=True, timeout=90
            ) as resp:
                if (
                    resp.status_code != 206
                    or resp.headers.get("Content-Range") != f"bytes {a}-{b - 1}/{SIZE}"
                ):
                    raise ValueError(f"range {resp.status_code}")
                blob = resp.content
                if len(blob) != b - a:
                    raise ValueError("short read")
                return blob
        except (requests.RequestException, ValueError) as exc:
            print(a, type(exc).__name__, attempt, flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(a)


def fetch():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(s) for s in (SRC / "task2.jsonl").read_text().splitlines()]
    tail = get(SIZE - 2**20, SIZE)

    def one(g):
        with TemporaryFile(dir=DEST) as f:
            f.write(b"PAR1")
            f.seek(SIZE - len(tail))
            f.write(tail)
            data = pq.ParquetFile(f)
            meta = data.metadata
            assert meta.num_rows == len(manifest) and meta.row_group(g).num_rows == 32
            rg = meta.row_group(g)

            def pos(c):
                return c.dictionary_page_offset or c.data_page_offset

            a = pos(rg.column(0))
            last = rg.column(rg.num_columns - 1)
            b = pos(last) + last.total_compressed_size
            print("fetch", g, b - a, flush=True)
            f.seek(a)
            for start in range(a, b, 16 * 2**20):
                f.write(get(start, min(b, start + 16 * 2**20)))
            f.flush()
            for i, r in enumerate(data.read_row_group(g).to_pylist(), g * 32):
                ref = manifest[i]
                img = r.pop("image")["bytes"]
                assert (
                    r["sample_id"] == ref["sample_id"]
                    and hashlib.sha256(img).hexdigest() == ref["image_sha256"]
                )
                assert ref["subject"] in ("Chinese", "English")
                gt = json.loads(r["ground_truth_json"])
                assert gt["coordinate_system"] == "normalized_1000"
                k = f"x{i:04}"
                (DEST / f"{k}.jpg").write_bytes(img)
                (DEST / f"{k}.json").write_text(
                    json.dumps(
                        {
                            **ref,
                            "revision": REV,
                            "gt": gt,
                            "image_width": r["image_width"],
                            "image_height": r["image_height"],
                        },
                        ensure_ascii=False,
                    )
                )
            print("ok", g, flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                one,
                [
                    g
                    for g in GROUPS
                    if not all(
                        (DEST / f"x{i:04}.json").exists()
                        for i in range(g * 32, g * 32 + 32)
                    )
                ],
            )
        )


if __name__ == "__main__":
    fetch()
