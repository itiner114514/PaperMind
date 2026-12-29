"""Read only math-containing row groups from the pinned Task2 shard."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from fetch_dev import NAME, REV, ROOT, get

D = ROOT / "data/math"
URL = f"https://huggingface.co/datasets/{NAME}/resolve/{REV}/data/task2/train-00000-of-00001.parquet"
size = 7171681639


def fetch(pair):
    start, end = pair
    part = D / f"{start}-{end}.bin"
    if part.exists() and part.stat().st_size == end - start:
        return part
    for attempt in range(6):
        try:
            r = requests.get(
                URL, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=100
            )
            assert (
                r.status_code == 206
                and len(r.content) == end - start
                and r.headers["Content-Range"].startswith(f"bytes {start}-")
            ), (r.status_code, len(r.content))
            part.write_bytes(r.content)
            return part
        except (requests.RequestException, AssertionError) as e:
            print(start, repr(e)[:80], flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(start)


def init():
    tail = fetch((size - 2**20, size))
    path = D / "partial.parquet"
    if not path.exists():
        with path.open("wb") as f:
            f.write(b"PAR1")
            f.seek(size - tail.stat().st_size)
            f.write(tail.read_bytes())
    import pyarrow.parquet as pq

    return pq.ParquetFile(path)


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    for task in (1, 2):
        dest = D / f"task{task}.jsonl"
        if not dest.exists():
            dest.write_bytes(
                get(
                    f"https://huggingface.co/datasets/{NAME}/resolve/{REV}/metadata/task{task}_manifest.jsonl"
                ).content
            )
    paths = [json.loads(line) for line in (D / "task2.jsonl").read_text().splitlines()]

    def missing(i):
        return (
            paths[i]["subject"] == "Mathematics" and not (D / f"{i:03}.json").exists()
        )

    if not any(map(missing, range(len(paths)))):
        print(
            "Mathematics already downloaded. Run scripts.math_split for verification."
        )
        raise SystemExit(0)
    data = init()
    meta = data.metadata
    assert meta.num_rows == len(paths) and all(
        meta.row_group(g).num_rows == 32 for g in range(meta.num_row_groups)
    )

    def ranges():
        for g in range(meta.num_row_groups):
            if not any(missing(i) for i in range(32 * g, 32 * g + 32)):
                continue
            rg = meta.row_group(g)

            def offset(col):
                return col.dictionary_page_offset or col.data_page_offset

            a = offset(rg.column(0))
            last = rg.column(rg.num_columns - 1)
            b = offset(last) + last.total_compressed_size
            yield g, a, b

    def load(job):
        g, a, b = job
        part = fetch((a, b))
        with (D / "partial.parquet").open("r+b") as f:
            f.seek(a)
            f.write(part.read_bytes())
        return g

    jobs = list(ranges())
    print("groups", len(jobs))
    with ThreadPoolExecutor(5) as pool:
        for g in pool.map(load, jobs):
            for i, row in enumerate(data.read_row_group(g).to_pylist(), g * 32):
                if not missing(i):
                    continue
                img = row.pop("image")["bytes"]
                row["sha256"] = hashlib.sha256(img).hexdigest()
                assert (
                    row["sha256"] == paths[i]["image_sha256"]
                    and row["sample_id"] == paths[i]["sample_id"]
                )
                row["revision"] = REV
                row["gt"] = json.loads(row.pop("ground_truth_json"))
                (D / f"{i:03}.jpg").write_bytes(img)
                (D / f"{i:03}.json").write_text(
                    json.dumps(row, ensure_ascii=False, indent=2)
                )
            print(g, len(list(D.glob("*.json"))), flush=True)
