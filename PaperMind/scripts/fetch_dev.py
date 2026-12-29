"""只取 ExamOCRBench Task2 的开发页，逐图对照固定版本的 SHA256。"""

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/dev"
REV = "2a2dbb390b5e5313c7da7e4080de45e5c9f46774"
NAME = "jiangxuhao/ExamOCRBench"
URL = "https://datasets-server.huggingface.co/rows"


def get(url, **params):
    with requests.Session() as s:
        s.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4,
                    backoff_factor=1,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        r = s.get(url, params=params, timeout=100)
        r.raise_for_status()
        return r


def fetch(pair):
    start, expected = pair
    if all(
        (OUT / f"{i:03}.json").exists() for i in range(start, start + len(expected))
    ):
        return
    r = get(
        URL,
        dataset=NAME,
        config="task2",
        split="train",
        offset=start,
        length=len(expected),
    )
    if r.headers.get("x-revision", REV) != REV:
        raise ValueError("数据源版本变化，请先核对标注")
    rows = r.json()["rows"]
    for entry, exp in zip(rows, expected, strict=True):
        i, row = entry["row_idx"], entry["row"]
        img = base64.b64decode(row.pop("image")["bytes"])
        if (
            hashlib.sha256(img).hexdigest() != exp["image_sha256"]
            or row["sample_id"] != exp["sample_id"]
            or row["subject"] != "Mathematics"
        ):
            raise ValueError(f"清单不一致 {i}")
        row["sha256"] = exp["image_sha256"]
        row["revision"] = REV
        row["gt"] = json.loads(row.pop("ground_truth_json"))
        (OUT / f"{i:03}.jpg").write_bytes(img)
        (OUT / f"{i:03}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2))
    print(start, "ok", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    src = f"https://huggingface.co/datasets/{NAME}/resolve/{REV}/metadata/task2_manifest.jsonl"
    manifest = [json.loads(v) for v in get(src).text.splitlines()][:40]
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                fetch, [(i, manifest[i : i + 2]) for i in range(0, len(manifest), 2)]
            )
        )
