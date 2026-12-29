"""Decode fixed, off-the-shelf OCR features without the course dataset's tuned head."""

import argparse

import numpy as np

from papermind.document import sha
from papermind.ocr import RECOG, Recognizer
from scripts.decode_math import decode
from scripts.math_split import ROOT, SRC, keys, read

if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("split", choices=["dev", "test"])
    split = arg.parse_args().split
    out = ROOT / "artifacts/crossfit"
    if split == "test":
        assert (out / "sealed.json").exists()
    import json

    model = Recognizer()
    head = sha(RECOG)
    dest = out / "lines"
    dest.mkdir(exist_ok=True, parents=True)
    ids = keys("full") + keys("val") if split == "dev" else keys("test")
    for k in ids:
        path = dest / f"{k}.json"
        if path.exists():
            assert read(path)["head"] == head
            continue
        meta = read(SRC / f"{k}.json")
        with np.load(ROOT / f"data/features/{k}.npz") as arr:
            lines = decode(model, arr)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "width": meta["image_width"],
                    "height": meta["image_height"],
                    "head": head,
                    "lines": lines,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        tmp.replace(path)
        print(k, len(lines), flush=True)
