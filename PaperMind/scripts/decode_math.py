"""Decode the frozen encoder cache with one of two adapted Paddle heads."""

import argparse
import json
import time

import numpy as np
import paddle

from papermind.document import sha
from papermind.ocr import Recognizer
from papermind.pipeline import HEAD
from scripts.math_split import ROOT, RUN, keys


def head_path(budget):
    return HEAD if budget == "cold" else RUN / "rec/best.pdparams"


@paddle.no_grad()
def decode(rec, arr):
    texts = []
    qs = arr["quads"]
    for i in range(0, len(qs), 10):
        group = [arr[str(j)] for j in range(i, min(i + 10, len(qs)))]
        logits = rec.fc(paddle.to_tensor(np.concatenate(group)))
        probs = paddle.nn.functional.softmax(logits, axis=-1).numpy()
        idx = probs.argmax(axis=1)
        conf = probs[np.arange(len(idx)), idx]
        pos = 0
        for x in group:
            s = slice(pos, pos + len(x))
            t, c = rec.decoder.decode(
                idx[None, s], conf[None, s], is_remove_duplicate=True
            )[0]
            texts.append(
                {
                    "quad": qs[len(texts)].tolist(),
                    "score": float(c),
                    "text": t,
                    "visual": x.mean(0).tolist(),
                }
            )
            pos += len(x)
    return texts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("budget", choices=["cold", "full"])
    p.add_argument("split", choices=["dev", "test", "d0", "val"])
    args = p.parse_args()
    head = head_path(args.budget)
    model = sha(head)
    rec = Recognizer(head)
    out = RUN / args.budget / "lines"
    out.mkdir(exist_ok=True, parents=True)
    todo = keys("test") if args.split == "test" else keys("full") + keys("val")
    if args.split == "val":
        todo = keys("val")
    if args.split == "d0":
        todo = keys("cold") + [k for k in keys("val") if int(k) < 40]
    # Cold decoding of extra training pages is used only to align full CTC labels.
    for k in todo:
        path = out / f"{k}.json"
        if path.exists() and json.loads(path.read_text())["head"] == model:
            continue
        cache = ROOT / "data/features" / f"{k}.npz"
        while not cache.exists():
            time.sleep(2)
        with np.load(cache) as arr:
            start = time.perf_counter()
            lines = decode(rec, arr)
            duration = time.perf_counter() - start
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "head": model,
                        "lines": lines,
                        "seconds": duration,
                        "encoderSeconds": float(arr["seconds"]),
                    },
                    ensure_ascii=False,
                )
            )
            tmp.replace(path)
        print(k, len(lines), round(duration, 3), flush=True)
