"""Dev and (after freeze) held predictions. No target box is supplied to the decoder."""

import argparse
from functools import lru_cache

import numpy as np
import torch

from crossfit import ink
from crossfit.sources import inputs, ocr
from hardmine import BASE as HM
from hardmine.runtime import Page
from scripts.math_split import keys, read
from unify import BASE, adapt, graph, train
from unify.model import predict

OLD = ("assisted", "independent", "two", "edges-verified-hard-recover")


@lru_cache
def old():
    return read(HM / "sealed.json")["policies"]


def branch(page, boxes, mode):
    a, s = Page(
        dict(page.pred, pointer=boxes), page.text, page.w, page.h, page.raster
    ).get(mode + ":blend")
    return a, s


def store(path, values):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **{k: np.c_[a, s] for k, (a, s) in values.items()})
    tmp.replace(path)


def raw(a):
    return a, np.zeros(len(a), int)


@torch.inference_mode()
def run(split, tag):
    if split == "test":
        from unify.evaluate import check

        check()
    folder = BASE / "pred" / tag
    folder.mkdir(parents=True, exist_ok=True)
    if tag != "old":
        assert (BASE / tag / "done.json").exists(), tag
    if tag == "short":
        from unify import short

        for k in keys(split):
            path = folder / f"{k}.npz"
            if path.exists():
                continue
            p, text = short.data(k)
            a = short.predict(p, text)
            store(path, {"short": (a, np.full(len(a), 5))})
    elif tag == "old" or tag.startswith("g-"):
        for i, k in enumerate(keys(split)):
            path = folder / f"{k}.npz"
            if path.exists():
                continue
            names = (
                ["grid", "yolo", "pointer", "detail"]
                if tag == "old"
                else ["grid", "yolo"]
            )
            page = Page(*inputs(k, "final", names), raster=ink.read(k))
            if tag == "old":
                values = {name: page.combine(old()[name]["branches"]) for name in OLD}
            else:
                p = graph.record(page.text, page.w, page.h, page.raster)
                b, _ = graph.predict(graph.load(tag), p)
                values = {tag: raw(b)}
                for mode in ["edges", "ink"]:
                    values[mode + "-" + tag] = branch(page, b, mode)
            store(path, values)
            if (i + 1) % 40 == 0:
                print(tag, split, i + 1, flush=True)
    else:
        tuned = tag.startswith("tuned-")
        net = adapt.load(tag) if tuned else train.load(tag)
        data = []
        for k in keys(split):
            _, w, h = ocr(k)
            data.append((k, w, h, False))
        if split != "full" and not tuned:
            data.extend(
                (r["page_id"], r["width"], r["height"], True)
                for r in read(BASE / f"cc-{split}.json")
            )
        data = [r for r in data if not (folder / f"{r[0]}.npz").exists()]
        for i in range(0, len(data), 8):
            batch = data[i : i + 8]
            out = net(
                torch.stack(
                    [
                        adapt.features(train.xread(k), *ocr(k))
                        if tuned
                        else train.xread(k)
                        for k, *_ in batch
                    ]
                ).contiguous(memory_format=torch.channels_last)
            )[0]
            for (k, w, h, cc), o in zip(batch, out, strict=True):
                b = predict(net, o, w, h, cc and tag.startswith("hierarchy"))
                values = {tag: raw(b)}
                if tag.startswith("hierarchy") and not cc:
                    values["whole-" + tag] = raw(predict(net, o, w, h, True))
                store(folder / f"{k}.npz", values)
    print(tag, split, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "full", "test"])
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    for tag in args.tags:
        run(args.split, tag)
