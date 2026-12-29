"""Detector-only development diagnostics. Never reads the test pages."""

import argparse
import json

import torch

from scripts.math_split import keys
from stage2.cache import WORK
from stage2.refine import adjust, encode, load, predict, vote
from stage2.train import measure, page, truth


def ablate(mode, sources):
    nets = (
        [load(p) for p in sorted((WORK / mode).glob("net*.pt"))]
        if mode != "raw"
        else []
    )
    if mode != "raw" and not nets:
        raise ValueError(mode)
    pages = []
    for k in keys("val"):
        views = {}
        for name, size in sources:
            b, lines, w, h = page(k, name, size)
            scores = (
                predict(nets, encode(b, lines, w, h))
                if nets and len(b)
                else (None, None)
            )
            views[name + str(size)] = (b, *scores)
        pages.append((views, truth(k)))
    report = {}

    def compare(name, selection, parameters=None):
        def combine(views):
            branch = []
            for key in selection:
                b, q, d = views[key]
                branch.append(
                    adjust(b, q, d, *parameters) if parameters and len(b) else b
                )
            return vote(branch)

        metrics = measure([(combine(views), g) for views, g in pages])
        print(name, " ".join(f"{100 * v:.2f}" for v in metrics.values()), flush=True)
        report[name] = metrics

    primary = next(iter(pages[0][0]))
    for key in pages[0][0]:
        compare(key, [key])
        if nets:
            compare(key + "-joint", [key], (0.5, 1, 0))
    if nets:
        for label, params in [
            ("rescore", (0.5, 0, 0)),
            ("regress", (0, 1, 0)),
            ("soft", (0.5, 1, 1)),
            ("strong", (0.8, 1, 1)),
            ("rank-only-soft", (0.5, 0, 1)),
            ("soft-only", (0, 0, 1)),
        ]:
            compare(label, [primary], params)
    if len(sources) > 1:
        for selected in [[primary, key] for key in list(pages[0][0])[1:]] + [
            list(pages[0][0])
        ]:
            label = "+".join(selected)
            compare(label, selected)
            if nets:
                compare(label + "-refine", selected, (0.5, 1, 0))
    out = WORK / ("dev-" + mode + "-" + "-".join(pages[0][0]) + ".json")
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("views", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    ablate(args.mode, [(v.split(":")[0], int(v.split(":")[1])) for v in args.views])
