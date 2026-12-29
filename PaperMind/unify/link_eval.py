"""Measure exact hierarchical edges with both end points matched at IoU .5."""

import numpy as np

from scripts.math_split import annotations, keys
from scripts.score_math import match, rate
from stage2.evaluate import save
from stage2.train import truth
from unify import BASE, graph
from unify.observe import TAGS, load, options
from unify.relations import relate
from unify.runtime import combine, resolve


def targets(k):
    items = annotations(k)
    ins = {
        e["parent_id"]: j
        for j, e in enumerate(items)
        if e["element_type"] == "Instruction"
    }
    ids = {e["element_id"]: j for j, e in enumerate(items)}
    rows = set()
    for i, e in enumerate(items):
        if e["element_type"] == "Instruction":
            continue
        j = (ins if e["element_type"] == "Question" else ids).get(e["parent_id"])
        if j is not None:
            rows.add((i, j))
    return rows


def evaluate(split):
    from unify.evaluate import check

    pin = check()
    names = ["primary", "free"]
    counters = {
        (m, n): np.zeros((2, 3), int)
        for m in names
        for n in ["distance", "graph", "selected"]
    }
    simple = options(TAGS)
    for k in keys(split):
        vals = load(k, TAGS)
        p = graph.data(k)
        _, out = graph.predict(graph.load("g-transfer"), p)
        g = truth(k)
        edges = targets(k)
        for m in names:
            a, _ = combine([resolve(vals, simple[t]) for t in pin["specs"][m]])
            cut = np.asarray(pin["cuts"][m])
            a = a[a[:, 4] >= cut[a[:, 5].astype(int)]]
            hits = match(a, g)
            for n in ["distance", "graph", "selected"]:
                links, _ = relate(a, p.q, out, n == "distance")
                z = counters[m, n]
                for i, _ in edges:
                    z[int(g[i, 4] == 2), 2] += 1
                for i, j, score in links:
                    if n == "selected" and score < 0.45:
                        continue
                    col = int(a[i, 5] == 2)
                    z[col, 1] += 1
                    z[col, 0] += int((hits.get(i), hits.get(j)) in edges)
    result = {
        m + "-" + n: [rate(*r.tolist()) for r in c] for (m, n), c in counters.items()
    }
    save(BASE / f"{split}-relations.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    import sys

    import torch

    torch.set_num_threads(2)
    evaluate(sys.argv[1])
