"""Post-evaluation diagnostics for the fixed ink plus YOLO ablation. No new policy."""

import numpy as np
import torch

from crossfit import ink
from crossfit.diagnose import old_hits
from crossfit.evaluate import check
from crossfit.folds import OUT
from crossfit.runtime import Page, required
from crossfit.sources import inputs
from generalize.detector import WORK
from scripts.math_split import keys, read
from scripts.score_math import match
from stage2.audit import bootstrap
from stage2.evaluate import save
from stage2.train import truth


def comparison():
    torch.set_num_threads(1)
    curr = check()["edges-held"]
    prev = read(WORK / "sealed.json")["policies"]["primary"]
    seen = set()
    previous = set()
    independent = set()
    for k in keys("test"):
        p = Page(*inputs(k, "final", required(curr["branches"])), raster=ink.read(k))
        g = truth(k)
        q = g[g[:, 4] == 0]
        if not len(q):
            continue
        old = old_hits(k, q, prev)
        previous.update((k, j) for j in old)
        _, _, _, a, origin = p.document(k, curr)
        hits = match(a, q)
        seen.update((k, j) for j in hits.values())
        independent.update((k, j) for i, j in hits.items() if origin[i] == 0)
    assert len(seen) == read(OUT / "test.json")["edges-held"]["question"]["correct"]
    assert len(previous) == read(WORK / "test.json")["primary"]["question"]["correct"]
    draws = np.random.default_rng(42).integers(0, 120, (2000, 120))
    delta = bootstrap(read(OUT / "test-edges-held-rows.json"), draws) - bootstrap(
        read(WORK / "test-primary-rows.json"), draws
    )
    stats = {
        "gained": len(seen - previous),
        "lost": len(previous - seen),
        "newFromLines": len(independent - previous),
        "interval": np.percentile(delta.mean(0), [2.5, 97.5]).tolist(),
    }
    print(stats)
    save(OUT / "supplement.json", stats)


if __name__ == "__main__":
    comparison()
