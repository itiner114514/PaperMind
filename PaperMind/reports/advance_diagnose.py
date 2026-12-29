"""Score-size error strata on validation pages. No selection and no test labels."""

from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from advance import OUT, keys, save
from advance.evaluate import unpack
from stage2.train import truth
from scripts.score_math import match
from papermind.structure import overlap
from hardmine.audit import error_type


def summarize(table):
    ctr = Counter()
    for k in keys("val"):
        boxes = table[k][0]
        q = boxes[boxes[:, 5] == 0]
        g = truth(k)
        g = g[g[:, 4] == 0]
        if not len(g):
            continue
        hits = match(q, g)
        cover = overlap(q[:, :4], g[:, :4]).max(0) if len(q) else np.zeros(len(g))
        matchscore = {v: q[i, 4] for i, v in hits.items()}
        for i, z in enumerate(g):
            cat = "short" if z[3] - z[1] < 0.04 else "long"
            ctr[cat] += 1
            ctr[cat + "_hit"] += int(matchscore.get(i, 0) >= 0.30)
            ctr[cat + "_covered"] += int(cover[i] >= 0.50)
        wrong = [i for i, x in enumerate(q) if x[4] >= 0.30 and i not in hits]
        ctr.update(error_type(q[wrong], g))
    return ctr


def main():
    result = {}
    for d in ["original", "repeat", "transfer", "pseudo", "half", "average"]:
        t = unpack(OUT / d / "val-cascade.npz")
        result[d] = summarize(t)
    for file in sorted((OUT / "original").glob("val-matched-*.npz")):
        result[file.stem] = summarize(unpack(file))
    for k, r in result.items():
        print(
            k,
            *[
                r[t]
                for t in [
                    "short",
                    "short_hit",
                    "short_covered",
                    "long",
                    "long_hit",
                    "long_covered",
                    "fragment",
                ]
            ],
        )
    save(OUT / "strata.json", result)


if __name__ == "__main__":
    main()
