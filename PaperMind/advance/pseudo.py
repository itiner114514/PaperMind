"""Two-of-three teacher consensus, anchored to V4. Run only on training + validation."""

import numpy as np

from advance import OUT, data, keys, read, save, sha
from papermind.structure import overlap
from scripts.score_math import match
from stage2.train import truth

TEACHERS = ["mean", "fold0", "fold1"]


def vote(views):
    a, b, c = [np.array(v, float).reshape(-1, 6) for v in views]
    out = []
    for i in np.argsort(-a[:, 4]):
        x = a[i]
        cls = int(x[5])
        if x[4] < (0.32 if cls == 1 else 0.38):
            continue
        votes = [x]
        for other in [b, c]:
            if len(other):
                score = (
                    overlap(x[None, :4], other[:, :4])[0]
                    * (other[:, 5] == cls)
                    * (other[:, 4] >= 0.18)
                )
                j = score.argmax()
                if score[j] >= 0.60:
                    votes.append(other[j])
        if len(votes) < 2:
            continue
        z = np.stack(votes)
        confidence = z[:, 4].mean()
        if confidence < (0.42 if len(votes) == 3 else 0.56):
            continue
        box = np.average(z[:, :4], axis=0, weights=z[:, 4])
        if min(box[2:] - box[:2]) < 0.002:
            continue
        if any(
            y[5] == cls and overlap(box[None, :], np.array(y)[None, :4])[0, 0] > 0.45
            for y in out
        ):
            continue
        out.append([*box, confidence, cls, len(votes)])
    return out


def run(split):
    files = [OUT / f"{tag}-{split}.json" for tag in TEACHERS]
    sources = [read(f)["boxes"] for f in files]
    train = split == "cc"
    ids = [r["id"] for r in data()[1]] if train else keys("val")
    assert all(set(s) == set(ids) for s in sources)
    labels = {k: vote([s[k] for s in sources]) for k in ids}
    stats = {}
    for cls in [1, 2]:
        counts = [sum(v[5] == cls for v in b) for b in labels.values()]
        stats[cls] = {"pages": sum(n > 0 for n in counts), "boxes": sum(counts)}
        if not train:
            for name, table in [("mean", sources[0]), ("consensus", labels)]:
                hits = pred = ref = 0
                for k in ids:
                    g = truth(k)
                    b = np.array(
                        [
                            v[:6]
                            for v in table[k]
                            if v[5] == cls and (name == "consensus" or v[4] >= 0.40)
                        ]
                    ).reshape(-1, 6)
                    hits += len(match(b, g))
                    pred += len(b)
                    ref += int((g[:, 4] == cls).sum())
                stats[cls][name] = {
                    "hits": hits,
                    "pred": pred,
                    "ref": ref,
                    "precision": hits / max(1, pred),
                    "recall": hits / max(1, ref),
                }
    print(split, stats, flush=True)
    save(
        OUT / ("pseudo.json" if train else "pseudo-check.json"),
        {"teacher_hashes": [sha(f) for f in files], "stats": stats, "labels": labels},
    )


if __name__ == "__main__":
    run("val")
    run("cc")
