"""Small-sample CTC adaptation on visually transcribed development lines."""

import itertools
import json
import random

import cv2
import numpy as np
import paddle
from rapidfuzz.distance import Levenshtein

from papermind.document import Document, sha
from papermind.ocr import DICT, RECOG, ROOT, Recognizer, rectify, resize_line

OUT = ROOT / "artifacts/recognition"
CFG = ROOT / "configs/lines.json"


def prepare():
    rows = []
    pages = {
        r["key"]: r
        for r in json.loads((ROOT / "data/layout/manifest.json").read_text())
    }
    for key, item in pages.items():
        doc = Document.read(ROOT / f"data/dev/{key}.document.json")
        if (
            doc.provenance.layer != "annotation"
            or doc.pages[0].original.sha256 != item["hash"]
        ):
            raise ValueError(f"Unexpected source layer or image: {key}")
        for line in doc.pages[0].nodes:
            if line.kind == "text_line":
                rows.append(
                    {
                        "id": line.attributes["reviewId"],
                        "page": key,
                        "quad": [list(p) for p in line.quad],
                        "text": line.text,
                    }
                )
    if rows != json.loads(CFG.read_text()):
        raise ValueError("Line references disagree with source snapshots")
    groups = {}
    last = None
    folder = ROOT / "data/rec"
    folder.mkdir(exist_ok=True, parents=True)
    files = {"train": [], "val": []}
    for r in rows:
        key = r["page"]
        if last != key:
            path = ROOT / f"data/dev/{key}.jpg"
            assert pages[key]["hash"] == sha(path)
            im = cv2.imread(str(path))
            last = key
        r["split"] = pages[key]["split"]
        img = rectify(im, r["quad"])
        name = r["id"] + ".png"
        if not cv2.imwrite(str(folder / name), img):
            raise OSError(name)
        files[r["split"]].append(name + "\t" + r["text"] + "\n")
        x = resize_line(img)
        groups.setdefault(x.shape[-1], []).append((r, x))
    for split, ls in files.items():
        (folder / f"{split}.txt").write_text("".join(ls))
    return groups


def cache(rec):
    cachefile = OUT / "features.npz"
    import hashlib

    key = hashlib.sha256(
        (sha(RECOG) + sha(DICT) + sha(ROOT / "papermind/geometry.py")).encode()
        + CFG.read_bytes()
        + (ROOT / "papermind/ocr.py").read_bytes()
        + (ROOT / "data/layout/manifest.json").read_bytes()
    ).hexdigest()
    if cachefile.exists():
        features = np.load(cachefile)
        if str(features["key"]) == key:
            return [
                (json.loads(str(features["records"]))[i], features[str(i)])
                for i in range(len(features.files) - 2)
            ]
    samples = []
    for group in prepare().values():
        for i in range(0, len(group), 8):
            records, inputs = zip(*group[i : i + 8])
            samples.extend(zip(records, rec.features(inputs).numpy(), strict=True))
    np.savez(
        cachefile,
        key=key,
        records=json.dumps([s[0] for s in samples]),
        **{str(i): x for i, (_, x) in enumerate(samples)},
    )
    print(len(samples), "frozen features", flush=True)
    return samples


def evaluate(rec, val, save=None, out=OUT):
    rows = []
    for r, x in val:
        logits = rec.fc(paddle.to_tensor(x[None]))
        text, conf = rec.decoder(paddle.nn.functional.softmax(logits, axis=-1).numpy())[
            0
        ]
        rows.append(
            {
                "id": r["id"],
                "truth": r["text"],
                "prediction": text,
                "score": float(conf),
                "distance": Levenshtein.distance(text, r["text"]),
            }
        )
    if save:
        (out / save).write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    return {
        "lines": len(rows),
        "accuracy": sum(r["distance"] == 0 for r in rows) / len(rows),
        "cer": sum(r["distance"] for r in rows) / sum(len(r["truth"]) for r in rows),
    }


def train(*, out=OUT, label_file=CFG, sampler=cache, head=None, steps=300, interval=50):
    out.mkdir(exist_ok=True, parents=True)
    paddle.seed(42)
    rng = random.Random(42)
    rec = Recognizer(head)
    samples = sampler(rec)
    val = [s for s in samples if s[0]["split"] == "val"]
    train = [s for s in samples if s[0]["split"] == "train"]
    params = rec.fc.state_dict()
    alphabet = rec.decoder.dict
    active = sorted({0} | {alphabet[ch] for r, _ in train for ch in r["text"]})
    remap = {k: i for i, k in enumerate(active)}
    # Freeze all unused output columns. Aggregate them as one non-target logit
    # using logsumexp so they still participate in the exact CTC normalizer.
    W, B = params["weight"].numpy(), params["bias"].numpy()
    fc = paddle.nn.Linear(W.shape[0], len(active))
    fc.weight.set_value(W[:, active])
    fc.bias.set_value(B[active])
    opt = paddle.optimizer.AdamW(learning_rate=1e-4, parameters=fc.parameters())
    ready = []
    for r, x in train:
        y = [remap[alphabet[ch]] for ch in r["text"]]
        assert len(y) + sum(a == b for a, b in itertools.pairwise(y)) <= len(x), r["id"]
        logits = rec.fc(paddle.to_tensor(x)).numpy()
        logits[:, active] = -np.inf
        frozen = paddle.logsumexp(
            paddle.to_tensor(logits), axis=-1, keepdim=True
        ).numpy()
        ready.append((x, y, frozen))
    print(
        "train", len(train), "validation", len(val), "active", len(active), flush=True
    )
    history = []
    best = None
    loss = None
    for step in range(steps + 1):
        if step % interval == 0:
            W[:, active] = fc.weight.numpy()
            B[active] = fc.bias.numpy()
            rec.fc.weight.set_value(W)
            rec.fc.bias.set_value(B)
            metrics = evaluate(rec, val, "baseline.json" if not step else None, out)
            entry = dict(
                step=step,
                **metrics,
                loss=float(loss.item()) if loss is not None else None,
            )
            print(entry, flush=True)
            history.append(entry)
            if step and (
                best is None
                or (entry["accuracy"], -entry["cer"]) > (best["accuracy"], -best["cer"])
            ):
                best = entry
                paddle.save(rec.fc.state_dict(), str(out / "best.pdparams"))
                evaluate(rec, val, "best.json", out)
            (out / "history.json").write_text(
                json.dumps(
                    {
                        "train": len(train),
                        "val": len(val),
                        "seed": 42,
                        "trainableClasses": len(active),
                        "annotationHash": sha(label_file),
                        "best": best,
                        "steps": history,
                    },
                    indent=2,
                )
            )
        if step == steps:
            break
        batch = rng.sample(ready, 32)
        nt = max(len(x) for x, _, _ in batch)
        nc = max(len(y) for _, y, _ in batch)
        xs = np.zeros((32, nt, W.shape[0]), np.float32)
        labels = np.zeros((32, nc), np.int32)
        rest = np.zeros((32, nt, 1), np.float32)
        for i, (x, y, z) in enumerate(batch):
            xs[i, : len(x)] = x
            labels[i, : len(y)] = y
            rest[i, : len(x)] = z
        scores = paddle.concat(
            [fc(paddle.to_tensor(xs)), paddle.to_tensor(rest)], axis=-1
        )
        loss = paddle.nn.functional.ctc_loss(
            scores.transpose([1, 0, 2]),
            paddle.to_tensor(labels),
            paddle.to_tensor([len(x) for x, _, _ in batch], dtype="int64"),
            paddle.to_tensor([len(y) for _, y, _ in batch], dtype="int64"),
        )
        if not np.isfinite(loss.item()):
            raise ValueError("Non-finite CTC loss")
        loss.backward()
        opt.step()
        opt.clear_grad()


if __name__ == "__main__":
    train()
