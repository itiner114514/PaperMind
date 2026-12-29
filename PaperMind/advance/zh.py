"""Frozen 4-layer Chinese BERT. Segmentation local to OCR, no internet at inference."""

import functools
import json
import re
import sys
import time
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F

from advance import OUT, keys, sha
from crossfit.sources import ocr

DIR = OUT / "zh"
MODEL = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
VOCAB = "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"


@functools.lru_cache
def weights():
    path = DIR / "model.safetensors"
    assert sha(path) == MODEL
    blob = bytearray(path.read_bytes())
    end = 8 + int.from_bytes(blob[:8], "little")
    meta = json.loads(blob[8:end])
    out = {}
    for k, r in meta.items():
        if k == "__metadata__" or k.endswith("position_ids"):
            continue
        start, stop = r["data_offsets"]
        assert r["dtype"] == "F32"
        out[k] = torch.frombuffer(
            blob, dtype=torch.float32, offset=end + start, count=(stop - start) // 4
        ).view(*r["shape"])
    return out


@functools.lru_cache
def vocabulary():
    assert sha(DIR / "vocab.txt") == VOCAB
    return {s: i for i, s in enumerate((DIR / "vocab.txt").read_text().splitlines())}


def ids(s):
    d = vocabulary()
    result = []
    for word in re.findall(
        r"[a-z0-9]+|[^\s]", unicodedata.normalize("NFKC", s).lower()
    ):
        if word in d:
            result.append(d[word])
        else:
            parts = []
            for _ in range(min(len(word), 64)):
                if not word:
                    break
                for j in range(len(word), 0, -1):
                    key = ("##" if parts else "") + word[:j]
                    if key in d:
                        parts.append(d[key])
                        word = word[j:]
                        break
                else:
                    break
            result.extend([d["[UNK]"]] if word else parts)
        if len(result) >= 62:
            break
    return [d["[CLS]"], *result[:62], d["[SEP]"]]


@torch.no_grad()
def encode(batch):
    if not batch:
        return np.empty((0, 512), dtype="float32")
    w = weights()
    output = np.empty((len(batch), 512), dtype=np.float32)
    seqs = [ids(t) for t in batch]
    order = sorted(range(len(batch)), key=lambda i: len(seqs[i]))
    for j in range(0, len(order), 96):
        rows = order[j : j + 96]
        n = len(seqs[rows[-1]])
        x = torch.tensor([seqs[i] + [0] * (n - len(seqs[i])) for i in rows])
        mask = (x != 0)[:, None, None, :]

        def norm(y, name):
            return F.layer_norm(
                y, (512,), w[name + ".weight"], w[name + ".bias"], 1e-12
            )

        def lin(y, name):
            return F.linear(y, w[name + ".weight"], w[name + ".bias"])

        h = norm(
            w["embeddings.word_embeddings.weight"][x]
            + w["embeddings.position_embeddings.weight"][:n]
            + w["embeddings.token_type_embeddings.weight"][0],
            "embeddings.LayerNorm",
        )
        for k in range(4):
            p = f"encoder.layer.{k}."
            q, key, v = [
                lin(h, p + "attention.self." + a)
                .view(len(rows), n, 8, 64)
                .transpose(1, 2)
                for a in ("query", "key", "value")
            ]
            out = (
                F.scaled_dot_product_attention(q, key, v, attn_mask=mask)
                .transpose(1, 2)
                .reshape(len(rows), n, 512)
            )
            h = norm(
                h + lin(out, p + "attention.output.dense"),
                p + "attention.output.LayerNorm",
            )
            h = norm(
                h + lin(F.gelu(lin(h, p + "intermediate.dense")), p + "output.dense"),
                p + "output.LayerNorm",
            )
        output[rows] = F.normalize(h[:, 0]).numpy()
    assert np.isfinite(output).all()
    return output


def fill(split):
    if split == "test":
        from advance.final import check

        check()
    dst = OUT / "emb"
    dst.mkdir(exist_ok=True)
    pool = {
        k: [l["text"] for l in ocr(k)[0]]
        for k in keys(split)
        if not (dst / f"{k}.npy").exists()
    }
    if not pool:
        return
    unique = list(dict.fromkeys(t for a in pool.values() for t in a))
    start = time.monotonic()
    reps = encode(unique)
    print(
        split, len(unique), reps.shape, round(time.monotonic() - start, 1), flush=True
    )
    data = dict(zip(unique, reps))
    for k, strings in pool.items():
        np.save(
            dst / f"{k}.npy",
            np.array([data[s] for s in strings], dtype="float32").reshape(-1, 512),
        )


if __name__ == "__main__":
    torch.set_num_threads(3)
    for s in sys.argv[1:]:
        fill(s)
