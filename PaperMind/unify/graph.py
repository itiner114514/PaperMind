"""Line-to-item graph, including item ends, same-item links and child-to-parent edges."""

from functools import lru_cache

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from crossfit import ink
from crossfit import lines as L
from crossfit.folds import OUT
from papermind.structure import area, intersection
from scripts.math_split import read
from unify import BASE
from unify.labels import boxes


def blank(quads):
    return [{"quad": q, "text": "", "score": 0.0, "visual": [0.0] * 120} for q in quads]


def record(text, w, h, image):
    if not text:
        return None
    p = L.encode(text, w, h)
    b = np.column_stack([p.q, np.ones(len(p.q)), np.zeros(len(p.q))])
    # The same features can be computed without any transcripts on the external source.
    patch = ink.describe(b, image)
    p.x = np.column_stack([p.x, patch]).astype("float32")
    return p


def data(k, source=False):
    if source:
        quads = np.load(BASE / f"lines/{k}.npy")
        text = blank(quads)
        im = cv2.imread(
            str(BASE / f"cc/{k}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        h, w = im.shape[:2]
        return record(text, w, h, ink.raster(im))
    d = read(OUT / f"lines/{k}.json")
    return record(d["lines"], d["width"], d["height"], ink.read(k))


def encode(row, standard=True):
    p = data(row["id"], not row["mask"][1])
    if p is None:
        raise ValueError("no usable lines " + row["id"])
    p.g = boxes(row, "box" if standard else "original")
    p.items = row["items"]
    return p


def label(p):
    y, owner, ptr, delta = L.make_labels(p)
    # Resolve overlaps from nested regions by preferring the smallest containing item.
    q = p.q
    cov = intersection(q, p.g[:, :4]) / area(q)[:, None]
    gt_area = area(p.g[:, :4])
    wh = q[:, 2:] - q[:, :2]
    end = torch.zeros(len(q))
    parent = torch.full((len(q), 2), -1, dtype=torch.long)
    groups = torch.full((len(q),), -1, dtype=torch.long)
    heads = {}
    mapping = {v["id"]: i for i, v in enumerate(p.items)}
    instruction = {e["parent"]: i for i, e in enumerate(p.items) if e["c"] == 1}
    group_ids = {}
    for j in np.argsort(-gt_area, kind="stable"):
        c = int(p.g[j, 4])
        a = np.flatnonzero((cov[:, j] >= 0.5) & (area(q) < 1.9 * gt_area[j]))
        if not len(a):
            continue
        dist = np.abs(q[a, :2] - p.g[j, :2])
        start = int(a[(dist[:, 0] + 1.65 * dist[:, 1]).argmin()])
        heads[j] = start
        owner[a, c] = int(j)
        best = a[np.abs(q[a] - p.g[j, :4]).argmin(0)]
        ptr[a, c] = torch.tensor(best)
        offset = (p.g[j, :4] - q[best, np.arange(4)]) / wh[best, 1].clip(0.003)
        delta[a, c] = torch.tensor(
            np.arcsinh(offset).clip(-2.6, 2.6), dtype=torch.float32
        )
        if c == 0:
            end[int(a[(q[a, 3] + 0.01 * q[a, 2]).argmax()])] = 1
            v = p.items[j]
            gid = v["parent"] if "kind" in v else v["id"]
            groups[a] = group_ids.setdefault(gid, len(group_ids))
    for i in range(len(q)):
        for c, col in [(0, 0), (2, 1)]:
            j = int(owner[i, c])
            if j < 0:
                continue
            parent_id = p.items[j]["parent"]
            j2 = instruction.get(parent_id) if c == 0 else mapping.get(parent_id)
            parent[i, col] = heads.get(j2, -1)
    return y, owner, ptr, delta, end, parent, groups


class Graph(L.Pointer):
    def __init__(self, dim):
        super().__init__(dim)
        self.last = nn.Linear(64, 1)
        self.parent = nn.Sequential(nn.GELU(), nn.Linear(32, 3))

    def forward(self, x, q, mask):
        b, n, _ = x.shape
        z = self.inp(((x - self.mean) / self.std).clamp(-5, 5))
        u = (
            self.local(L.pairwise(q))
            + self.left(z)[:, :, None]
            + self.right(z)[:, None]
        )
        att = (
            self.attn(F.gelu(u))
            .permute(0, 3, 1, 2)
            .masked_fill(mask[:, None, None, :], -1e4)
        )
        value = self.val(z).view(b, n, 4, 16).transpose(1, 2)
        message = (att.softmax(-1) @ value).transpose(1, 2).reshape(b, n, 64)
        z = self.global_net(self.norm(z + message), src_key_padding_mask=mask)
        out = self.output(z).reshape(b, n, 3, 6)
        f = u + self.query(z)[:, :, None] + self.key(z)[:, None]
        edge = self.edges(f).reshape(b, n, n, 3, 5).permute(0, 1, 3, 4, 2)
        relation = self.parent(f).permute(0, 1, 3, 2)
        return (
            out[..., :2],
            out[..., 2:],
            edge.masked_fill(mask[:, None, None, None, :], -1e4),
            self.last(z).squeeze(-1),
            relation.masked_fill(mask[:, None, None, :], -1e4),
        )


def objective(output, t, mask, partial):
    nc = 1 if partial else 3
    values = tuple(a[:, :, :nc] for a in output[:3])
    targets = [a[:, :, :nc] for a in t[:4]]
    base = L.loss_fn(values, targets, mask)
    last, rel = output[3:]
    end, parents, groups = t[4:]
    stop = F.binary_cross_entropy_with_logits(
        last[~mask], end[~mask], pos_weight=last.new_tensor(3.0)
    )
    # Includes cross-column continuation fragments sharing the same source/question key.
    links = (groups[:, :, None] == groups[:, None, :]) & (groups[:, :, None] >= 0)
    valid = (groups[:, :, None] >= 0) & ~mask[:, None, :]
    affinity = F.binary_cross_entropy_with_logits(
        rel[:, :, 2][valid],
        links.float()[valid],
        reduction="sum",
        pos_weight=last.new_tensor(2.5),
    ) / valid.sum().clamp_min(1)
    up = last.sum() * 0
    if not partial:
        take = parents >= 0
        if take.any():
            up = F.cross_entropy(rel[:, :, :2][take], parents[take])
    return base + 0.22 * stop + 0.2 * affinity + 0.1 * up


def collate(pages):
    x, q, pad = L.batch(pages)
    targets = [
        pad_sequence(
            list(v), batch_first=True, padding_value=-1 if j in (1, 5, 6) else 0
        )
        for j, v in enumerate(zip(*(p.targets for p in pages), strict=True))
    ]
    return x, q, pad, targets


@torch.inference_mode()
def predict(net, p):
    if p is None:
        return np.empty((0, 6)), None
    x, q, pad = L.batch([p])
    score, offset, edge, end, up = net(x, q, pad)
    out = L.decode(q[0], score[0], offset[0], edge[0])
    return out, {
        "start": score[0, :, :, 1].sigmoid().numpy(),
        "end": end[0].sigmoid().numpy(),
        "member": score[0, :, :, 0].sigmoid().numpy(),
        "parents": up[0, :, :2].softmax(-1).numpy(),
        "link": up[0, :, 2].sigmoid().numpy(),
    }


@lru_cache
def load(tag):
    state = torch.load(BASE / tag / "best.pt", map_location="cpu", weights_only=True)
    net = Graph(len(state["mean"]))
    net.load_state_dict(state)
    return net.eval()
