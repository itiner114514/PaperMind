"""Prediction-only features for a question/element graph. No benchmark or label reads."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from papermind.structure import (
    area,
    classify,
    intersection,
    lexical,
    line_boxes,
    overlap,
)
from stage2.refine import encode, pixels

NEIGHBORS = 12


@dataclass
class Graph:
    proposals: np.ndarray
    elements: np.ndarray
    edges: np.ndarray
    x: torch.Tensor
    z: torch.Tensor
    original: int


def view(raw, lines, w, h, structure):
    # Original label order: question, instruction, response slot, figure.
    b = raw[raw[:, 5] < 3].copy()
    boxes = pixels(b[b[:, 4] >= 0.25], w, h)
    roles, _ = classify(structure, lines, boxes, w, h)
    q = line_boxes(lines, w, h)
    words = np.array([lexical(l["text"])[:47] for l in lines]).reshape(-1, 47)
    score = np.array([l["score"] for l in lines])
    # Add unanchored text proposals. They can be scored independently of YOLO.
    extras = []
    for kind in [0, 1]:
        mask = (roles[:, kind] > 0.27) & (score > 0.50) & ((q[:, 2] - q[:, 0]) > 0.025)
        if not mask.any():
            continue
        rect = q[mask].copy()
        size = rect[:, 2:] - rect[:, :2]
        margin = np.minimum(size * 0.07, 0.006)
        rect = (rect + np.c_[-margin, margin]).clip(0, 1)
        p = roles[mask, kind] * score[mask]
        near = b[b[:, 5] == kind]
        ok = (overlap(rect, near[:, :4]) * (near[None, :, 4] > 0.08)).max(
            1, initial=0
        ) < 0.6
        extras.append(np.c_[rect[ok], p[ok] * 0.20, np.full(ok.sum(), kind)])
    nodes = np.concatenate([b, *extras])
    if len(nodes) == 0:
        return None
    # One element for each OCR line and sufficiently supported slot or figure.
    # Source indices 0,1,2 correspond to printed/handwritten lines, slots, figures.
    detected = raw[(raw[:, 5] >= 2) & (raw[:, 4] >= 0.07)]
    elems = np.vstack(
        [np.c_[q, score, np.zeros(len(q))], np.c_[detected[:, :5], detected[:, 5] - 1]]
    )
    semantic = np.c_[roles, words[:, :14], words[:, 14:31]]
    semantic = np.vstack([semantic, np.zeros((len(detected), semantic.shape[1]))])
    # Sentinel for padding and pages without recognized lines.
    elems = np.vstack([elems, [0.0, 0.0, 0.001, 0.001, 0.0, 3.0]])
    semantic = np.vstack([semantic, np.zeros(semantic.shape[1])])
    n = len(nodes)
    a = nodes[:, :4]
    e = elems[:, :4]
    wh = (a[:, 2:] - a[:, :2]).clip(0.001)
    sizes = (e[:, 2:] - e[:, :2]).clip(0.001)
    delta = (e[None, :, :] - a[:, None, :]) / np.tile(wh, 2)[:, None, :]
    dx = delta[:, :, 0] + delta[:, :, 2]
    dy = delta[:, :, 1] + delta[:, :, 3]
    cov = intersection(a, e) / area(e)[None, :]
    iou = overlap(a, e)
    # Keep the closest lines and attached elements, including those just outside the box.
    rank = np.hypot(dx, dy) - cov - 0.25 * elems[None, :, 4]
    rank[:, -1] = 1e6
    nearest = np.argsort(rank, axis=1)[:, : min(NEIGHBORS, len(e) - 1)]
    idx = np.pad(
        nearest, ((0, 0), (0, NEIGHBORS - nearest.shape[1])), constant_values=len(e) - 1
    )
    sel = np.arange(n)[:, None], idx
    k = elems[idx, 5].astype(int)
    z = np.concatenate(
        [
            delta[sel],
            np.log(sizes[idx] / wh[:, None, :]),
            cov[sel][:, :, None],
            iou[sel][:, :, None],
            elems[idx, 4:5],
            np.eye(4)[k],
            semantic[idx],
            np.broadcast_to(
                np.eye(3)[nodes[:, 5].astype(int)][:, None, :], (n, NEIGHBORS, 3)
            ),
        ],
        -1,
    )
    z = np.clip(z, -5, 5)
    z[k == 3] = 0
    # Aggregate boundary evidence before pooling neighbors. The same region can be
    # related to an answer but exclude its pixels in the annotation convention.
    x = encode(nodes, lines, w, h).numpy()
    channels = [x, np.arange(n) >= len(b)]
    for kind in (0, 1, 2):
        mask = elems[:, 5] == kind
        weights = elems[None, :, 4] * mask
        inside = weights * cov
        channels.extend(
            [
                inside.sum(1),
                inside.max(1),
                (weights * iou).max(1),
                (weights * ((cov > 0.05) & (cov < 0.8))).sum(1),
            ]
        )
    if len(q):
        support = cov[:, : len(q)]
        rolesum = support @ roles
        channels.extend([rolesum, rolesum / support.sum(1, keepdims=True).clip(0.1)])
    else:
        channels.append(np.zeros((n, 8)))
    return Graph(
        nodes,
        elems,
        idx,
        torch.FloatTensor(np.column_stack(channels)),
        torch.FloatTensor(z),
        len(b),
    )


class RelationNet(nn.Module):
    """A local edge network and a page-level contextual classifier/regressor."""

    def __init__(self, dim, pdim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.anchor = nn.Sequential(
            nn.Linear(dim, 80),
            nn.LayerNorm(80),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(80, 48),
        )
        self.pair = nn.Sequential(
            nn.Linear(pdim + 16, 48),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(48, 32),
            nn.GELU(),
        )
        self.edge_head = nn.Linear(32, 2)
        self.fusion = nn.Sequential(
            nn.Linear(48 + 64 + 4, 64), nn.LayerNorm(64), nn.GELU()
        )
        layer = nn.TransformerEncoderLayer(
            64,
            4,
            128,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.page = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 6)
        )

    def forward(self, x, z, mask):
        emb = self.anchor(((x - self.mean) / self.std).clamp(-5, 5))
        query = emb[:, :, None, :16].expand(-1, -1, z.size(2), -1)
        e = self.pair(torch.cat([query, z], -1))
        edge = self.edge_head(e)
        valid = z.abs().sum(-1, keepdim=True) > 0
        prob = edge.sigmoid() * valid
        pooled = [emb]
        for chan in prob.split(1, -1):
            pooled.extend(
                [
                    (e * chan).sum(2) / chan.sum(2).clamp(min=0.5),
                    chan.sum(2),
                    chan.amax(2),
                ]
            )
        hidden = self.fusion(torch.cat(pooled, -1))
        out = self.head(self.page(hidden, src_key_padding_mask=mask))
        return out[:, :, :2], 0.45 * torch.tanh(out[:, :, 2:]), edge


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = RelationNet(len(data["mean"]), data["pair.0.weight"].shape[1] - 16)
    model.load_state_dict(data)
    return model.eval()


@torch.inference_mode()
def predict(models, graph):
    x, z = graph.x[None], graph.z[None]
    mask = torch.zeros(1, len(graph.x), dtype=torch.bool)
    outputs = [m(x, z, mask) for m in models]
    return tuple(
        torch.stack([a[0] if i == 1 else a[0].sigmoid() for a in batch]).mean(0).numpy()
        for i, batch in enumerate(zip(*outputs, strict=True))
    )
