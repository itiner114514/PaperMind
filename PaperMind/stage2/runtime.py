"""Shared online and cached inference. Model and config loading only, no label access."""

import numpy as np

from papermind.structure import KINDS, load_net, reconstruct
from stage2.refine import adjust, encode, load, pixels, predict, vote


def networks(root, config):
    return [load(root / p) for p in config["networks"]]


def structure(root):
    return load_net(root.parent / "comparison/full/structure.pt")


def analyze(nets, b, lines, w, h):
    if len(b) == 0 or not nets:
        return b, None, None
    return b, *predict(nets, encode(b, lines, w, h))


def rerank(record, config):
    b, q, d = record
    if q is None:
        return b.copy()
    opts = config["correction"]
    beta = np.array(opts["offset"])[b[:, 5].astype(int), None]
    alpha = np.array(opts["mix"])[b[:, 5].astype(int)]
    return adjust(b, q, d, alpha, beta, opts["decay"])


def assemble(key, views, lines, w, h, net, config):
    raw = pixels(vote([rerank(views[view], config) for view in config["views"]]), w, h)
    display = [b for b in raw if b[4] >= config["threshold"]]
    nodes, edges = reconstruct(key, lines, display, w, h, net, config["settings"])
    for node in nodes:
        if node.kind in KINDS and node.producer == "layout":
            node.producer = "stage2" if config["networks"] else "layout"
    return raw, nodes, edges
