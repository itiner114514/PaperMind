"""Line roles and same-region links. This module has no annotation dependencies."""

import re
import unicodedata

import numpy as np
import torch
from torch import nn

from .document import Edge, Node, rectangle
from .fusion import associate, coverage

KINDS = ("question", "instruction", "response_slot")
VISUAL = 120
SUPPORT = 9


def intersection(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    return (hi - lo).clip(min=0).prod(-1)


def area(a):
    return (a[:, 2:] - a[:, :2]).prod(-1).clip(min=1e-10)


def overlap(a, b):
    z = intersection(a, b)
    return z / (area(a)[:, None] + area(b)[None, :] - z).clip(min=1e-10)


def lexical(text):
    """Fixed character features, without label frequencies or external vocabulary."""
    t = re.sub(r"\s", "", unicodedata.normalize("NFKC", text))
    n = max(1, len(t))
    starts = [
        r"^\d{1,2}[.、)]",
        r"^\(\d{1,2}\)",
        r"^[一二三四五六七八九十]+[.、]",
        r"^[A-D][.、)]?",
        r"^[=+×÷-]",
        r"^第",
        r"^[一-龥]",
        r"^\d",
    ]
    features = [len(t) / 25, *[float(bool(re.search(p, t))) for p in starts]]
    features.extend(
        len(re.findall(p, t)) / n
        for p in [r"[一-龥]", r"\d", r"[A-Za-z]", r"[×÷=+%<>-]", r"[().,、。!?]"]
    )
    features.extend(
        float(c in t)
        for c in [
            "分",
            "题",
            "每",
            "请",
            "计算",
            "选择",
            "填",
            "判断",
            "下面",
            "正确",
            "直接",
            "画",
            "写",
            "下列",
            "列式",
            "是多少",
            "多少",
            "?",
            "。",
            "(",
            ")",
            "=",
            ":",
            "√",
            "×",
            "答",
            "解",
        ]
    )
    features.extend(float(t.endswith(c)) for c in "。?):,=")
    # Character histogram also represents words not explicitly anticipated above.
    hist = np.zeros(48, dtype=np.float32)
    for c in t:
        hist[ord(c) % len(hist)] += 1
    return np.r_[features, hist / np.sqrt(n)]


def line_boxes(lines, w, h):
    q = np.asarray([l["quad"] for l in lines], float).reshape(-1, 4, 2)
    return np.c_[q.min(1), q.max(1)] / [w, h, w, h]


def features(lines, boxes, w, h):
    """Each line attends to at most 12 nearby lines, including across columns."""
    a = line_boxes(lines, w, h)
    n = len(a)
    wh = a[:, 2:] - a[:, :2]
    x, y = (a[:, :2] + wh / 2).T
    width, height = wh.T
    med = max(np.median(height), 0.002)
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    left = a[None, :, 0] - a[:, None, 0]
    gap_x = abs(dx) - (width[:, None] + width[None, :]) / 2
    gap_y = abs(dy) - (height[:, None] + height[None, :]) / 2
    dist = np.maximum(0, gap_x) * 1.3 + abs(dy) + 0.1 * abs(left) + np.eye(n) * 1e3
    src = np.repeat(np.arange(n), min(12, n - 1))
    dst = dist.argsort(1)[:, : min(12, n - 1)].ravel()
    context = []
    for mask in [
        (dy > med * 0.5) & (gap_x < 0),
        (dy < -med * 0.5) & (gap_x < 0),
        (dx > 0) & (abs(dy) < med * 0.65),
        (dx < 0) & (abs(dy) < med * 0.65),
    ]:
        near = np.where(mask, dist, 5).argmin(1)
        ok = mask[np.arange(n), near]
        context.extend(
            [
                np.where(ok, dist[np.arange(n), near] / med, 10).clip(0, 10),
                np.where(ok, left[np.arange(n), near], 0),
            ]
        )
    geom = np.c_[
        a,
        x,
        y,
        width,
        height,
        width / height.clip(0.001) * 0.04,
        height / med,
        np.array(context).T,
    ]
    priors = np.zeros((n, 3, 3))
    top = np.full(n, -1)
    if len(boxes):
        b = np.asarray(boxes, float)
        bb = b[:, :4] / [w, h, w, h]
        cov = intersection(a, bb) / area(a)[:, None]
        strength = cov * b[None, :, 4]
        top = strength.argmax(1)
        top[strength.max(1) < 0.12] = -1
        for c in range(3):
            selected = b[:, 5] == c
            if selected.any():
                priors[:, c] = np.stack(
                    [f[:, selected].max(1) for f in (strength, cov, overlap(a, bb))], 1
                )
    node = np.c_[
        [l["visual"] for l in lines],
        geom,
        [l["score"] for l in lines],
        [lexical(l["text"]) for l in lines],
        priors.reshape(n, -1),
    ]
    idx = (src, dst)
    scale = (height[src] + height[dst]).clip(0.003) / 2
    relations = np.stack(
        [
            dx[idx],
            dy[idx],
            left[idx],
            gap_x[idx],
            gap_y[idx],
            dx[idx] / scale,
            dy[idx] / scale,
            left[idx] / scale,
            gap_x[idx] / scale,
            gap_y[idx] / scale,
            (a[dst, 2] - a[src, 2]) / scale,
            abs(dy[idx]) / scale,
            abs(left[idx]) / scale,
            width[src] / width[dst].clip(0.002),
            height[src] / height[dst].clip(0.002),
            np.maximum(0, -gap_x[idx]) / np.minimum(width[src], width[dst]).clip(0.002),
            (top[src] == top[dst]) & (top[src] >= 0),
        ],
        1,
    ).clip(-10, 10)
    return (
        torch.FloatTensor(node),
        torch.LongTensor(np.array(idx)),
        torch.FloatTensor(relations),
    )


class StructureNet(nn.Module):
    """Visual, textual and geometric encoders with a shared edge classification head."""

    def __init__(self, nfeat, pfeat):
        super().__init__()
        self.register_buffer("mean", torch.zeros(nfeat))
        self.register_buffer("std", torch.ones(nfeat))
        self.register_buffer("pm", torch.zeros(pfeat))
        self.register_buffer("ps", torch.ones(pfeat))
        self.visual = nn.Sequential(
            nn.Linear(VISUAL, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.25)
        )
        self.textgeom = nn.Sequential(
            nn.Linear(nfeat - VISUAL - SUPPORT, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.hidden = nn.Sequential(
            nn.Linear(96 + SUPPORT, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.15)
        )
        self.role = nn.Linear(64, 4)
        self.pair = nn.Sequential(
            nn.Linear(128 + pfeat, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x, ij, p):
        x = ((x - self.mean) / self.std).clamp(-5, 5)
        p = ((p - self.pm) / self.ps).clamp(-5, 5)
        # Drop the entire detector channel on random lines to simulate missing boxes.
        det = x[:, -SUPPORT:]
        if self.training:
            keep = torch.rand(len(x), 1) > 0.45
            det = det * keep
            p[:, -1] *= keep[ij[0], 0] & keep[ij[1], 0]
        z = self.hidden(
            torch.cat(
                [self.visual(x[:, :VISUAL]), self.textgeom(x[:, VISUAL:-SUPPORT]), det],
                1,
            )
        )
        i, j = ij
        return self.role(z), self.pair(torch.cat([z[i], z[j], p], 1)).squeeze(1)


def load_net(path):
    pack = torch.load(path, map_location="cpu", weights_only=True)
    net = StructureNet(*pack["dims"])
    net.load_state_dict(pack["state"])
    return net.eval()


@torch.inference_mode()
def classify(net, lines, boxes, w, h):
    if not lines:
        return np.empty((0, 4)), np.empty((0, 0))
    x, ij, p = features(lines, boxes, w, h)
    logits, e = net(x, ij, p)
    graph = np.zeros((len(x), len(x)))
    graph[tuple(ij.numpy())] = e.sigmoid().numpy()
    return logits.softmax(1).numpy(), np.maximum(graph, graph.T)


def components(prob, graph, threshold):
    """Only join compatible line roles. Keep links local to avoid transitive page-wide merges."""
    roles = prob.argmax(1)
    parents = list(range(len(prob)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, j in zip(*np.where(np.triu(graph, 1) >= threshold)):
        if roles[i] == roles[j] and roles[i] < 2:
            parents[root(j)] = root(i)
    groups = {}
    for i, c in enumerate(roles):
        if c < 2:
            groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def proposals(lines, boxes, w, h, prob, graph, role_min=0.58, link_min=0.62):
    """Generate missed printed regions from line components. Leave handwriting to YOLO."""
    raw = np.array(boxes, float).reshape(-1, 6)
    a = line_boxes(lines, w, h) * [w, h, w, h]
    out = []
    for indices in components(prob, graph, link_min):
        c = int(prob[indices[0]].argmax())
        score = float(prob[indices, c].mean())
        if score < role_min or not any(
            lines[i]["text"] and lines[i]["score"] >= 0.55 for i in indices
        ):
            continue
        region = np.r_[a[indices, :2].min(0), a[indices, 2:].max(0)]
        if len(raw):
            mask = raw[:, 5] == c
            cov = intersection(a[indices], raw[mask, :4]) / area(a[indices])[:, None]
            if mask.any() and (
                cov.mean(0).max() > 0.65
                or overlap(region[None], raw[mask, :4]).max() > 0.45
            ):
                continue
        out.append([*map(float, region), 0.38 * score, c])
    return out


def make_nodes(prefix, lines, boxes, extra=()):
    nodes = []
    for i, b in enumerate([*boxes, *extra]):
        nodes.append(
            Node.from_quad(
                nodeId=f"{prefix}-r{i:03}",
                quad=rectangle(b[:4]),
                kind=KINDS[int(b[5])],
                confidence=b[4],
                producer="layout" if i < len(boxes) else "structure-v3",
            )
        )
    for i, l in enumerate(lines):
        nodes.append(
            Node.from_quad(
                nodeId=f"{prefix}-l{i:03}",
                kind="text_line",
                producer="lineDetection+recognition",
                quad=l["quad"],
                text=l["text"],
                confidence=l["score"],
            )
        )
    return nodes


def bind(nodes, prob, graph, bind_min=0.46):
    """Combine overlap and learned membership. Preserve alternatives and abstain on uncertainty."""
    regions = [n for n in nodes if n.kind in KINDS]
    lines = [n for n in nodes if n.kind == "text_line"]
    edges = []
    if not regions:
        return associate(nodes)
    classes = np.array([KINDS.index(r.kind) for r in regions])
    cov = np.array([[coverage(l, r) for r in regions] for l in lines]).reshape(
        len(lines), -1 if lines else len(regions)
    )
    support = (
        (graph * (graph >= 0.55))
        @ cov
        / np.maximum(1, (graph * (graph >= 0.55)).sum(1, keepdims=True))
    )
    for i, l in enumerate(lines):
        role = prob[i]
        l.attributes["roleProbabilities"] = dict(zip((*KINDS, "other"), role.tolist()))
        scores = 0.50 * cov[i] + 0.37 * role[classes] + 0.13 * support[i]
        scores[classes == 2] += 0.08 * cov[i, classes == 2]
        scores[cov[i] < 0.25] = -1
        order = np.argsort(-scores)
        selected = None
        j = order[0]
        if scores[j] < 0:
            l.status = "unassigned"
        elif (
            cov[i, j] < 0.45
            or scores[j] < bind_min
            or role[3] > 0.65
            or (
                len(order) > 1
                and scores[j] - scores[order[1]] < 0.035
                and classes[j] != classes[order[1]]
            )
        ):
            l.status = "review"
        else:
            selected = j
            if classes[j] == 2:
                l.status = "unprocessed"
            elif not l.text or (l.confidence or 0) < 0.70:
                l.status = "review"
            else:
                l.status = "accepted"
            if l.status == "accepted" and (
                any(v in l.text.strip() for v in ("$", chr(92), "=×", "÷比", "^"))
                or l.text.strip().startswith(("×", "÷", "="))
            ):
                l.status = "review"
                l.attributes["reviewReason"] = "possible_formula"
        for k in order:
            if scores[k] < 0:
                break
            edges.append(
                Edge(
                    source=l.nodeId,
                    target=regions[k].nodeId,
                    kind="belongsTo",
                    producer="structure-v3",
                    confidence=float(min(1, scores[k])),
                    status="selected" if k == selected else "candidate",
                    attributes={
                        "coverage": float(cov[i, k]),
                        "context": float(support[i, k]),
                    },
                )
            )
    return edges


def reconstruct(prefix, lines, boxes, w, h, net=None, settings=None, outputs=None):
    if net is None and outputs is None:
        nodes = make_nodes(prefix, lines, boxes)
        return nodes, associate(nodes)
    prob, graph = classify(net, lines, boxes, w, h) if outputs is None else outputs
    options = dict(settings or {})
    bind_min = options.pop("bind_min", 0.46)
    extra = proposals(lines, boxes, w, h, prob, graph, **options)
    nodes = make_nodes(prefix, lines, boxes, extra)
    return nodes, bind(nodes, prob, graph, bind_min)
