import numpy as np
import torch
from ultralytics.utils.instance import Instances

from generalize.augment import PageAugment, knots, warp
from generalize.elements import RelationNet, predict, view
from generalize.learn import corrected, labels


def test_warp_maps_edges_and_preserves_order():
    x = np.linspace(0, 1, 3)
    im = np.zeros((100, 100, 3), dtype="uint8")
    im[25:75, 25:75] = 255
    coords = np.array([[0.25, 0.25, 0.75, 0.75]])
    out, boxes = warp(im, coords, (x, np.array([0, 0.6, 1])), (x, x))
    assert np.allclose(boxes, [[0.30, 0.25, 0.80, 0.75]])
    yy, xx = np.where(out[:, :, 0] > 127)
    assert (xx.min(), yy.min(), xx.max() + 1, yy.max() + 1) == (30, 25, 80, 75)
    _, mapped = knots(np.random.default_rng(2), 8, 0.3)
    assert np.all(np.diff(mapped) > 0) and mapped[-1] == 1


def test_train_transform_keeps_cached_pixels_and_alignment():
    im = np.full((48, 48, 3), 190, dtype=np.uint8)
    before = im.copy()
    t = PageAugment(261)
    for _ in range(24):
        inst = Instances(
            np.array([[0.5, 0.5, 0.2, 0.3]], dtype=np.float32),
            bbox_format="xywh",
            normalized=True,
        )
        t({"img": im, "instances": inst})
        assert inst.normalized and (inst.bboxes > 0).all() and (inst.bboxes <= 1).all()
    assert np.array_equal(im, before)
    assert (t.counts > 0).all()


def regions():
    b = np.array(
        [
            [0.1, 0.1, 0.5, 0.25, 0.61, 0],
            [0.15, 0.17, 0.24, 0.20, 0.65, 2],
            [0.25, 0.28, 0.35, 0.32, 0.7, 3],
            [0.61, 0.1, 0.76, 0.3, 0.65, 0],
        ]
    )
    items = [
        {
            "element_id": name,
            "parent_id": parent,
            "element_type": typ,
            "bbox": (box[:4] * 1000).tolist(),
        }
        for box, (name, parent, typ) in zip(
            b,
            [
                ("Q", "S", "Question"),
                ("A", "Q", "ResponseSlot"),
                ("F", "Q", "Figure"),
                ("R", "S", "Question"),
            ],
            strict=True,
        )
    ]
    return b, items


def test_external_figure_belongs_to_question_without_expanding_it():
    b, items = regions()
    graph = view(b, [], 100, 100, None)
    target, edges, gt = labels(graph, items)
    idx = np.flatnonzero(graph.edges[0] == 1)[0]
    slot = np.flatnonzero(graph.edges[0] == 0)[0]
    assert edges[0, idx].tolist() == [1.0, 0.0]
    assert edges[0, slot].tolist() == [1.0, 1.0]
    assert edges[1].max() == -1
    assert len(gt) == 3 and len(graph.proposals) == 3 and len(target) == 3
    assert gt[:, 4].max() == 2


def test_prediction_is_separate_from_supervision():
    b, items = regions()
    graph = view(b, [], 100, 100, None)
    before = graph.x.clone()
    items[2]["parent_id"] = "R"
    labels(graph, items)
    assert torch.equal(graph.x, before)
    net = RelationNet(len(before[0]), graph.z.shape[-1]).eval()
    q, d, r = predict([net], graph)
    assert r.shape == (3, 12, 2)
    assert np.isfinite(corrected(graph.proposals, q, d)).all()
    assert view(np.empty((0, 6)), [], 100, 100, None) is None
