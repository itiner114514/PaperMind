import numpy as np
import pytest
import torch

from crossfit.dense import GridNet, loss, target, transform
from crossfit.folds import divide
from crossfit.lines import Page as LinePage
from crossfit.lines import Pointer, batch, make_labels, predict, remap
from crossfit.rank import correct, merge
from crossfit.runtime import Page, required


def test_duplicate_group_rejected_and_case_control_sets_disjoint():
    rows = [
        {"key": str(i), "split": "full", "group": i, "counts": {}} for i in range(12)
    ]
    parts = divide(rows)
    assert sorted(k for p in parts for k in p) == sorted(str(i) for i in range(12))
    assert all(len(p) == 4 for p in parts)
    rows[1]["group"] = 0
    with pytest.raises(ValueError):
        divide(rows)


def test_two_lines_support_different_edges_and_targets_do_not_change_predictions():
    q = np.array([[0.1, 0.1, 0.6, 0.15], [0.1, 0.17, 0.8, 0.20]])
    p = LinePage(np.zeros((2, 145), "f"), q, np.array([[0.1, 0.1, 0.8, 0.20, 0]]))
    net = Pointer(145).eval()
    orig = predict(net, [p])[0]
    y, _own, ptr, _d = make_labels(p)
    assert ptr[0, 0].tolist() == [0, 0, 1, 1]
    assert y[:, 0, 0].sum() == 2 and y[:, 0, 1].sum() == 1
    a = remap(p, 1, 0.4, 0, 0.5)
    assert np.allclose(a.g[0, :4], [0.1, 0.54, 0.8, 0.58])
    p.g[:, 4] = 2
    assert np.allclose(orig, predict(net, [p])[0])
    assert batch([p, a])[-1].sum() == 0


def test_grid_supports_nested_classes_and_backprop():
    m = GridNet()
    gt = np.array([[1.0, 2.0, 7.0, 6.0, 0], [3.0, 3.0, 5.0, 5.0, 2]])
    t = target(gt)
    assert (t[0, :, :, 0] * t[2, :, :, 0]).max() > 0
    a = torch.zeros(1, 3, 80, 80, 6, requires_grad=True)
    out = loss(m, a, t[None])
    out.backward()
    assert torch.isfinite(out) and torch.isfinite(a.grad).all()
    scale, offset = transform(640, 1280)
    assert np.allclose(np.array([0, 0, 1, 1]) * scale + offset, [20, 0, 60, 80])


def test_origin_and_inputs_independent_of_unrequested_sources():
    a = np.array(
        [
            [0.1, 0.1, 0.6, 0.15, 0.9, 0],
            [0.1, 0.3, 0.5, 0.4, 0.8, 1],
            [0.2, 0.5, 0.3, 0.7, 0.6, 2],
        ]
    )
    spec = {"branches": ["pointer", "grid", "grid"], "threshold": [0.25] * 3}
    assert required(spec["branches"]) == ["grid", "pointer"]
    p = Page({"pointer": a, "grid": a}, [], 100, 100)
    _, nodes, _, shown, origin = p.document("x", spec)
    assert [r.attributes["proposal"] for r in nodes] == ["pointer", "grid", "grid"]
    assert origin.tolist() == [0, 1, 1] and np.allclose(shown, a)
    b, ids = merge(p.pred, "independent")
    assert set(ids) == {0, 1}
    out, _ = correct((b, ids, np.full((6, 2), 0.75), np.zeros((6, 4))))
    assert np.sum(out[:, 4] > 0.5) == 3


def test_no_candidate_no_ocr():
    p = Page({"pointer": np.empty((0, 6))}, [], 100, 100)
    raw, nodes, edges, _, _ = p.document(
        "k", {"branches": ["pointer"] * 3, "threshold": [0.2] * 3}
    )
    assert raw == nodes == edges == []


def test_stride_eight_decoder_positive_center():
    from crossfit.detail import infer

    class Dummy:
        base = torch.tensor([[46.0, 9.0], [28.0, 4.0], [8.0, 4.0]])

        def __call__(self, batch):
            values = torch.zeros((len(batch), 3, 160, 160, 6))
            values[..., 0] = -10
            values[:, 2, 80, 80, :2] = 5
            return values

    boxes = infer(Dummy(), [(np.zeros((1, 1, 3)), 1280, 1280)])[0]
    assert boxes.shape == (1, 6) and boxes[0, 5] == 2
    assert np.isclose(boxes[0, 2] - boxes[0, 0], 8 / 160)
