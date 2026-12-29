import numpy as np
import torch

from hardmine import context
from hardmine.audit import error_type
from hardmine.evaluate import report, row
from hardmine.noise import options
from hardmine.pointer import hard_loss
from hardmine.prepare import duplicate
from hardmine.rank import mining
from hardmine.runtime import Page, required
from hardmine.stress import score


def test_provenance_by_kind():
    for kind in (
        "context",
        "plus",
        "robust",
        "mine",
        "blend",
        "verified-hard-recover",
        "hard-transfer",
    ):
        assert "yolo" not in required(["ink:" + kind])
        assert "yolo" in required(["edges:" + kind])
    assert required(["ink:verified-hard-repeat"]) == ["grid"]
    assert required(["ink:verified-hard-repeat", "ink:blend"]) == ["grid", "pointer"]
    assert required(["line:hard"]) == []


def test_duplicate_rules():
    x = ("a", 0, set(range(19)))
    assert duplicate(x, ("b", 7, set()))
    assert duplicate(x, ("b", 255, set(range(13))))
    assert not duplicate(x, ("c", 255, {2}))


def test_hard_box_loss_excludes_padding_and_near_misses():
    z = torch.tensor(
        [[[4.0, 0.0], [3.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 0.0], [10.0, 0.0]]],
        requires_grad=True,
    )
    t = torch.tensor(
        [[[1.0, 0.9], [0.0, 0.42], [0.0, 0.1], [0.0, 0.1], [0.0, 0.1], [0.0, 0.0]]]
    )
    pad = torch.tensor([[False] * 5 + [True]])
    loss, chosen = mining(z, t, torch.zeros(1, 6), pad)
    assert chosen[0, :, 0].tolist() == [False, False, True, True, False, False]
    loss.backward()
    assert z.grad[0, 0, 0] < 0 < z.grad[0, 2, 0]
    assert (z.grad[0, [1, 4, 5]] == 0).all()


def test_line_mining_empty_and_nonempty():
    for positive in [True, False]:
        s = torch.zeros(1, 4, 2, 2, requires_grad=True)
        e = torch.zeros(1, 4, 2, 5, 4, requires_grad=True)
        y = torch.zeros_like(s)
        owner = torch.full((1, 4, 2), -1)
        if positive:
            y[0, 0, 0] = 1
            owner[0, 0, 0] = 0
        pad = torch.tensor([[False, False, False, True]])
        loss, _, n = hard_loss((s, None, e), (y, owner, None, None), pad)
        assert torch.isfinite(loss)
        loss.backward()
        assert n == (2 if positive else 0)
        assert s.grad[0, 3].sum() == 0


def test_fragment_whole_merge_and_ambiguous():
    g = np.array([[0, 0, 0.3, 0.3, 0], [0, 0.4, 0.3, 0.7, 0]])
    b = np.array(
        [
            [0, 0, 0.1, 0.1, 0.9, 0],
            [0, 0, 0.3, 0.3, 0.8, 0],
            [0, 0, 0.3, 0.7, 0.7, 0],
            [0.6, 0.6, 0.7, 0.7, 0.8, 0],
        ]
    )
    assert context.categories(b, g).tolist() == [1, 0, 2, 4]
    assert error_type(b, g) == ["fragment", "duplicate", "merge", "background"]
    assert options(np.array([0, 0, 0.3, 0.3]), [[0, 0.1, 0.2, 0.25]])[3] == 0.1


def test_no_label_needed_for_reverse_and_crop():
    im = np.zeros((320, 320), np.uint8)
    im[152:167, 70:143:3] = 120
    b = np.array([[0.45, 0.46, 0.52, 0.54, 0.85, 2]])
    assert not len(context.reverse(b, im))  # Too tall to be a short expression.
    b[0, [1, 3]] = [0.47, 0.53]
    box = context.reverse(b, im)
    assert len(box) == 1 and box[0, 2] == b[0, 0] and box[0, 5] == 0
    assert context.crops(box, im).shape == (1, 1, 32, 80)
    assert not len(context.reverse(b, np.zeros_like(im)))


def test_robust_loss_decouples_trust_and_deltas():
    net = context.Verifier(8)
    x = torch.randn(8, 8)
    crop = torch.randint(100, (8, 1, 32, 80), dtype=torch.uint8)
    t = torch.zeros(8, 7)
    t[:, 6] = 1
    t[1, 6] = 0.25
    t[0, :2] = 1
    y = torch.tensor([0, 1, 2, 3, 4, 1, 1, 4])
    out = net(x, crop)
    loss = context.objective(out, t, y, True)
    assert torch.isfinite(loss)
    loss.backward()
    assert net.cnn[0].weight.grad.abs().sum() > 0


def test_raw_ap_survives_display_thresholds_and_missing_class():
    a = np.array([[0.0, 0.0, 1.0, 1.0, 0.2, 0], [0.0, 0.0, 1.0, 1.0, 0.1, 0]])
    g = np.array([[0.0, 0.0, 1.0, 1.0, 0]])
    records = [report([row("a", a, np.zeros(2), g, [t] * 3)]) for t in [0.05, 0.3]]
    assert records[0]["AP50"] == records[1]["AP50"]
    assert (
        records[0]["question"]["correct"] == 1
        and records[1]["question"]["correct"] == 0
    )
    assert score(a, [], 0.05)["correct"] == 0
    assert records[0]["counts"]["duplicate"] == 1


def test_empty_prediction():
    page = Page(
        {"pointer": np.empty((0, 6)), "grid": np.empty((0, 6))},
        [],
        50,
        50,
        np.zeros((50, 50), "uint8"),
    )
    b, s = page.get("ink:robust")
    assert b.shape == (0, 6) and not len(s)
