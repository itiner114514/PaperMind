import numpy as np
import torch

from stage2.evaluate import config
from stage2.plan import choose
from stage2.refine import Refiner, adjust, candidates, encode, pixels, predict, vote
from stage2.runtime import analyze, assemble
from stage2.train import supervision


def sample():
    return np.array(
        [
            [0.1, 0.1, 0.5, 0.5, 0.72, 0.0],
            [0.2, 0.2, 0.4, 0.4, 0.62, 2.0],
            [0.6, 0.1, 0.9, 0.6, 0.38, 1.0],
        ]
    )


def test_relative_supervision_class_mask():
    b = sample()
    gt = np.array([[0.1, 0.1, 0.5, 0.5, 0.0], [0.6, 0.1, 0.84, 0.6, 1.0]])
    y = supervision(b, gt)
    assert y[:, 0].tolist() == [1.0, 0.0, 1.0]
    assert np.isclose(y[2, 4], -0.2)
    assert y[1, 1] == 0


def test_bounds_and_no_lines():
    b = sample()
    real = [
        {
            "score": 0.98,
            "text": "1. 计算",
            "visual": [0.0] * 120,
            "quad": [[13, 16], [30, 16], [30, 25], [13, 25]],
        }
    ]
    x = encode(b, [], 100, 100)
    assert x.shape == encode(b, real, 100, 100).shape
    torch.manual_seed(7)
    net = Refiner(x.shape[1]).eval()
    q, d = predict([net], x)
    assert np.isfinite(q).all() and np.abs(d).max() <= 0.45
    out = adjust(b, q, d)
    assert (out[:, :4] >= 0).all() and (out[:, :4] <= 1).all()
    assert np.allclose(adjust(b, q, d, 0, 0), b)
    assert np.allclose(candidates(pixels(b, 600, 800), 600, 800), b)


def test_score_can_reverse_and_box_can_move():
    b = sample()
    q = np.array([[0.05, 0.1], [0.9, 0.9], [0.98, 0.99]])
    d = np.zeros((3, 4))
    d[0, 2] = 0.25
    fixed = adjust(b, q, d, 0.85, 1.0)
    assert fixed[0, 4] < fixed[2, 4]
    assert np.isclose(fixed[0, 2], 0.60)
    assert np.allclose(fixed[1:, :4], b[1:, :4])


def test_vote_classwise_and_no_proposals():
    b = sample()
    b[1, :4] = b[0, :4]
    assert len(vote([b, b])) == 3
    assert set(vote([b, b])[:, 5]) == {0, 1, 2}
    empty = candidates([], 100, 100)
    entry = analyze([], empty, [], 100, 100)
    assert assemble(
        "p", {"base:896": entry}, [], 100, 100, None, config(["base:896"], [])
    ) == ([], [], [])


def test_threshold_chosen_by_validation_f1():
    data = {
        "metrics": {"a-25": {"layout": {"f1": 0.4}}, "a-39": {"layout": {"f1": 0.6}}},
        "configs": {"a-25": 0.25, "a-39": 0.39},
    }
    assert choose(data) == {"a": 0.39}


def test_candidate_order_equivariance():
    x = encode(sample(), [], 100, 100)
    model = Refiner(x.shape[1]).eval()
    q, d = predict([model], x)
    q2, d2 = predict([model], x.flip(0))
    assert np.allclose(q, q2[::-1], atol=1e-6)
    assert np.allclose(d, d2[::-1], atol=1e-6)


def test_voting_overlap_identical_to_reference():
    from papermind.structure import overlap
    from stage2.refine import pairwise_iou

    rng = np.random.default_rng(1)
    a = rng.random((100, 4))
    a[:, 2:] += a[:, :2]
    b = a[:40].copy()
    assert np.array_equal(pairwise_iou(a, b), overlap(a, b))
