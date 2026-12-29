import numpy as np
import torch

from advance import data, keys
from advance.compose import join
from advance.pseudo import vote
from advance.reader import Reader, batch, objective
from advance.transfer import masked
from advance.zh import encode


def test_partitions_and_partial_labels():
    a, b = data()
    assert len(a) == 336 and len(b) == 882
    assert len(set(keys("full") + keys("val") + keys("test"))) == 536
    assert all(not r["mask"][1] and not r["mask"][2] for r in b)
    assert sum(len(r["items"]) for r in b) == 7854


def test_no_missing_class_negative_gradients():
    x = torch.zeros(1, 2, 4, requires_grad=True)
    y = torch.tensor([[[0.81, 0.0, 0.0, 0.0], [0.0, 0.9, 0.0, 0.0]]])
    masked(x, y, True).sum().backward()
    assert torch.equal(
        x.grad != 0,
        torch.tensor([[[True, False, False, False], [True, True, False, False]]]),
    )
    x.grad.zero_()
    masked(x, y, False).sum().backward()
    assert (x.grad[:, :, :3] != 0).all() and (x.grad[:, :, 3] == 0).all()


def test_consensus_needs_independent_support_and_same_class():
    box = [0.1, 0.1, 0.5, 0.2, 0.82, 1]
    other = [*box[:-1], 2]
    assert not vote([[box], [], [other]])
    assert not vote([[box], [], [[0.6, 0.3, 0.7, 0.4, 0.9, 1]]])
    assert len(vote([[box, box], [box], []])) == 1
    assert vote([[box], [box], [box]])[0][-1] == 3


def test_chinese_encoding_and_padding():
    s = "一、判断题。"
    z = encode([s, "七十二减五十六等于几", s])
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(z[0], encode([s])[0], atol=2e-5)
    assert (z[0] @ z[1]) < 0.99
    assert encode([]).shape == (0, 512)


def test_composition_and_finite_objectives():
    from advance import ROOT, read
    from stage2.train import truth

    a, b = read(ROOT / "artifacts/crossfit/folds.json")["folds"][0][:2]
    sample = join(a, b, 1)
    assert len(sample.g) == len(truth(a)) + len(truth(b))
    assert (sample.g[:, :4] >= 0).all() and (sample.g[:, :4] <= 1).all()
    net = Reader(sample.x.size(1), sample.lines.size(1), True)
    net.standardize([sample])
    loss = objective(net, [sample], True, True)
    loss.backward()
    assert torch.isfinite(loss)
    assert net.zh[1].weight.grad.norm() > 0
    assert batch([sample])[0].shape[1] == len(sample.b)


def test_parser_passes_boxes_without_origin_tuple():
    from advance.parse import ParserV8

    page, links = object(), object()
    a = np.empty((0, 6))
    parser = ParserV8.__new__(ParserV8)
    parser.detector = lambda im, text: ((a, np.empty(0, int)), page, links)
    b, p, e = parser.predict(None, [])
    assert b is a and p is page and e is links
