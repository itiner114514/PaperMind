import numpy as np
import pytest
import torch

from unify import labels, model, train
from unify.relations import relate
from unify.runtime import confirm, fuse, leaves, schemes


def external(split="train"):
    return {
        "split": split,
        "width": 100,
        "height": 200,
        "bboxes": [[10, 10, 30, 20], [70, 20, 90, 40]],
        "question_ids": ["7", "7"],
        "kinds": ["question", "continuation"],
        "source_id": "exam",
        "page_id": "exam-1",
        "split_group": "group",
    }


def test_fragment_identity_and_original_coordinates():
    a = labels.external(external())
    first, last = a["items"]
    assert first["id"] != last["id"] and first["parent"] == last["parent"]
    assert first["box"] == [0.1, 0.05, 0.3, 0.1]
    assert last["box"] == [0.7, 0.1, 0.9, 0.2]
    assert a["mask"] == [True, False, False]
    for split in ["val", "test"]:
        with pytest.raises(ValueError):
            labels.external(external(split))


def test_intervening_question_blocks_graphic_extension():
    a = np.array([0.1, 0.1, 0.5, 0.15])
    b = np.array([0.1, 0.18, 0.3, 0.25])
    np.testing.assert_allclose(labels.guarded_join(a, b, []), [0.1, 0.1, 0.5, 0.25])
    assert labels.guarded_join(a, b, [np.array([0.2, 0.15, 0.4, 0.18])]) is None
    assert labels.guarded_join(a, b + 0.2, []) is None


@pytest.mark.parametrize(
    "mode,supervised", [("hierarchy", 3), ("mix", 0), ("unified", 0)]
)
def test_unknown_classes_have_no_loss_gradient(mode, supervised):
    r = labels.external(external())
    t, valid, mask, roles = model.labels(r, mode)
    o = torch.zeros(1, 4, 80, 80, 6, requires_grad=True)
    aux = torch.zeros(1, 7, 80, 80, requires_grad=True)
    loss = model.loss(
        model.Layout(), (o, aux), t[None], valid[None], mask[None], roles[None]
    )
    assert loss.isfinite()
    loss.backward()
    assert o.grad[0, supervised].abs().sum() > 0
    assert o.grad[0, valid == 0].abs().sum() == 0
    assert aux.grad[0, roles == 0].abs().sum() == 0


def test_source_is_fully_seen_before_checkpointing():
    seen = np.zeros(882, dtype=int)
    for e in range(1, 19):
        seen[train.schedule(882, 42, e)] += 1
        if e == 4:
            assert set(seen) == {1}
    assert set(seen) == {3}


def test_free_never_reads_assisted_candidates():
    names = set.union(*(leaves(v) for v in schemes("independent").values()))
    assert not any(v == "assisted" or v.startswith("edges") for v in names)


def test_hierarchy_parent_direction_and_no_anchor():
    q = np.array([[0, 0.1, 0.2, 0.15], [0.1, 0.2, 0.6, 0.3], [0.3, 0.22, 0.56, 0.28]])
    a = np.c_[q, [0.8, 0.7, 0.9], [1, 0, 2]]
    p = np.zeros((3, 2, 3))
    p[1, 0, 0] = 1
    p[2, 1, 1] = 1
    edges, info = relate(a, q, {"parents": p, "end": np.arange(3) * 0.3})
    assert [(i, j) for i, j, _ in edges] == [(1, 0), (2, 1)]
    assert info[1]["lastLineCandidate"] == 2
    assert relate(a, None, None) == ([], {})


def test_agreement_does_not_shift_anchors_or_merge_roles():
    b = np.array([[0.1, 0.1, 0.2, 0.2, 0.8, 0.0]])
    alt = np.array([[0.1, 0.1, 0.21, 0.2, 0.93, 0.0], [0.1, 0.1, 0.2, 0.2, 0.92, 1.0]])
    pair = (b, np.array([2]))
    other = (alt, np.array([1, 1]))
    a, s = confirm(pair, other, 0.35)
    assert len(a) == 2 and list(s) == [2, 1]
    assert np.array_equal(a[0, :4], b[0, :4]) and a[0, 4] > 0.8
    x, _ = fuse(pair, other, 0.35)
    assert x[0, 2] > 0.2 and list(x[:, 5]) == [0, 1]
    assert b[0, 2] == 0.2


def test_do_not_mix_test_before_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "BASE", tmp_path)
    with pytest.raises(ValueError, match="unsealed"):
        train.devset("test")


def test_slot_parent_does_not_require_ocr_and_has_empty_fallback():
    from curation.parent import features, network, propose

    g = np.array(
        [[0, 0.1, 0.5, 0.3, 0], [0.6, 0.1, 0.96, 0.2, 0], [0.3, 0.1, 0.4, 0.14, 2]]
    )
    x, i, j = features(g)
    assert x.shape[:2] == (1, 2) and x.isfinite().all()
    assert i.tolist() == [2] and j.tolist() == [0, 1]
    net = network(x.shape[-1]).eval()
    assert propose(net, g[2:]) == []
    assert propose(net, g[:2]) == []
    out = propose(net, g)
    assert len(out) == 1 and out[0][0] == 2 and out[0][1] in (0, 1)


def test_decorative_review_uses_only_train_keys():
    from curation.review import DECORATIVE
    from scripts.math_split import keys

    assert set(DECORATIVE) <= set(keys("full"))
    assert sum(len(set(a)) for a in DECORATIVE.values()) == 22
