import numpy as np

from papermind.document import rectangle
from papermind.structure import StructureNet, features, reconstruct
from scripts.score_math import aggregate, ap50, match, page_score


def line(y):
    return {
        "quad": rectangle((10, y, 90, y + 8)),
        "text": "题目",
        "score": 0.98,
        "visual": [0.0] * 120,
    }


def test_matching_never_reuses_truth():
    truth = np.array([[1, 2, 6, 8, 0]])
    assert match(
        [[1, 2, 6, 8, 0.35, 0], [1, 2, 6, 8, 0.65, 0], [1, 2, 6, 8, 0.95, 1]], truth
    ) == {1: 0}
    assert ap50([(0.99, 1), (0.98, 0)], 1) == 1


def test_missing_region_recovery():
    lines = [line(10), line(20)]
    outputs = (
        np.asarray([[0.9, 0.05, 0.04, 0.01]] * 2),
        np.array([[0, 0.8], [0.8, 0]]),
    )
    nodes, edges = reconstruct("p", lines, [], 100, 100, outputs=outputs)
    assert len(nodes) == 3 and nodes[0].kind == "question"
    assert len(edges) == 2 and all(e.status == "selected" for e in edges)
    gt = [
        {
            "bbox": [100, 100, 900, 280],
            "text": "题目 题目{答题区域1}",
            "content_format": "plain_text",
            "element_type": "Question",
            "attributes": {"text_evaluation_eligible": True},
        }
    ]
    result = aggregate([page_score(gt, lines, [], nodes, edges, 100, 100)])
    assert result["plainRecall"] == 1 and result["attach"]["correct"] == 2


def test_single_line_and_empty_page():
    x, ij, p = features([line(20)], [], 100, 100)
    model = StructureNet(x.shape[1], p.shape[1]).eval()
    assert model(x, ij, p)[1].shape == (0,)
    assert reconstruct("p", [], [], 100, 100, net=model) == ([], [])
    assert (
        len(reconstruct("p", [], [[1, 1, 5, 5, 0.9, 1]], 100, 100, net=model)[0]) == 1
    )
