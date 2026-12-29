"""Integration checks with downloaded pages. Core tests remain offline."""

import json
from pathlib import Path

import pytest

from papermind.pipeline import verify
from papermind.source import layout_labels

root = Path("data/layout")
pytestmark = pytest.mark.skipif(
    not (root / "manifest.json").exists(), reason="Development data not prepared"
)


def test_split_and_exports():
    rows = json.loads((root / "manifest.json").read_text())
    assert len({r["hash"] for r in rows}) == 40
    assert sum(r["split"] == "train" for r in rows) == 30
    assert sum(r["split"] == "val" for r in rows) == 8
    for r in rows:
        key = r["key"]
        doc = verify(Path(f"data/dev/{key}.document.json"))
        assert doc.provenance.layer == "annotation"
        assert doc.pages[0].canonical.sha256 == r["hash"]
        if r["split"] == "quarantine":
            with pytest.raises(ValueError):
                layout_labels(doc.pages[0])
        else:
            assert (
                layout_labels(doc.pages[0])
                == (root / "labels" / r["split"] / f"{key}.txt")
                .read_text()
                .splitlines()
            )


def test_no_crop_overlap():
    ls = json.loads(Path("configs/lines.json").read_text())
    rows = json.loads((root / "manifest.json").read_text())
    assert len(ls) == len({r["id"] for r in ls}) == 189
    for split in ["train", "val"]:
        pages = {r["key"] for r in rows if r["split"] == split}
        expected = {r["id"] + ".png\t" + r["text"] for r in ls if r["page"] in pages}
        path = Path(f"data/rec/{split}.txt")
        if path.exists():
            assert set(path.read_text().splitlines()) == expected
