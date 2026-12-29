import json

from scripts.math_split import LOCK, ROOT, SRC, keys, read


def test_independent_splits():
    cold, full, val, test = (
        set(keys(name)) for name in ("cold", "full", "val", "test")
    )
    assert len(cold) == 30 and cold < full
    assert (len(full), len(val), len(test)) == (336, 80, 120)
    assert not (full & val or full & test or val & test)
    groups = read(LOCK)["pages"]
    keep = [r for r in groups if r["key"] in full | val | test]
    assert (
        len(keep) == len({r["group"] for r in keep}) == len({r["sha256"] for r in keep})
    )
    assert all(int(k) >= 40 for k in test)
    assert not {r["page"] for r in read(ROOT / "configs/lines.json")} & test
    if (SRC / "task1.jsonl").exists():
        preview = {
            json.loads(line)["image_sha256"]
            for line in (SRC / "task1.jsonl").read_text().splitlines()[:100]
        }
        held = {r["group"] for r in keep if r["key"] in test}
        assert not {r["group"] for r in groups if r["sha256"] in preview} & held


def test_budget_bundle_paths():
    from papermind.pipeline import bundle_files

    for budget in ("cold", "full"):
        base = bundle_files(budget + "-v1")
        learned = bundle_files(budget + "-c")
        assert base[:2] == learned[:2]
        assert base[2] is None
        assert learned[2].parent.name == budget
        assert base[3] == learned[3]
