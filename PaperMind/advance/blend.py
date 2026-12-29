"""Average parameters of close descendants of one detector. One forward, no test-time views."""

import sys

import torch
from ultralytics import YOLO

from advance import OUT, read, save, sha
from advance.pipeline import weight


def blend(tag, parents):
    dest = OUT / tag
    dest.mkdir(exist_ok=True)
    if (dest / "done.json").exists():
        assert read(dest / "done.json")["parents"] == {
            p: sha(weight(p)) for p in parents
        }
        return
    first = YOLO(weight(parents[0]))
    state = first.model.float().state_dict()
    for j, name in enumerate(parents[1:], 2):
        other = YOLO(weight(name)).model.float().state_dict()
        assert state.keys() == other.keys()
        for k, v in state.items():
            if v.is_floating_point():
                v.lerp_(other[k], 1.0 / j)
            else:
                assert torch.equal(v, other[k])
    first.save(dest / "detector.pt")
    reread = YOLO(dest / "detector.pt").model.float().state_dict()
    assert all(
        torch.isfinite(v).all() and torch.equal(v.half(), reread[k].half())
        for k, v in state.items()
    )
    save(
        dest / "done.json",
        {"hash": sha(weight(tag)), "parents": {p: sha(weight(p)) for p in parents}},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    blend(sys.argv[1], sys.argv[2:])
