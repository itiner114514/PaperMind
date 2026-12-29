"""Equal weight averaging of the two matched 1280 fine-tunes. One forward at deployment."""

import json

import torch
from ultralytics import YOLO

from generalize.cache import fingerprint, weight
from generalize.detector import INIT, TAGS, WORK
from papermind.document import sha
from scripts.math_split import read


@torch.no_grad()
def combine():
    arms = ("high", "aug")
    parents = {a: fingerprint(a) for a in arms}
    paths = [weight(a) for a in arms]
    for tag in arms:
        assert read(WORK / tag / "done.json")["init"] == sha(INIT)
    models = [YOLO(p) for p in paths]
    assert all(tuple(m.names.values()) == TAGS for m in models)
    a, b = [m.model.float().state_dict() for m in models]
    assert a.keys() == b.keys()
    for name, t in a.items():
        if t.is_floating_point():
            t.lerp_(b[name], 0.5)
    # No optimizer state or inherited validation score is associated with this new checkpoint.
    out = weight("average")
    out.parent.mkdir(parents=True, exist_ok=False)
    src = models[0].ckpt
    payload = {k: src[k] for k in ["version", "license", "docs", "train_args"]}
    torch.save(
        {
            **payload,
            "epoch": -1,
            "model": models[0].model.half(),
            "ema": None,
            "parents": parents,
        },
        out,
    )
    reloaded = YOLO(out)
    assert tuple(reloaded.names.values()) == TAGS
    for k, t in reloaded.model.state_dict().items():
        assert torch.isfinite(t).all() and torch.equal(
            t, models[0].model.state_dict()[k].to(t)
        )
    (out.parent.parent / "done.json").write_text(
        json.dumps({"init": sha(INIT), "parents": parents, "model": sha(out)}, indent=2)
    )
    print(sha(out))


if __name__ == "__main__":
    torch.set_num_threads(1)
    combine()
