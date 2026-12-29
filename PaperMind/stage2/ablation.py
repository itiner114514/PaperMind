"""Remove the entire OCR channel during both training and inference, keeping capacity fixed."""

import torch

from scripts.math_split import keys, read
from stage2.cache import WORK
from stage2.refine import region_context
from stage2.train import examples, fit


def no_ocr(records):
    for x, _, b, _ in records:
        d = region_context(b).shape[1]
        x[:, d:] = 0
    return records


if __name__ == "__main__":
    torch.set_num_threads(2)
    config = read(WORK / "mixed/config.json")
    assert config["groups"]["base"] == keys("full")
    assert set(config["groups"]["cold"]) == set(keys("full")) - set(keys("cold"))
    assert config["validation"] == keys("val")
    dest = WORK / "geometry"
    dest.mkdir(exist_ok=False)
    rows = []
    for name, ids in config["groups"].items():
        rows.extend(examples(name, ids))
    fit(
        no_ocr(rows),
        no_ocr(examples("base", keys("val"))),
        42,
        dest / "net42",
        config["epochs"],
    )
