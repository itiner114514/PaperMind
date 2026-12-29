"""Matched 896 / 1280 / 1280 with document augmentation, initialized at E1."""

import argparse
import json
import shutil

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from papermind.document import sha
from papermind.pipeline import LABELS
from scripts.math_split import DST, LOCK, ROOT, SRC, keys, read

WORK = ROOT / "artifacts/generalize"
DATA = WORK / "training"
INIT = ROOT / "artifacts/stage2/official/weights/best.pt"
TAGS = (*LABELS, "figure")
TRAIN_SIZES = {"high": 1280, "aug": 1280, "standard": 896}
SIZES = {**TRAIN_SIZES, "average": 1280}


def prepare():
    assert not set(keys("full")) & set(keys("val") + keys("test"))
    for kind in ("labels", "images"):
        (DATA / kind).mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in ["full", "val"]:
        n = 0
        ids = keys(split)
        for k in ids:
            dst = DATA / "images" / f"{k}.jpg"
            src = DST / "images" / dst.name
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert sha(src) == sha(dst)
            lab = (DST / "labels" / f"{k}.txt").read_text().splitlines()
            for entry in read(SRC / f"{k}.json")["gt"]["elements"]:
                if entry["element_type"] == "Figure":
                    x, y, r, b = entry["bbox"]
                    assert 0 <= x < r <= 1000 and 0 <= y < b <= 1000
                    lab.append(
                        f"3 {(x + r) / 2000:.8f} {(y + b) / 2000:.8f} {(r - x) / 1000:.8f} {(b - y) / 1000:.8f}"
                    )
                    n += 1
            (DATA / "labels" / f"{k}.txt").write_text("\n".join(lab) + "\n")
        (DATA / f"{split}.txt").write_text("".join(f"./images/{k}.jpg\n" for k in ids))
        stats[split] = {"ids": ids, "figures": n}
    (DATA / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "names": list(TAGS),
                "path": str(DATA),
                "train": "full.txt",
                "val": "val.txt",
            }
        )
    )
    (DATA / "inputs.json").write_text(
        json.dumps(
            {"manifest": sha(LOCK), "init": sha(INIT), "splits": stats}, indent=2
        )
    )


class Trainer(DetectionTrainer):
    def validate(self):
        best = self.best_fitness
        metrics, _ = super().validate()
        box = self.validator.metrics.box
        assert list(box.ap_class_index) == [0, 1, 2, 3]
        fitness = float(np.mean(box.ap50[:3]))
        for tag, val in zip(TAGS, box.ap50, strict=True):
            metrics["ap50/" + tag] = float(val)
        metrics["ap50/primary"] = fitness
        self.best_fitness = fitness if best is None else max(best, fitness)
        return metrics, fitness


def train(name):
    path = WORK / name
    if path.exists():
        raise FileExistsError(path)
    inputs = read(DATA / "inputs.json")
    assert inputs["manifest"] == sha(LOCK) and inputs["init"] == sha(INIT)
    for split in ["full", "val"]:
        assert (DATA / f"{split}.txt").read_text().splitlines() == [
            f"./images/{k}.jpg" for k in keys(split)
        ]
    model = YOLO(INIT)
    if name == "aug":
        from generalize.augment import install

        model.add_callback("on_train_start", install)
    model.train(
        trainer=Trainer,
        data=str(DATA / "data.yaml"),
        epochs=24,
        imgsz=SIZES[name],
        batch=4,
        nbs=8,
        device="mps",
        optimizer="AdamW",
        lr0=0.00020,
        warmup_epochs=0,
        cos_lr=True,
        amp=False,
        mosaic=0,
        close_mosaic=0,
        fliplr=0,
        flipud=0,
        scale=0.18,
        translate=0.05,
        degrees=4,
        hsv_s=0.10,
        hsv_v=0.22,
        hsv_h=0,
        perspective=0.00004,
        seed=42,
        patience=0,
        workers=0,
        plots=False,
        cache="ram",
        save_period=6,
        project=str(WORK),
        name=name,
    )
    assert tuple(YOLO(path / "weights/best.pt").names.values()) == TAGS
    (path / "done.json").write_text(
        json.dumps({"model": sha(path / "weights/best.pt"), "init": sha(INIT)})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["prepare", *TRAIN_SIZES])
    args = parser.parse_args()
    if args.name == "prepare":
        prepare()
    else:
        train(args.name)
