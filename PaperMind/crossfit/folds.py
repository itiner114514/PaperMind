"""Build balanced, disjoint folds and collect matched seen/unseen predictions."""

import random
import sys

import cv2
import torch
import yaml
from ultralytics import YOLO

from generalize.augment import install
from generalize.detector import DATA, TAGS, Trainer
from generalize.evaluate import check
from papermind.document import sha
from scripts.math_split import LOCK, ROOT, keys, read
from stage2.evaluate import save
from stage2.replay import prefetch

OUT = ROOT / "artifacts/crossfit"
PLAN = OUT / "folds.json"
INIT = ROOT / "models/yolo11s.pt"
N = 3
EPOCHS = 20
SIDE = 1280


def divide(rows):
    rng = random.Random(521)
    pages = [r for r in rows if r["split"] == "full"]
    # math-v1 retains one representative per duplicate group.
    if len({r["group"] for r in pages}) != len(pages):
        raise ValueError("Repeated group in retained pages")
    rng.shuffle(pages)
    pages.sort(
        key=lambda r: (
            r["counts"].get("Instruction", 0),
            r["counts"].get("Question", 0),
            r["counts"].get("ResponseSlot", 0),
        )
    )
    parts = [[] for _ in range(N)]
    for start in range(0, len(pages), N):
        chunk = pages[start : start + N]
        rng.shuffle(chunk)
        for fold, r in zip(parts, chunk):
            fold.append(r["key"])
    return [sorted(p) for p in parts]


def plan():
    parts = divide(read(LOCK)["pages"])
    assert [len(a) for a in parts] == [112] * 3 and sorted(
        k for p in parts for k in p
    ) == sorted(keys("full"))
    assert not set(keys("full")) & set(keys("val") + keys("test"))
    spec = {
        "manifest": sha(LOCK),
        "init": sha(INIT),
        "folds": parts,
        "val": keys("val"),
        "epochs": EPOCHS,
        "size": SIDE,
    }
    if PLAN.exists():
        assert read(PLAN) == spec
    else:
        save(PLAN, spec)
    return parts


def jobs(i):
    parts = plan()
    return sorted(set(keys("full")) - set(parts[i])), parts[i], parts[(i + 1) % N]


def train(i):
    name = f"yolo{i}"
    train_ids, held, seen = jobs(i)
    assert not set(train_ids) & set(held) and set(seen) <= set(train_ids)
    path = OUT / name
    file = OUT / f"train{i}.txt"
    file.write_text(
        "".join(str(DATA / "images" / f"{k}.jpg") + "\n" for k in train_ids)
    )
    config = OUT / f"data{i}.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "names": list(TAGS),
                "path": str(DATA),
                "train": str(file),
                "val": str(DATA / "val.txt"),
            }
        )
    )
    if not (path / "done.json").exists():
        if path.exists():
            raise FileExistsError(path)
        model = YOLO(INIT)
        model.add_callback("on_train_start", install)
        model.train(
            trainer=Trainer,
            data=str(config),
            epochs=EPOCHS,
            imgsz=SIDE,
            batch=4,
            nbs=8,
            device="mps",
            optimizer="AdamW",
            lr0=0.00034,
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
            hsv_s=0.1,
            hsv_v=0.22,
            hsv_h=0,
            perspective=0.00004,
            seed=42,
            patience=0,
            workers=0,
            plots=False,
            cache="ram",
            project=str(OUT),
            name=name,
        )
        save(
            path / "done.json",
            {
                "train": train_ids,
                "held": held,
                "seen": seen,
                "hash": sha(path / "weights/best.pt"),
                "init": sha(INIT),
            },
        )
    model = YOLO(path / "weights/best.pt")
    assert tuple(model.names.values()) == TAGS
    fp = sha(path / "weights/best.pt")
    assert read(path / "done.json")["hash"] == fp
    for mode, ids in [("held", held), ("seen", seen)]:
        folder = OUT / "boxes" / mode
        folder.mkdir(exist_ok=True, parents=True)
        for k, im in prefetch(ids):
            pred = model.predict(
                im,
                imgsz=SIDE,
                device="mps",
                conf=0.001,
                iou=0.65,
                augment=False,
                rect=False,
                verbose=False,
            )[0]
            h, w = im.shape[:2]
            save(
                folder / f"{k}.json",
                {
                    "boxes": pred.boxes.data.cpu().tolist(),
                    "width": w,
                    "height": h,
                    "hash": fp,
                    "fold": i,
                },
            )
    print("Finished", name, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    check()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train(int(sys.argv[1]))
