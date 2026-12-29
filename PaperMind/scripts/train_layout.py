"""Small development baseline only. No official validation/test split is read."""

import argparse
import json
from pathlib import Path

import cv2
import yaml

from papermind.source import CLASSES, add_development_lines, from_task2, layout_labels

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/layout"


def prepare():
    rows = []
    annotations = json.loads((ROOT / "configs/lines.json").read_text())
    for path in sorted((ROOT / "data/dev").glob("[0-9][0-9][0-9].json")):
        r = json.loads(path.read_text())
        page = path.with_suffix(".jpg")
        doc = add_development_lines(
            from_task2(path), [a for a in annotations if a["page"] == path.stem]
        )
        dest = page.with_suffix(".document.json")
        if not dest.exists():
            doc.save(dest)
        elif json.loads(dest.read_text())["snapshotId"] != doc.snapshotId:
            raise ValueError(f"Stale source snapshot {dest}")
        elems = [n for n in doc.pages[0].nodes if n.kind in CLASSES.values()]
        split = "train" if int(path.stem) <= 30 else "val"
        if any(
            not e.attributes["upstream"]["attributes"]["layout_evaluation_eligible"]
            for e in elems
        ):
            split = "quarantine"
        rows.append(
            {
                "key": path.stem,
                "hash": r["sha256"],
                "sampleId": r["sample_id"],
                "split": split,
                "labels": len(elems),
                "revision": r["revision"],
                "source": "ExamOCRBench/task2",
            }
        )
        if split == "quarantine":
            continue
        for kind in ["images", "labels"]:
            (OUT / kind / split).mkdir(exist_ok=True, parents=True)
        im = cv2.imread(str(page), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        h, w = im.shape[:2]
        assert (w, h) == (r["image_width"], r["image_height"])
        # Stored layout labels refer to the unrotated Task2 raster.
        scale = 1280 / max(w, h)
        im = cv2.resize(
            im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
        if not cv2.imwrite(str(OUT / "images" / split / (path.stem + ".png")), im):
            raise OSError(path)
        lines = layout_labels(doc.pages[0])
        (OUT / "labels" / split / (path.stem + ".txt")).write_text(
            "\n".join(lines) + "\n"
        )
    assert len({r["hash"] for r in rows}) == 40
    assert sum(r["split"] == "train" for r in rows) == 30
    (OUT / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(OUT),
                "train": "images/train",
                "val": "images/val",
                "names": list(CLASSES.values()),
            }
        )
    )
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--name", default="layout")
    args = parser.parse_args()
    prepare()
    if not args.prepare_only:
        from ultralytics import YOLO

        model = YOLO(ROOT / "models/yolo11s.pt")
        # 30 x 80 pages / 8 effective batch = 300 optimizer updates.
        model.train(
            data=str(OUT / "dataset.yaml"),
            epochs=80,
            imgsz=1280,
            batch=2,
            nbs=8,
            device=args.device,
            optimizer="AdamW",
            lr0=0.0005,
            warmup_epochs=0,
            amp=False,
            mosaic=0,
            close_mosaic=0,
            fliplr=0,
            flipud=0,
            scale=0.12,
            translate=0.03,
            degrees=3,
            hsv_s=0.10,
            hsv_v=0.15,
            hsv_h=0,
            perspective=0.00003,
            seed=42,
            patience=0,
            workers=0,
            plots=False,
            cache=False,
            save_period=10,
            project=str(ROOT / "artifacts"),
            name=args.name,
        )
