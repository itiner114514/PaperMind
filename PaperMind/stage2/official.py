"""E1: match E0 except for the initialization and run directory."""

from ultralytics import YOLO

from scripts.math_split import DST, ROOT, RUN, keys

if __name__ == "__main__":
    assert set(keys("cold")) <= set(keys("full"))
    for split in ["full", "val"]:
        assert (DST / f"{split}.txt").read_text().splitlines() == [
            f"./images/{k}.jpg" for k in keys(split)
        ]
    target = RUN.parent / "stage2" / "official"
    if target.exists():
        raise FileExistsError(target)
    YOLO(ROOT / "models/yolo11s.pt").train(
        data=str(DST / "full.yaml"),
        epochs=16,
        imgsz=896,
        batch=4,
        nbs=8,
        device="mps",
        optimizer="AdamW",
        lr0=0.00032,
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
        patience=6,
        workers=0,
        plots=False,
        cache="ram",
        save_period=4,
        project=str(target.parent),
        name=target.name,
    )
