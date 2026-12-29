"""Re-run saved weights from image crops, without the training feature cache."""

import json

import cv2
from rapidfuzz.distance import Levenshtein

from papermind.ocr import ROOT, Recognizer

if __name__ == "__main__":
    out = ROOT / "artifacts/recognition"
    val = json.loads((out / "best.json").read_text())
    images = [cv2.imread(str(ROOT / "data/rec" / (r["id"] + ".png"))) for r in val]
    rec = Recognizer(out / "best.pdparams")
    predictions = rec.predict(images)
    same = sum(
        text == row["prediction"]
        for (text, _), row in zip(predictions, val, strict=True)
    )
    acc = sum(t == r["truth"] for (t, _), r in zip(predictions, val)) / len(val)
    cer = sum(
        Levenshtein.distance(t, r["truth"]) for (t, _), r in zip(predictions, val)
    ) / sum(len(r["truth"]) for r in val)
    report = {"count": len(val), "identical": same, "accuracy": acc, "cer": cer}
    (out / "reload.json").write_text(json.dumps(report, indent=2))
    print(report)
    if same != len(val):
        raise SystemExit("Reloaded predictions differ")
