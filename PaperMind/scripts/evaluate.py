"""Re-evaluate the local bundle on development samples only."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

from papermind.document import digest, sha
from papermind.pipeline import HEAD, LABELS, LAYOUT, MODELS, ROOT, verify


def inspect_snapshot(doc):
    matched = 0
    exact = 0
    attached = 0
    rows = json.loads((ROOT / "configs/lines.json").read_text())
    hashes = {
        r["hash"]: r["key"]
        for r in json.loads((ROOT / "data/layout/manifest.json").read_text())
        if r["split"] == "val"
    }
    for p in doc.pages:
        key = hashes[p.original.sha256]
        lookup = {
            tuple(tuple(pt) for pt in row["quad"]): row["text"]
            for row in rows
            if row["page"] == key
        }
        for n in p.nodes:
            if n.kind == "text_line" and n.quad in lookup:
                matched += 1
                if lookup[n.quad] == n.text:
                    exact += 1
                    attached += int(n.status == "accepted")
    return {
        "pages": len(doc.pages),
        "nodes": Counter(n.kind for p in doc.pages for n in p.nodes),
        "edges": len(doc.edges),
        "lineStatus": Counter(
            n.status for p in doc.pages for n in p.nodes if n.kind == "text_line"
        ),
        "referenceCropsLocated": matched,
        "exactLocated": exact,
        "exactAndAccepted": attached,
        "bundleId": doc.provenance.bundleId,
        "wallSeconds": doc.attributes["wallSeconds"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    base = ROOT / "artifacts"
    model = YOLO(LAYOUT)
    metrics = model.val(
        data=str(ROOT / "data/layout/dataset.yaml"),
        imgsz=1280,
        batch=4,
        workers=0,
        split="val",
        device=args.device,
        plots=False,
        project=str(base),
        name="replay",
        exist_ok=True,
    )
    layout = {
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "classes": {
            name: {
                "AP50": float(metrics.box.ap50[i]),
                "recall": float(metrics.box.r[i]),
                "precision": float(metrics.box.p[i]),
            }
            for i, name in enumerate(LABELS)
        },
    }
    rec = json.loads((base / "recognition/history.json").read_text())
    report = {
        "scope": "development only",
        "layout": layout,
        "ocrBefore": rec["steps"][0],
        "ocrAfter": rec["best"],
        "ocrReload": json.loads((base / "recognition/reload.json").read_text()),
    }
    if args.snapshot:
        doc = verify(args.snapshot)
        if doc.provenance.modelHashes != {
            k: sha(p) for k, p in {**MODELS, "recognitionHead": HEAD}.items()
        }:
            raise ValueError("Snapshot and current weights differ")
        report["snapshot"] = inspect_snapshot(doc)
    paths = [
        *MODELS.values(),
        HEAD,
        ROOT / "data/layout/manifest.json",
        ROOT / "configs/lines.json",
        ROOT / "artifacts/layout/args.yaml",
        ROOT / "models/sha256.txt",
        ROOT / "pyproject.toml",
        *ROOT.glob("requirements*.txt"),
        *(ROOT / "papermind").glob("*.py"),
        *(ROOT / "scripts").glob("*.py"),
    ]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    report["version"] = digest(hashes)
    report["hashes"] = hashes
    (base / "baseline.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    print(json.dumps({k: v for k, v in report.items() if k != "hashes"}, indent=2))


if __name__ == "__main__":
    main()
