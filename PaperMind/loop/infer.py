"""Run one released feedback-loop model locally, without a server or annotation database."""

import argparse
import json
from pathlib import Path

from loop.common import TAGS, paths
from loop.engine import Engine
from papermind.pipeline import LABELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", choices=TAGS, default="F2")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists. Choose a new JSON path.")
    if not args.image.is_file():
        parser.error("Input image not found.")
    for f in paths(args.model):
        if not f.is_file():
            parser.error(f"Extract the {args.model} weights first. Missing {f}")
    engine = Engine()
    try:
        result = engine.parse(args.model, args.image.resolve())
    finally:
        engine.close()
    result["labels"] = LABELS
    result["box_format"] = ["x1", "y1", "x2", "y2", "confidence", "class_id"]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(args.model, len(result["boxes"]), "regions,", len(result["lines"]), "OCR lines")


if __name__ == "__main__":
    main()
