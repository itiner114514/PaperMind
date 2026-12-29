import argparse
import json
from collections import Counter
from pathlib import Path

from .document import Document
from .pipeline import HEAD, LAYOUT, parse, verify


def main():
    parser = argparse.ArgumentParser(description="PaperMind local exam recognition")
    sub = parser.add_subparsers(dest="command", required=True)
    infer = sub.add_parser("parse")
    infer.add_argument("images", nargs="+", type=Path)
    infer.add_argument(
        "--out", required=True, type=Path, help="A new private snapshot folder"
    )
    infer.add_argument("--device", default="cpu")
    infer.add_argument("--confidence", type=float, default=0.25)
    infer.add_argument("--bundle", choices=["cold-v1", "cold-c", "full-v1", "full-c"])
    infer.add_argument("--layout", type=Path, default=LAYOUT)
    infer.add_argument("--head", type=Path, default=HEAD)
    infer.add_argument(
        "--base-ocr", action="store_true", help="Use the unadapted recognition head"
    )
    check = sub.add_parser("verify")
    check.add_argument("snapshot", type=Path)
    sub.add_parser("schema")
    args = parser.parse_args()
    if args.command == "schema":
        print(json.dumps(Document.model_json_schema(), indent=2))
        return
    if args.command == "verify":
        doc = verify(args.snapshot)
    else:
        doc = parse(
            args.images,
            args.out,
            args.layout,
            None if args.base_ocr else args.head,
            args.device,
            args.confidence,
            args.bundle,
        )
    print(
        json.dumps(
            {
                "snapshotId": doc.snapshotId,
                "pages": len(doc.pages),
                "nodes": Counter(n.kind for p in doc.pages for n in p.nodes),
                "edges": len(doc.edges),
                "lines": Counter(
                    n.status
                    for p in doc.pages
                    for n in p.nodes
                    if n.kind == "text_line"
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
