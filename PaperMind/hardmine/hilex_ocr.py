"""Prepare held-out external OCR independently of its annotations."""

import sys

from hardmine import BASE
from papermind.ocr import main

if __name__ == "__main__":
    worker = int(sys.argv[1])
    out = BASE / "hocr"
    files = sorted((BASE / "hilex").glob("*.jpg"))[worker::3]
    files = [str(p) for p in files if not (out / (p.stem + ".json")).exists()]
    if files:
        sys.argv = ["ocr", "--visual", "--out", str(out), *files]
        main()
