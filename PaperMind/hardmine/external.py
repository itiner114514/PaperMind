"""Acquire a pinned independent English stress set, with file integrity checks."""

import hashlib
import io
import time
import zipfile
from pathlib import Path

import requests

from hardmine import BASE
from scripts.math_split import read

REV = "3bb962636c14b2630d308a77df2b3f5b768bb434"
DEST = BASE / "hilex"


def download(url):
    for wait in [1, 2, 4]:
        try:
            r = requests.get(url, timeout=100)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            time.sleep(wait)
    raise RuntimeError(url)


def verify(blob, ref):
    if hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() != ref:
        raise ValueError("Git blob differs")


def fetch():
    DEST.mkdir(exist_ok=True)
    tree = BASE / "hilex-tree.json"
    if not tree.exists():
        tree.write_bytes(
            download(
                f"https://api.github.com/repos/HiLEx-DLA/HiLEx/git/trees/{REV}?recursive=1"
            )
        )
    t = read(tree)
    assert t["sha"] == REV and not t["truncated"]
    prefix = "HiLEx_Coco_Format/test/"
    source = {v["path"]: v["sha"] for v in t["tree"] if v["path"].startswith(prefix)}
    ann = BASE / "hilex-test.json"
    if not ann.exists():
        ann.write_bytes(
            download(
                f"https://raw.githubusercontent.com/HiLEx-DLA/HiLEx/{REV}/{prefix}_annotations.coco.json"
            )
        )
    verify(ann.read_bytes(), source[prefix + "_annotations.coco.json"])
    images = read(ann)["images"]
    if not all((DEST / f"h{v['id']:03}.jpg").exists() for v in images):
        archive = zipfile.ZipFile(
            io.BytesIO(
                download("https://codeload.github.com/HiLEx-DLA/HiLEx/zip/" + REV)
            )
        )
        for v in images:
            name = prefix + Path(v["file_name"]).name
            data = archive.read("HiLEx-" + REV + "/" + name)
            verify(data, source[name])
            (DEST / f"h{v['id']:03}.jpg").write_bytes(data)
    for v in images:
        verify(
            (DEST / f"h{v['id']:03}.jpg").read_bytes(), source[prefix + v["file_name"]]
        )
    print("HiLEx-DLA/HiLEx verified", len(images))


if __name__ == "__main__":
    fetch()
