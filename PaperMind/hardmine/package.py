"""Package only experiment code, incremental weights and numerical results."""

import hashlib
from zipfile import ZIP_DEFLATED, ZipFile

from hardmine import BASE
from scripts.math_split import ROOT


def package():
    files = [
        *sorted((ROOT / "hardmine").glob("*.py")),
        ROOT / "tests/test_hardmine.py",
        *sorted((ROOT / "reports").glob("标注审计*.md")),
        ROOT / "reports/hardmine_plots.py",
        *sorted((ROOT / "reports").glob("hardmine-*.png")),
    ]
    files.extend(
        BASE / k
        for k in [
            "sealed.json",
            "validation.json",
            "metrics.csv",
            "intervals.json",
            "audit.json",
            "copies.json",
            "copies.csv",
            "review.csv",
            "slot-shifts.json",
            "pool.json",
            "external.json",
            "full.json",
            "val.json",
            "test.json",
            "test-strata.json",
            "replay.json",
        ]
    )
    for d in sorted(BASE.glob("*/done.json")):
        files.extend(
            sorted(
                p
                for p in d.parent.glob("*")
                if p.suffix in {".pt", ".json"} and p.name != "negatives.json"
            )
        )
    names = {p.relative_to(ROOT).as_posix(): p for p in files}
    assert len(files) == len(names) and sum(v.endswith(".pt") for v in names) == 13
    assert all(
        "/prepared/" not in v
        and "/extra/" not in v
        and "/ocr/" not in v
        and not v.endswith((".jpg", ".parquet", ".npz"))
        for v in names
    )
    target = BASE / "PaperMind-hardmine.zip"
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for k, p in names.items():
            z.write(p, k)
        z.writestr(
            "SHA256SUMS",
            "".join(
                hashlib.sha256(p.read_bytes()).hexdigest() + "  " + k + "\n"
                for k, p in names.items()
            ),
        )
        z.writestr(
            "使用说明.txt",
            "本包是 PaperMind 三折版的增量，包含 13 份新权重、源码、协议和汇总结果。需要原工程、旧权重及环境。先阅读 reports/标注审计与困难负样本结果.md。未包含原图、逐页预测、OCR 内容、翻拍示例或旧版模型。报告中的本地示例链接仅在原工作区可用。完整复现需使用协议中的原数据。\n",
        )
    with ZipFile(target) as z:
        assert z.testzip() is None
        assert all(
            hashlib.sha256(z.read(k)).digest()
            == hashlib.sha256(p.read_bytes()).digest()
            for k, p in names.items()
        )
    print(len(files), target.stat().st_size)


if __name__ == "__main__":
    package()
