"""Portable release verification, image IO and a local snapshot viewer."""

import html
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from papermind.document import sha

ROOT = Path(__file__).resolve().parent
OCR_PYTHON = ROOT / (
    ".ocr/Scripts/python.exe" if os.name == "nt" else ".ocr/bin/python"
)


def manifest(profile):
    info = json.loads((ROOT / "setup/runtime.json").read_text(encoding="utf-8"))
    files = info["files"]
    for name, want in files.items():
        path = ROOT / name
        if not path.is_file() or sha(path) != want:
            raise ValueError("文件缺失或校验不一致，请重新完整解压 " + name)
    return info["policy"], files


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def preview(out):
    from papermind.pipeline import verify

    d = verify(out / "document.json")
    colors = {
        "question": ("#1261ce", "Q"),
        "instruction": ("#9632c3", "I"),
        "response_slot": ("#c84b08", "A"),
    }
    doc = [
        """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>PaperMind · 解析结果</title>
<style>body{background:#eff4f6;color:#173444;font:16px/1.75 system-ui,sans-serif;margin:0 auto;padding:24px;max-width:1000px}
a{color:#005eb8}section{background:white;padding:22px;margin:16px 0;border-radius:12px}img{width:100%;height:auto}
pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}b{margin-right:16px}h1{margin:0 0 12px}h2{font-size:18px}</style>
<h1>PaperMind · 解析结果</h1><b style="color:#1261ce">Q 题目</b><b style="color:#9632c3">I 说明</b><b style="color:#c84b08">A 答题区</b>
<a href="document.json">文档 JSON</a> · <a href="crops/">裁片</a>"""
    ]
    if (out / "parent-candidates.json").exists():
        doc.append(' · <a href="parent-candidates.json">归属候选，待复核</a>')
    for i, page in enumerate(d.pages, 1):
        im = Image.open(out / page.canonical.uri).convert("RGB")
        draw = ImageDraw.Draw(im)
        lw = max(2, im.width // 420)
        nfont = max(12, im.width // 70)
        font = ImageFont.load_default(size=nfont)
        lines = []
        regions = 0
        for node in page.nodes:
            if node.kind == "text_line":
                lines.append(node.text or "")
                continue
            if node.kind not in colors:
                continue
            color, label = colors[node.kind]
            x, y, r, b = node.bbox
            regions += 1
            draw.rectangle((x, y, r, b), outline=color, width=lw)
            txt = f"{label} {node.confidence:.0%}"
            q = max(0, y - nfont - 7)
            draw.rectangle(
                (x, q, x + draw.textlength(txt, font=font) + 9, q + nfont + 6),
                fill=color,
            )
            draw.text((x + 4, q + 1), txt, fill="white", font=font)
        name = f"page-{i:03}.png"
        im.save(out / name)
        doc.append(
            f'<section><h2>第 {i} 页　{regions} 个区域　{len(lines)} 行文字　<a href="{name}">查看大图</a></h2><img src="{name}" alt="第 {i} 页检测结果">'
        )
        if lines:
            doc.append(
                "<details><summary>展开 OCR 文本</summary><pre>"
                + html.escape("\n".join(lines))
                + "</pre></details>"
            )
        doc.append("</section>")
    (out / "index.html").write_text("\n".join(doc) + "</html>", encoding="utf-8")


if __name__ == "__main__":
    preview(Path(sys.argv[1]))
