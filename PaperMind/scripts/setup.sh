#!/usr/bin/env bash
# Run in a clean Python 3.11 + uv environment. Only pinned public assets.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models vendor logs artifacts
for env in .venv .ocr; do
    if [[ ! -x "$env/bin/python" ]]; then uv venv --python 3.11 "$env"; fi
done
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .ocr/bin/python -r requirements-ocr.txt
fetch_asset() {
    if [[ ! -f "models/$1" ]]; then
        curl --fail --location --retry 3 "$2" -o "models/$1.part"
        mv "models/$1.part" "models/$1"
    fi
}
fetch_asset yolo11s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
fetch_asset PP-OCRv5_mobile_rec_pretrained.pdparams https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv5_mobile_rec_pretrained.pdparams
fetch_asset det.tar https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_mobile_det_infer.tar
fetch_asset PaddleOCR.tar.gz https://codeload.github.com/PaddlePaddle/PaddleOCR/tar.gz/refs/tags/v3.3.2
shasum -a 256 -c models/sha256.txt
tar xf models/det.tar -C models
tar xzf models/PaddleOCR.tar.gz -C vendor --strip-components=1 PaddleOCR-3.3.2/ppocr PaddleOCR-3.3.2/configs/rec/PP-OCRv5 PaddleOCR-3.3.2/LICENSE
