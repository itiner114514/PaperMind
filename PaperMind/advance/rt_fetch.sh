#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dst=artifacts/advance/rt/rtdetr-l.pt
mkdir -p "$(dirname "$dst")"
url=https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt
curl -fLsS --speed-limit 1024 --speed-time 35 --max-time 750 -C - "$url" -o "$dst"
shasum -a 256 "$dst"
