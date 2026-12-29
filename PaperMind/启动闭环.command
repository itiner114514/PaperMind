#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
if ! [[ -x .venv/bin/python && -x .ocr/bin/python && -x .lsenv/bin/label-studio ]]; then
  for spec in '.venv api' '.ocr ocr' '.lsenv label-studio';do
    read -r env lock <<< "$spec"
    if [[ ! -x "$env/bin/python" ]]; then uv venv --python 3.11 "$env"; fi
    uv pip install --python "$env/bin/python" -r "loop/$lock.lock"
  done
fi
exec .venv/bin/python -m loop.start
