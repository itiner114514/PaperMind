#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
while [[ ! -s artifacts/advance/average/dev.json || ! -s artifacts/advance/original/dev-matched-mean.json ]]; do sleep 15; done
"$py" -m pytest tests/test_advance.py -q
"$py" -u -m advance.final seal val full test intervals
if [[ ! -e artifacts/advance/live-example ]]; then
  "$py" -u -m advance.parse data/math/031.jpg --out artifacts/advance/live-example
fi
