#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
.ocr/bin/python -u -m crossfit.decode dev >logs/crossfit-decode.log 2>&1
.venv/bin/python -u -m crossfit.lines compose plain ptr0 ptr1 ptr2 >logs/crossfit-lines.log 2>&1 &
linepid=$!
.venv/bin/python -u -m crossfit.vision dev >logs/crossfit-vision.log 2>&1
.venv/bin/python -u -m crossfit.dense dense dense0 dense1 dense2 >logs/crossfit-dense.log 2>&1
wait "$linepid"
