#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
while kill -0 "$1" 2>/dev/null; do sleep 10; done
test -s artifacts/advance/pseudo.json
"$py" -u -m advance.transfer transfer repeat pseudo
