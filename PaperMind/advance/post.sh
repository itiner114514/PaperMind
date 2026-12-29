#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
"$py" -u -m advance.compose
"$py" -u -m advance.matched
"$py" -u -m advance.probe faster rt
