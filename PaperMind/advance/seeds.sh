#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
for seed in 42 73 137; do
 "$py" -u -m advance.reader both-$seed layout-$seed pair-$seed zh-$seed
 "$py" -u -m advance.evaluate reader original "$seed"
done
"$py" -u -m advance.evaluate reader original 42 73 137
