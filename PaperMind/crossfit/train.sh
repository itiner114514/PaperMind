#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p logs
for i in 0 1 2; do
  date
  .venv/bin/python -u -m crossfit.folds "$i" >logs/crossfit-yolo"$i".log 2>&1 || { tail -c 1700 logs/crossfit-yolo"$i".log; exit 1; }
  tail -1 logs/crossfit-yolo"$i".log
done
date
