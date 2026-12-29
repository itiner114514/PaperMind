#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
for name in "$@"; do
  date
  echo "$name"
  .venv/bin/python -u -m generalize.detector "$name" > "logs/generalize-$name.log" 2>&1 || { tail -c 2000 "logs/generalize-$name.log"; exit 1; }
done
date
