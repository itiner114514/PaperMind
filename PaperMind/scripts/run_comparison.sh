#!/usr/bin/env bash
# Run from a clean comparison directory. D0 and both virtualenvs must already exist.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
ocr=.ocr/bin/python
case "${1:-}" in
  prepare)
    "$py" scripts/fetch_parquet.py
    "$py" -m scripts.math_split
    ;;
  layout)
    "$py" -m scripts.train_math
    for part in val train; do
      "$py" -m scripts.cache_layout full "$part" --size 896 --device mps
    done
    ;;
  ocr)
    pids=()
    for rank in 0 1 2 3; do
      "$ocr" -m scripts.cache_lines "$rank" 4 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    "$ocr" -m scripts.decode_math cold dev
    "$ocr" -m scripts.train_math_rec
    "$ocr" -m scripts.decode_math full dev
    ;;
  cold)
    "$py" -m scripts.cache_layout cold train
    "$py" -m scripts.cache_layout cold val
    "$py" -m scripts.train_structure cold
    "$py" -m scripts.select_structure cold
    "$py" -m scripts.compare val --budget cold
    ;;
  full)
    "$py" -m scripts.train_structure full --size 896
    "$py" -m scripts.select_structure full
    "$py" -m scripts.compare val --budget full
    ;;
  test)
    "$py" -m scripts.compare freeze
    "$py" -m scripts.cache_layout cold test --size 1280 --device mps &
    pid=$!
    "$ocr" -m scripts.decode_math cold test
    wait "$pid"
    "$py" -m scripts.cache_layout full test --size 896 --device mps &
    pid=$!
    "$ocr" -m scripts.decode_math full test
    wait "$pid"
    "$py" -m scripts.compare test
    ;;
  *) echo 'Usage: bash scripts/run_comparison.sh prepare|layout|ocr|cold|full|test' >&2; exit 2 ;;
esac
