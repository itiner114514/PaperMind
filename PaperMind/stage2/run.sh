#!/usr/bin/env bash
# Run individual stages from a clean working copy with the previous comparison available.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
work=artifacts/stage2
mkdir -p "$work" logs
case "${1:-}" in
  detector)
    "$py" -m stage2.official ;;
  proposals)
    "$py" -m stage2.cache cold 896 holdout
    for size in 1280 704 1024 800; do "$py" -m stage2.cache base "$size" val; done ;;
  train)
    "$py" -m stage2.train mixed --seeds 42 73 101
    for group in holdout in_sample; do "$py" -m stage2.train "$group"; done
    "$py" -m stage2.ablation ;;
  experiments)
    "$py" -m stage2.validation raw base:896 base:800 base:1024 base:1280 base:704
    for phase in trials sweep; do
      "$py" -m stage2.plan "$phase"
      "$py" -m stage2.evaluate dev --spec "$work/$phase.json"
    done ;;
  compare)
    "$py" -m stage2.cache official 896 val --device mps
    "$py" -m stage2.plan official
    "$py" -m stage2.evaluate dev --spec "$work/official-dev.json" ;;
  lock)
    "$py" -m stage2.select
    "$py" -m stage2.evaluate freeze ;;
  val)
    "$py" -m stage2.evaluate val ;;
  test|full)
    "$py" -m stage2.replay "$1"
    "$py" -m stage2.evaluate "$1" ;;
  verify)
    "$py" -m stage2.audit
    "$py" -m stage2.diagnose
    "$py" -m stage2.benchmark
    "$py" -m stage2.figures
    "$py" -m pytest -q ;;
  *) echo 'Use detector, proposals, train, experiments, compare, lock, val, test, full or verify' >&2; exit 2 ;;
esac
