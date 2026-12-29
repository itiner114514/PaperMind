#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
path=artifacts/generalize
if [[ ! -f $path/sealed.json ]]; then "$py" -m generalize.evaluate lock; fi
for tag in high aug standard average; do
  "$py" -m generalize.cache "$tag" test > "logs/generalize-$tag-test.log"
done
for split in val test full; do
  if [[ ! -f $path/$split.json ]]; then "$py" -u -m generalize.evaluate "$split" | tee "logs/generalize-scores-$split.log"; fi
done
"$py" -u -m generalize.audit | tee logs/generalize-audit.log
"$py" -u -m generalize.diagnose | tee logs/generalize-diagnose.log
if [[ ! -d $path/demo ]]; then "$py" -m generalize.parse data/dev/031.jpg --out "$path/demo"; fi
"$py" -m papermind verify "$path/demo/document.json"
"$py" -u -m generalize.benchmark > logs/generalize-benchmark.log
"$py" -m pytest -q
