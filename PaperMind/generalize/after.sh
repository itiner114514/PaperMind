#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
root=artifacts/generalize
for tag in "$@"; do
  while [[ ! -s "$root/$tag/done.json" ]]; do
    if [[ -n "${TRAIN_PID:-}" ]] && ! kill -0 "$TRAIN_PID" 2>/dev/null; then
      echo "Detector stopped before $tag completed"
      exit 1
    fi
    sleep 10
  done
  date
  for split in val full; do
    "$py" -u -m generalize.cache "$tag" "$split" >"logs/generalize-$tag-$split.log" 2>&1 || { tail -c 1200 "logs/generalize-$tag-$split.log"; exit 1; }
  done
  date
  if [[ ! -e "$root/graph-$tag" ]]; then
    "$py" -u -m generalize.learn "$tag" >"logs/generalize-graph-$tag.log" 2>&1 || { tail -c 1200 "logs/generalize-graph-$tag.log"; exit 1; }
  fi
  "$py" -c "import json;assert len(json.load(open('$root/graph-$tag/net42.json')))==18"
  date
  "$py" -u -m generalize.evaluate dev --tag "$tag" | tee "logs/generalize-dev-$tag.log"
done
