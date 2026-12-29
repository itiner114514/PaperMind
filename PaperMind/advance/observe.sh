#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
for tag in transfer repeat pseudo; do
 while [[ ! -s artifacts/advance/$tag/done.json ]]; do sleep 10; done
 "$py" -u -m advance.evaluate "$tag"
 if [[ "$tag" = transfer ]]; then
   "$py" -m advance.blend half original transfer
   "$py" -u -m advance.evaluate half
 fi
done
"$py" -m advance.blend average original transfer pseudo
"$py" -m advance.evaluate average
