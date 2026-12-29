#!/bin/bash
# Run in a separate PaperMind tree containing the V7 prerequisites but no artifacts/advance.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
"$py" -m advance.encoder_fetch
"$py" -m advance.zh full val
"$py" -m advance.teacher
"$py" -m advance.pseudo
"$py" -u -m advance.transfer transfer repeat pseudo
"$py" -u -m advance.evaluate original
bash advance/observe.sh
"$py" -c 'from advance.regions import prepare; prepare()'
bash advance/seeds.sh
bash advance/rt_fetch.sh
bash advance/post.sh
"$py" -m pytest -q tests/test_advance.py
"$py" -u -m advance.final seal val full test intervals
"$py" reports/advance_review.py
