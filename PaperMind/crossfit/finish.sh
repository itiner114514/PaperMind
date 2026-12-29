#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
path=artifacts/crossfit
mkdir -p logs
if [[ ! -e $path/sealed.json ]]; then
  $py -u -m crossfit.ink dev
  $py -u -m crossfit.sources dev plain pointer grid
  $py -u -m crossfit.rank independent ink detector single edges hybrid >logs/crossfit-ranking.log
  while [[ $(find "$path/pred/detail" -name "*.json" 2>/dev/null | wc -l) -lt 416 ]]; do
    if [[ ! -f "$path/detail/done.json" ]];then echo "Detail not trained";exit 1;fi
    $py -u -m crossfit.detail dev
  done
  $py -u -m crossfit.evaluate lock
fi
if [[ ! -e $path/val.json ]];then $py -u -m crossfit.evaluate val;fi
$py -c 'from crossfit.evaluate import check;check()'
.ocr/bin/python -m crossfit.decode test >logs/crossfit-ocr-test.log
$py -u -m crossfit.ink test
$py -u -m crossfit.vision test >logs/crossfit-vision-test.log
$py -u -m crossfit.sources test plain pointer grid
$py -u -m crossfit.detail test
for split in test full; do
  if [[ ! -e $path/$split.json ]];then $py -u -m crossfit.evaluate "$split";fi
done
$py -u -m crossfit.audit
$py -u -m crossfit.diagnose
for setting in free free_plus one; do
  if [[ ! -e $path/demo-$setting/document.json ]]; then
    $py -m crossfit.parse data/dev/031.jpg --policy "$setting" --out "$path/demo-$setting"
  fi
  $py -m papermind verify "$path/demo-$setting/document.json"
done
$py -m pytest -q
