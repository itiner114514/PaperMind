#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
if [ ! -x .venv/bin/python ] || ! curl --noproxy '*' -fsS --max-time 4 http://127.0.0.1:18081/health >/dev/null || ! curl --noproxy '*' -fsS --max-time 4 http://127.0.0.1:18082/health >/dev/null; then
  echo "请先双击同目录的「启动闭环.command」，等工作台打开后再双击本文件。"
  exit 1
fi
if [ ! -f artifacts/loop/human-protocol.json ];then
  .venv/bin/python -m loop.human
fi
.venv/bin/python -m loop.human_sheet
if ! curl --noproxy '*' -fsS --max-time 4 http://127.0.0.1:18083/health 2>/dev/null | grep -q 'box-action-v1'; then
  .venv/bin/python -m uvicorn loop.timing:app --host 127.0.0.1 --port 18083 >.loop-private/timing.log 2>&1 &
  pid=$!
  trap 'kill "$pid" 2>/dev/null || true' EXIT
  for n in {1..50}; do
    if curl --noproxy '*' -fsS --max-time 1 http://127.0.0.1:18083/health 2>/dev/null | grep -q 'box-action-v1';then break;fi
    sleep .2
  done
  kill -0 "$pid"
fi
curl --noproxy '*' -fsS --max-time 4 http://127.0.0.1:18083/health | grep -q box-action-v1
open 'http://127.0.0.1:18083/'
if [ -n "${pid:-}" ];then wait "$pid";fi
