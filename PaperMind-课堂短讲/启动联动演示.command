#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
if [[ ! -x ../PaperMind/.venv/bin/python || ! -f ../PaperMind/loop/classroom.py ]]; then
    echo '当前目录旁未找到完整的 PaperMind 环境，已改用离线放映。提交复核任务需要启动本机闭环服务。'
    open -a 'Google Chrome' "$PWD/开始放映.html"
    exit 0
fi
cd ../PaperMind
exec .venv/bin/python -u -m loop.start --classroom
