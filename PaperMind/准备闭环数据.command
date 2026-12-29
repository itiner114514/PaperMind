#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ] || [ ! -x .ocr/bin/python ];then
  echo '请先运行启动闭环.command 安装运行环境。'
  exit 1
fi
if [ "$#" -gt 0 ];then
  exec .venv/bin/python -m loop.restore --from-root "$1"
else
  echo '将从 ExamOCRBench 固定版本下载数学卷、核验并缓存特征。若已有本地项目，可把其根目录作为参数。完成后请重启服务。'
  exec .venv/bin/python -m loop.restore --download
fi
