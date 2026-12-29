#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")/../PaperMind"
exec .venv/bin/python -u -m loop.start --classroom
