#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tar -xzf artifacts/harborlight-tfidf-router-v1.tar.gz -C "$HOME"
cd "$HOME/harborlight-tfidf-router"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python router.py --self-check
