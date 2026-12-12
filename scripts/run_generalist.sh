#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-pilot}"
if [[ "$mode" != "pilot" && "$mode" != "train" ]]; then
  echo "Usage: bash scripts/run_generalist.sh {pilot|train} [--resume RUN_DIRECTORY] [--hourly-rate USD_PER_HOUR]" >&2
  exit 2
fi
if [[ $# -gt 0 ]]; then shift; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/models/hf-home}"
export PYTHONUNBUFFERED=1
exec .venv-responses/bin/python -m src.responses.train "$mode" "$@"
