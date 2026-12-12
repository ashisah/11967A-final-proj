#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/models/hf-home}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/models/metric-matplotlib"
export PYTHONUNBUFFERED=1
.venv-responses/bin/python -u -m experiments.final_test.run "$@"
if [[ " $* " != *" --audit-only "* ]]; then
  .venv-responses/bin/python -u -m experiments.final_test.score
fi
