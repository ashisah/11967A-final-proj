#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/models/hf-home}"
export PYTHONUNBUFFERED=1
exec .venv-responses/bin/python -u -m experiments.response_icl.full_validation "$@"
