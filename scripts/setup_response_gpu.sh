#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${RESPONSE_PYTHON_BIN:-python3}"
"$python_bin" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Use Python 3.10–3.12 for the pinned GPU stack"'
command -v nvidia-smi >/dev/null
nvidia-smi
"$python_bin" -m venv .venv-responses
.venv-responses/bin/python -m pip install --upgrade pip
.venv-responses/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv-responses/bin/python -m pip install -r requirements-responses.txt
.venv-responses/bin/python -m pip check
.venv-responses/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: check the NVIDIA driver/runtime"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), "bf16:", torch.cuda.is_bf16_supported())'
.venv-responses/bin/python -m pip freeze > requirements-responses.installed.txt
TOKENIZERS_PARALLELISM=false .venv-responses/bin/python -m src.responses.train audit
TOKENIZERS_PARALLELISM=false .venv-responses/bin/python -m unittest discover -s tests -p 'test_responses.py' -v
