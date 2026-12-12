#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
score_setup_dir="results/responses/bertscore_setup/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$score_setup_dir"
.venv-responses/bin/python - "$score_setup_dir/before.json" <<'PY'
import json,sys
from importlib.metadata import version
from pathlib import Path
packages=['torch','numpy','transformers','peft','accelerate','huggingface-hub','tokenizers','safetensors']
Path(sys.argv[1]).write_text(json.dumps({p:version(p) for p in packages},indent=2)+'\n')
PY
.venv-responses/bin/python -m pip install --constraint requirements-responses.txt --requirement experiments/bertscore/requirements.txt
.venv-responses/bin/python -m pip check
.venv-responses/bin/python - "$score_setup_dir/before.json" <<'PY'
import json,sys
from importlib.metadata import version
from pathlib import Path
before=json.loads(Path(sys.argv[1]).read_text())
after={p:version(p) for p in before}
assert before==after, f'Core environment versions changed: {before} -> {after}'
print('BERTScore installed; existing training/inference library versions are unchanged.')
PY
.venv-responses/bin/python -m pip freeze > "$score_setup_dir/installed.txt"
