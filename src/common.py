from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAG_NAMES = {
    "M": "morphological_variation", "L": "semantic_variation",
    "B": "basic_syntax", "I": "interrogative", "C": "coordination",
    "N": "negation", "P": "politeness", "Q": "colloquial",
    "W": "offensive_language", "K": "keyword_mode",
    "E": "abbreviations", "Z": "errors_and_typos",
}


def config():
    return json.loads((ROOT / "configs/data.json").read_text())


def intents():
    return json.loads((ROOT / "configs/intents.json").read_text())


def normalized(text):
    """Detection only: preserve raw instruction in every model-facing record."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(path, value, frozen=False):
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", frozen)


def write_text(path, text, frozen=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if frozen and path.exists() and path.read_text() != text:
        raise RuntimeError(f"Refusing to change frozen artifact: {path}. Use a new versioned output directory for a new dataset.")
    if not path.exists() or path.read_text() != text:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)


def write_jsonl(path, rows, frozen=False):
    write_text(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), frozen)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def raw_rows():
    cfg = config()
    path = ROOT / "data/raw" / cfg["filename"]
    expected = cfg["sha256"]
    if expected and sha256(path) != expected:
        raise ValueError("Raw dataset SHA-256 does not match configs/data.json")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"instruction", "intent", "category", "flags", "response"}
        if set(reader.fieldnames or []) != required:
            raise ValueError(f"Unexpected dataset schema: {reader.fieldnames}")
        return [dict(row, example_id=f"bitext-{i:05d}", source_row=i) for i, row in enumerate(reader, 1)]


def code_version():
    paths = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "configs").glob("*.json")) + [ROOT / "requirements.txt"]
    files = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        commit = None
    return {"git_commit": commit, "source_sha256": digest(json.dumps(files, sort_keys=True)), "file_sha256": files}


def record_run(stage, started, outputs):
    now = datetime.now(timezone.utc)
    manifest = {
        "stage": stage, "started_at_utc": started.isoformat(), "ended_at_utc": now.isoformat(),
        "runtime_seconds": (now - started).total_seconds(), "seed": config()["seed"],
        "dataset": config(), "code": code_version(),
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor()},
        "python": sys.version, "packages": {p: version(p) for p in ["numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "certifi"]},
        "model": None, "tokenizer": None, "prompt_template": None,
        "demonstration_selection": None, "training_config": None,
        "not_applicable_reason": "Dataset preparation only; model experiments begin after step 5.",
        "outputs_sha256": {str(Path(p).relative_to(ROOT)): sha256(p) for p in outputs},
    }
    path = ROOT / "results/setup" / f"{now.strftime('%Y%m%dT%H%M%S%fZ')}_{stage}.json"
    write_json(path, manifest)
