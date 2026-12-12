"""Response artifact loading, hashing, and strict development split access."""
import json
from pathlib import Path

from ..common import ROOT, digest, read_jsonl, sha256


def read_config(path="configs/responses/data.v1.json"):
    return json.loads((ROOT / path).read_text())


def source_fingerprint():
    paths = sorted((ROOT / "src/responses").glob("*.py")) + sorted((ROOT / "configs/responses").glob("*.json"))
    paths += [ROOT / "requirements-responses.txt", ROOT / "src/common.py", ROOT / "src/data_access.py"]
    files = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    return {"sha256": digest(json.dumps(files, sort_keys=True)), "files": files}


def load_response_split(name, cfg=None):
    if name not in {"train", "validation"}:
        raise ValueError("Response development permits train and validation only; test is final-only after the experiment lock.")
    cfg = cfg or read_config()
    base = ROOT / cfg["output_dir"]
    manifest = json.loads((base / "manifest.json").read_text())
    if manifest["version"] != cfg["dataset_version"] or manifest["seed"] != cfg["seed"]:
        raise ValueError("Response dataset version/seed mismatch")
    if manifest["classification_manifest_sha256"] != sha256(ROOT / "data/splits/manifest.json"):
        raise ValueError("Classification split manifest changed")
    for field in ["policy_file", "contract_file"]:
        path = ROOT / cfg[field]
        if sha256(path) != manifest["inputs_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Response input changed: {field}")
    path = base / f"{name}.jsonl"
    if sha256(path) != manifest["outputs_sha256"][path.name]:
        raise ValueError(f"Response {name} data checksum mismatch")
    return read_jsonl(path), manifest
