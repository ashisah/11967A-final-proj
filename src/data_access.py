"""Model-selection code can load only train and validation by default."""
import json

from .common import ROOT, read_jsonl, sha256


def load_split(name):
    if name not in {"train", "validation"}:
        raise ValueError("Development access is restricted to train/validation. The test set is reserved for final evaluation after step 14.")
    manifest = json.loads((ROOT / "data/splits/manifest.json").read_text())
    spec = manifest["files"][name]
    path = ROOT / spec["path"]
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Frozen {name} split checksum mismatch")
    return read_jsonl(path)
