"""Download only an explicitly pinned official GGUF; verify size and SHA-256."""
from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import urllib.request
from pathlib import Path

import certifi

from .common import ROOT, write_json


def model_path(cfg):
    return ROOT / "models" / cfg["name"] / cfg["model"]["filename"]


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_model(cfg):
    spec, path = cfg["model"], model_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run python -m src.download_model --config <config>")
    if path.stat().st_size != spec["size_bytes"] or file_hash(path) != spec["sha256"]:
        raise ValueError(f"Model size/checksum mismatch: {path}")
    return path


def download(cfg):
    spec, path = cfg["model"], model_path(cfg)
    if path.exists():
        return verify_model(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".gguf.part")
    url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{spec['filename']}"
    request = urllib.request.Request(url, headers={"User-Agent": "fulfillment-intent-project/1"})
    ctx = ssl.create_default_context(cafile=certifi.where())
    print(f"Downloading {spec['repository']} ({spec['size_bytes'] / 1e9:.2f} GB)", flush=True)
    with urllib.request.urlopen(request, context=ctx, timeout=120) as response, temporary.open("wb") as output:
        for block in iter(lambda: response.read(8 * 1024 * 1024), b""):
            output.write(block)
    if temporary.stat().st_size != spec["size_bytes"] or file_hash(temporary) != spec["sha256"]:
        raise ValueError(f"Downloaded model failed verification: {temporary}")
    temporary.replace(path)
    write_json(path.parent / "provenance.json", {**spec, "source_url": url, "tokenizer": "Embedded in the verified GGUF; same file hash and revision."})
    print(f"Verified {path}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/llm.json")
    args = parser.parse_args()
    download(json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
