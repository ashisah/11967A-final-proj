"""Download/verify tokenizer-only assets at the pinned training-model revision."""
import argparse
import json
import ssl
import urllib.request
from pathlib import Path

import certifi

from ..common import ROOT, sha256, write_json

FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json", "generation_config.json"]


def download(cfg):
    target = ROOT / cfg["tokenizer_cache"]
    target.mkdir(parents=True, exist_ok=True)
    lock = target / "provenance.json"
    if lock.exists():
        saved = json.loads(lock.read_text())
        if saved["model_id"] != cfg["model_id"] or saved["revision"] != cfg["tokenizer_revision"]:
            raise ValueError("Tokenizer cache belongs to another revision")
        if all((target / p).exists() and sha256(target / p) == expected for p, expected in saved["sha256"].items()):
            return target
        raise ValueError("Tokenizer asset changed after its checksum was recorded")
    context = ssl.create_default_context(cafile=certifi.where())
    for name in FILES:
        url = f"https://huggingface.co/{cfg['model_id']}/resolve/{cfg['tokenizer_revision']}/{name}"
        request = urllib.request.Request(url, headers={"User-Agent": "harborlight-training/1.0"})
        temporary = target / (name + ".download")
        try:
            with urllib.request.urlopen(request, context=context, timeout=60) as response, temporary.open("wb") as handle:
                while block := response.read(1024 * 1024):
                    handle.write(block)
            temporary.replace(target / name)
        finally:
            temporary.unlink(missing_ok=True)
    write_json(lock, {"model_id": cfg["model_id"], "revision": cfg["tokenizer_revision"], "sha256": {name: sha256(target / name) for name in FILES}}, frozen=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/responses/generalist_lora.v1.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    print(download(cfg))


if __name__ == "__main__":
    main()
