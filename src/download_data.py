"""Fetch an immutable upstream revision and verify its recorded checksum."""
import urllib.request
import ssl
import certifi
from datetime import datetime, timezone

from .common import ROOT, config, record_run, sha256, write_json


def main():
    started = datetime.now(timezone.utc)
    cfg = config()
    base = f"https://huggingface.co/datasets/{cfg['dataset_id']}/resolve/{cfg['revision']}"
    outputs = []
    for filename in [cfg["filename"], "README.md"]:
        path = ROOT / "data/raw" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".download")
            request = urllib.request.Request(f"{base}/{filename}", headers={"User-Agent": "fulfillment-intent-course-project/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response, temporary.open("wb") as handle:
                    while block := response.read(1024 * 1024):
                        handle.write(block)
                if filename == cfg["filename"] and cfg["sha256"] and sha256(temporary) != cfg["sha256"]:
                    raise ValueError("Downloaded dataset checksum mismatch")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if filename == cfg["filename"] and cfg["sha256"] and sha256(path) != cfg["sha256"]:
            raise ValueError("Existing dataset checksum mismatch")
        outputs.append(path)
    provenance = {
        "dataset_id": cfg["dataset_id"], "revision": cfg["revision"], "license": cfg["license"],
        "files": {p.name: {"url": f"{base}/{p.name}", "sha256": sha256(p), "bytes": p.stat().st_size} for p in outputs},
        "attribution": "Bitext Innovations, 2024. Hybrid synthetic customer-support dataset.",
    }
    path = ROOT / "data/raw/provenance.json"
    write_json(path, provenance, frozen=True)
    record_run("download", started, outputs + [path])
    print(f"Downloaded/verified {cfg['dataset_id']} @ {cfg['revision']}")
    print(f"CSV SHA-256: {sha256(outputs[0])}")


if __name__ == "__main__":
    main()
