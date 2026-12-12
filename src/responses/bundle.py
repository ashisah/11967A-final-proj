"""Build a self-contained GPU upload package with development data only."""
import argparse
import io
import json
import tarfile
from pathlib import Path

from ..common import ROOT, sha256, write_json
from .data import load_response_split, read_config, source_fingerprint


def specialist_update():
    from .specialists import configurations, partition_audit
    counts = partition_audit(configurations())
    cfg = read_config()
    paths = sorted((ROOT / "src/responses").glob("*.py")) + sorted((ROOT / "configs/responses").glob("*.json"))
    paths += [ROOT / name for name in ["scripts/run_specialists_sequential.sh", "tests/test_specialists.py", "reports/specialist_training.md"]]
    manifest = {"version": "harborlight-specialists-sequential-v1", "source": source_fingerprint(),
                "files_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in paths},
                "required_dataset_manifest_sha256": sha256(ROOT / cfg["output_dir"] / "manifest.json"),
                "counts": counts, "test_included": False, "model_weights_included": False,
                "requires_existing_generalist_project": True}
    output = ROOT / "artifacts/harborlight-specialists-sequential-v1.tar.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        content = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        item = tarfile.TarInfo("SPECIALISTS_BUNDLE_MANIFEST.json")
        item.size = len(content)
        archive.addfile(item, io.BytesIO(content))
    summary = {"path": str(output.relative_to(ROOT)), "sha256": sha256(output), "bytes": output.stat().st_size,
               "files": len(paths), "test_included": False, "counts": counts}
    write_json(output.with_suffix(output.suffix + ".json"), summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specialists-update", action="store_true", help="Small update for the existing GPU training project")
    args = parser.parse_args()
    if args.specialists_update:
        specialist_update()
        return
    cfg = read_config()
    load_response_split("train", cfg)
    load_response_split("validation", cfg)
    training = json.loads((ROOT / "configs/responses/generalist_lora.v1.json").read_text())
    paths = [ROOT / p for p in ["src/__init__.py", "src/common.py", "src/data_access.py", "requirements-responses.txt", "configs/data.json", "configs/intents.json", "data/splits/manifest.json", "scripts/setup_response_gpu.sh", "scripts/run_generalist.sh", "tests/test_responses.py", "reports/generalist_training.md"]]
    paths += sorted((ROOT / "src/responses").glob("*.py"))
    paths += sorted((ROOT / "configs/responses").glob("*.json"))
    paths += sorted(p for p in (ROOT / cfg["output_dir"]).iterdir() if p.is_file())
    paths += sorted(p for p in (ROOT / training["tokenizer_cache"]).iterdir() if p.is_file())
    files = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    if any("heldout_test" in p or p.startswith("data/raw/") for p in files):
        raise RuntimeError("Forbidden test/raw data in GPU package")
    manifest = {"dataset_version": cfg["dataset_version"], "source": source_fingerprint(), "files_sha256": files,
                "test_included": False, "model_weights_included": False,
                "setup": "bash scripts/setup_response_gpu.sh", "pilot": "bash scripts/run_generalist.sh pilot", "training": "bash scripts/run_generalist.sh train"}
    output = ROOT / "artifacts" / f"{cfg['dataset_version']}-generalist.tar.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname="harborlight-generalist/" + str(path.relative_to(ROOT)), recursive=False)
        content = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        item = tarfile.TarInfo("harborlight-generalist/BUNDLE_MANIFEST.json")
        item.size = len(content)
        archive.addfile(item, io.BytesIO(content))
    summary = {"path": str(output.relative_to(ROOT)), "sha256": sha256(output), "bytes": output.stat().st_size,
               "files": len(paths), "test_included": False, "dataset_version": cfg["dataset_version"]}
    write_json(output.with_suffix(output.suffix + ".json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
