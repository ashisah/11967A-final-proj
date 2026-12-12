"""Small update for the existing EC2 project; no model weights or test data."""
import io
import json
import tarfile
from pathlib import Path

from src.common import ROOT, sha256, write_json
from src.responses.data import read_config, source_fingerprint


def main():
    paths = sorted((ROOT / "experiments/response_icl").glob("*.py"))
    paths += [ROOT / name for name in ["experiments/__init__.py", "experiments/response_icl/config.v1.json",
              "analysis/local_response_icl.py", "scripts/run_response_icl.sh", "tests/test_gpu_response_icl.py",
              "tests/test_local_response_icl.py", "reports/response_icl.md"]]
    data_cfg = read_config()
    required = [ROOT / name for name in ["src/common.py", "src/responses/data.py", "src/responses/prompting.py",
                "src/responses/grounding.py", "src/responses/train.py", "src/responses/training.py", "requirements-responses.txt"]]
    required += [ROOT / data_cfg["output_dir"] / "manifest.json"]
    manifest = {"version": "harborlight-response-icl-gpu-v1", "files_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in paths},
                "required_files_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in required},
                "training_source_unchanged": source_fingerprint(), "test_included": False, "model_weights_included": False}
    output = ROOT / "artifacts/harborlight-response-icl-gpu-v1.tar.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        contents = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        info = tarfile.TarInfo("RESPONSE_ICL_BUNDLE_MANIFEST.json")
        info.size = len(contents)
        archive.addfile(info, io.BytesIO(contents))
    summary = {"path": str(output), "sha256": sha256(output), "bytes": output.stat().st_size,
               "files": len(paths), "test_included": False}
    write_json(output.with_suffix(output.suffix + ".json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
