"""Package the chosen full-validation launcher without changing the screened code."""
import io
import json
import tarfile

from src.common import ROOT, sha256, write_json


def main():
    paths = ["experiments/response_icl/full_validation.py", "experiments/response_icl/package_full.py",
             "scripts/run_response_icl_full.sh", "tests/test_full_response_icl.py", "reports/response_icl_full.md"]
    screened = json.loads((ROOT / "results/responses/icl_gpu/screen-v1/suite.json").read_text())
    manifest = {"version": "harborlight-response-icl-full-v1",
                "files_sha256": {name: sha256(ROOT / name) for name in paths},
                "required_files_sha256": screened["source_sha256"],
                "screen_fingerprint": screened["fingerprint"],
                "test_data_included": False, "model_weights_included": False}
    output = ROOT / "artifacts/harborlight-response-icl-full-v1.tar.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for name in paths:
            archive.add(ROOT / name, arcname=name, recursive=False)
        contents = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        info = tarfile.TarInfo("RESPONSE_ICL_FULL_BUNDLE_MANIFEST.json")
        info.size = len(contents)
        archive.addfile(info, io.BytesIO(contents))
    summary = {"path": str(output), "sha256": sha256(output), "bytes": output.stat().st_size,
               "files": len(paths), "test_data_included": False, "existing_screen_files_changed": False}
    write_json(output.with_suffix(output.suffix + ".json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
