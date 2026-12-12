"""Package the already-fitted router; never fit a classifier or load test data."""
import json
import shutil
import tarfile
import tempfile
from hashlib import sha256
from pathlib import Path

from router import Router

ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    latest = json.loads((ROOT / "results/validation/tfidf_logreg/latest.json").read_text())
    run = ROOT / latest["path"]
    if file_hash(run / "manifest.json") != latest["manifest_sha256"]:
        raise ValueError("Archived router manifest checksum mismatch")
    original = json.loads((run / "manifest.json").read_text())
    for name in ("model.joblib", "predictions.jsonl", "config.json"):
        if file_hash(run / name) != original["outputs_sha256"][name]:
            raise ValueError(f"Archived router checksum mismatch: {name}")
    if file_hash(ROOT / "data/splits/manifest.json") != original["split_manifest_sha256"]:
        raise ValueError("Router and response split manifests differ")
    from sys import path
    path.insert(0, str(ROOT))
    from src.responses.grounding import INTENT_GROUP
    from src.responses.data import load_response_split
    validation, _ = load_response_split("validation")
    original_predictions = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
    lookup = {r["example_id"]: r for r in validation}
    if set(lookup) != {r["example_id"] for r in original_predictions}:
        raise ValueError("Router and response validation IDs differ")
    checks = []
    for row in original_predictions:
        response_row = lookup[row["example_id"]]
        if row["instruction"] != response_row["instruction"] or row["gold_label"] != response_row["gold_intent"]:
            raise ValueError("Router/response validation row mismatch")
        checks.append({"example_id": row["example_id"], "instruction": row["instruction"],
                       "expected_intent": row["parsed_prediction"], "gold_intent": row["gold_label"]})
    with tempfile.TemporaryDirectory(prefix="harborlight-router-") as directory:
        folder = Path(directory) / "harborlight-tfidf-router"
        folder.mkdir()
        shutil.copy2(Path(__file__).with_name("router.py"), folder / "router.py")
        for source, destination in (("model.joblib", "model.joblib"), ("manifest.json", "training_manifest.json"), ("config.json", "config.json")):
            shutil.copy2(run / source, folder / destination)
        (folder / "intent_to_specialist.json").write_text(json.dumps(INTENT_GROUP, indent=2) + "\n")
        (folder / "validation_check.jsonl").write_text("".join(json.dumps(row) + "\n" for row in checks))
        (folder / "requirements.txt").write_text("".join(f"{package}=={value}\n" for package, value in sorted(original["packages"].items())))
        manifest = {"version": "harborlight-tfidf-router-v1", "router_run_id": latest["run_id"],
                    "packages": original["packages"], "split_manifest_sha256": original["split_manifest_sha256"],
                    "files_sha256": {p.name: file_hash(p) for p in folder.iterdir()},
                    "test_included": False, "refitted": False,
                    "feature_input": "original instruction only; no policy, context, reference, or gold label",
                    "mapping_used_in_features": False}
        (folder / "router_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        router = Router(folder)
        result = router.self_check()
        assert router.route("Where is my refund?")["selected_specialist"] == "refunds"
        output = ROOT / "artifacts/harborlight-tfidf-router-v1.tar.gz"
        output.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output, "w:gz") as archive:
            archive.add(folder, arcname=folder.name)
        summary = {"path": str(output), "sha256": file_hash(output), "bytes": output.stat().st_size, **result}
        output.with_suffix(output.suffix + ".json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
