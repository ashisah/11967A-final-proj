"""Checkpoint discovery, durable writes, and crash-safe experiment recovery."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

from .common import digest, sha256


def suite_configuration(cfg, shot_counts):
    return {"base_config": cfg, "shot_counts": list(shot_counts),
            "selection_metric": "validation macro-F1, then invalid rate, then config name"}


def find_latest_suite(root, cfg, shot_counts):
    """Only reuse the same model, scope, configuration, and experiment grid."""
    expected = suite_configuration(cfg, shot_counts)
    candidates = sorted(Path(root).glob("*/suite.json"), key=lambda p: (p.stat().st_mtime_ns, p.parent.name), reverse=True)
    for path in candidates:
        if (path.parent / "abandoned.json").exists():
            continue
        try:
            saved = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot inspect existing suite {path}; refusing to silently start over") from exc
        if saved == expected:
            return path.parent
    return None


@contextmanager
def suite_lock(path):
    """The OS releases this lock after a crash; stale PID text is harmless."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".suite.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is already running this suite: {path}") from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps({"pid": os.getpid()}))
            handle.flush()
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def inspect_predictions(path, expected_ids=None):
    """Read-only inspection. A torn FINAL write is reported, never counted."""
    path = Path(path)
    result = {"saved_predictions": 0, "last_example_id": None, "torn_tail": False, "valid_bytes": 0}
    if not path.exists():
        return result
    size = path.stat().st_size
    with path.open("rb") as handle:
        while handle.tell() < size:
            line = handle.readline(size - handle.tell())
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if handle.tell() != size or line.endswith(b"\n"):
                    raise ValueError(f"Corrupt prediction checkpoint: {path}")
                result["torn_tail"] = True
                break
            index = result["saved_predictions"]
            if expected_ids is not None and (index >= len(expected_ids) or row.get("example_id") != expected_ids[index]):
                raise ValueError(f"Checkpoint IDs differ from the frozen evaluation order: {path}")
            result["saved_predictions"] += 1
            result["last_example_id"] = row.get("example_id")
            result["valid_bytes"] = handle.tell()
    return result


def read_checkpoint(path):
    """Preserve and repair a torn final write; retain every intact record."""
    path = Path(path)
    info = inspect_predictions(path)
    if not path.exists():
        return []
    if info["torn_tail"]:
        with path.open("rb") as handle:
            handle.seek(info["valid_bytes"])
            tail = handle.read()
        backup = path.with_name(path.name + ".torn-" + digest(tail.hex())[:16] + ".bin")
        if not backup.exists():
            with backup.open("xb") as handle:
                handle.write(tail)
                handle.flush()
                os.fsync(handle.fileno())
        with path.open("r+b") as handle:
            handle.truncate(info["valid_bytes"])
            handle.flush()
            os.fsync(handle.fileno())
    if path.stat().st_size:
        with path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            newline_missing = handle.read(1) != b"\n"
        if newline_missing:
            with path.open("ab") as handle:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def append_checkpoint(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def verify_resume(snapshot_path, saved, fingerprint, cfg, scope, example_ids, source, split_hash):
    """An explicitly audited migration binds OLD and NEW exact fingerprints.

    This never ignores source changes globally. Future edits require a new
    reviewed compatibility record or a fresh experiment directory.
    """
    if saved["fingerprint"] == fingerprint:
        return None
    path = Path(snapshot_path).with_name("resume_compatibility.json")
    if path.exists():
        migration = json.loads(path.read_text())
        same_inputs = (saved["config"] == cfg and saved["scope"] == scope and saved["example_ids"] == example_ids)
        if (same_inputs and migration["from_fingerprint"] == saved["fingerprint"]
                and migration["to_fingerprint"] == fingerprint
                and migration["original_snapshot_sha256"] == sha256(snapshot_path)
                and migration["to_code"] == source and migration["split_manifest_sha256"] == split_hash):
            return migration
    raise ValueError("Resume rejected: code, configuration, prompt, or inputs have changed")


def suite_progress(path):
    """Summarize every expected stage without creating a model or editing data."""
    path = Path(path)
    spec = json.loads((path / "suite.json").read_text())
    keys = [f"zero_{fmt}_generate" for fmt in ["labels", "definitions", "grouped"]]
    keys += [f"few_{shots}_{method}_generate" for shots in spec["shot_counts"]
             for method in ["balanced_random", "balanced_similarity"]]
    keys += ["zero_selected_score", "few_selected_score"]
    snapshots = {p.parent.name: json.loads(p.read_text()) for p in path.glob("*/run.json")}
    expected = len(next(iter(snapshots.values()))["example_ids"]) if snapshots else None
    stages = []
    for key in keys:
        saved = snapshots.get(key)
        info = inspect_predictions(path / key / "predictions.jsonl", saved["example_ids"] if saved else None)
        count = len(saved["example_ids"]) if saved else expected
        manifest_path = path / key / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        complete = (count is not None and info["saved_predictions"] == count and manifest.get("status") == "complete")
        stages.append({"configuration": key, "expected_predictions": count, **info,
                       "status": "complete" if complete else "needs_finalization" if count and info["saved_predictions"] == count else "partial" if info["saved_predictions"] else "not_started",
                       "next_prediction": info["saved_predictions"] + 1 if count and info["saved_predictions"] < count else None,
                       "next_example_id": saved["example_ids"][info["saved_predictions"]] if saved and info["saved_predictions"] < len(saved["example_ids"]) else None})
    return {"suite_directory": str(path), "completed_configurations": sum(r["status"] == "complete" for r in stages),
            "total_configurations": len(keys), "saved_predictions": sum(r["saved_predictions"] for r in stages),
            "total_predictions": expected * len(keys) if expected is not None else None, "stages": stages}
