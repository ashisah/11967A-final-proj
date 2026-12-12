from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.common import ROOT, intents, sha256, write_json
from src.recovery import (append_checkpoint, find_latest_suite, inspect_predictions, read_checkpoint,
                          suite_configuration, suite_lock, suite_progress, verify_resume)
from src.run_icl import main, suite, validate_saved_suite


class RecoveryTests(unittest.TestCase):
    def config(self):
        return json.loads((ROOT / "configs/llm.json").read_text())

    def test_latest_discovery_does_not_mix_models_scopes_or_abandoned_runs(self):
        cfg = self.config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, subset, abandoned in [("001", None, False), ("002", 2, False), ("003", None, True)]:
                changed = deepcopy(cfg)
                changed["validation_examples_per_class"] = subset
                path = root / name
                write_json(path / "suite.json", suite_configuration(changed, [1, 2]))
                if abandoned:
                    write_json(path / "abandoned.json", {})
            self.assertEqual(find_latest_suite(root, cfg, [1, 2]), root / "001")
            cfg["seed"] += 1
            self.assertIsNone(find_latest_suite(root, cfg, [1, 2]))

    def test_exact_725_record_recovery_preserves_all_intact_predictions(self):
        ids = [f"validation-{i}" for i in range(1019)]
        prefix = b"".join((json.dumps({"example_id": i}) + "\n").encode() for i in ids[:725])
        tail = b'{"example_id":"validation-725", "unfinished":'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_bytes(prefix + tail)
            inspected = inspect_predictions(path, ids)
            self.assertEqual(inspected["saved_predictions"], 725)
            self.assertTrue(inspected["torn_tail"])
            self.assertEqual(path.read_bytes(), prefix + tail)  # status is read-only
            rows = read_checkpoint(path)
            self.assertEqual(len(rows), 725)
            self.assertEqual(path.read_bytes(), prefix)
            self.assertEqual(next(path.parent.glob("*.torn-*.bin")).read_bytes(), tail)

    def test_interior_corruption_and_wrong_ids_are_not_silently_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            for data in [b'bad\n{"example_id":"a"}\n', b'{"example_id":"a"}\nbad\n']:
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "Corrupt"):
                    read_checkpoint(path)
                self.assertEqual(path.read_bytes(), data)
            path.write_text('{"example_id":"wrong"}\n')
            with self.assertRaisesRegex(ValueError, "frozen evaluation order"):
                inspect_predictions(path, ["expected"])

    def test_final_valid_record_without_newline_is_not_lost(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text('{"example_id":"a"}')
            self.assertEqual(read_checkpoint(path), [{"example_id": "a"}])
            self.assertTrue(path.read_bytes().endswith(b"\n"))

    def test_every_appended_record_is_fsynced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            with patch("src.recovery.os.fsync", wraps=os.fsync) as sync, path.open("a") as handle:
                append_checkpoint(handle, {"example_id": "a"})
                sync.assert_called_once_with(handle.fileno())
            self.assertEqual(json.loads(path.read_text()), {"example_id": "a"})

    def test_lock_prevents_duplicate_writers_and_releases_after_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaises(KeyboardInterrupt):
                with suite_lock(path):
                    with self.assertRaisesRegex(RuntimeError, "already running"):
                        with suite_lock(path):
                            self.fail("Second writer acquired the lock")
                    raise KeyboardInterrupt()
            with suite_lock(path):
                self.assertTrue((path / ".suite.lock").exists())

    def test_compatibility_record_allows_only_the_exact_audited_upgrade(self):
        cfg, ids, source = self.config(), ["a", "b"], {"source_sha256": "new-source"}
        saved = {"fingerprint": "old", "config": cfg, "scope": "validation_full", "example_ids": ids}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_json(path, saved)
            with self.assertRaisesRegex(ValueError, "Resume rejected"):
                verify_resume(path, saved, "new", cfg, "validation_full", ids, source, "split")
            migration = {"from_fingerprint": "old", "to_fingerprint": "new", "original_snapshot_sha256": sha256(path),
                         "to_code": source, "split_manifest_sha256": "split"}
            write_json(path.with_name("resume_compatibility.json"), migration)
            self.assertEqual(verify_resume(path, saved, "new", cfg, "validation_full", ids, source, "split"), migration)
            cases = [("different", cfg, ids, source, "split"), ("new", dict(cfg, seed=99), ids, source, "split"),
                     ("new", cfg, ids[::-1], source, "split"), ("new", cfg, ids, {"source_sha256": "another"}, "split"),
                     ("new", cfg, ids, source, "changed-split")]
            for fp, conf, rows, code, split in cases:
                with self.assertRaisesRegex(ValueError, "Resume rejected"):
                    verify_resume(path, saved, fp, conf, "validation_full", rows, code, split)


class CrashEngine:
    def __init__(self, cfg, fail_after=None):
        self.cfg, self.calls, self.load_seconds, self.fail_after = cfg, 0, 0, fail_after

    def tokenize(self, text):
        return list(text.encode())

    def check_context(self, tokens, budget):
        if len(tokens) + budget > self.cfg["inference"]["context_tokens"]:
            raise ValueError("overflow")

    def generate(self, prompt):
        if self.fail_after is not None and self.calls == self.fail_after:
            raise KeyboardInterrupt("simulated shutdown")
        self.calls += 1
        return {"raw_output": "track_order", "prompt_tokens": len(self.tokenize(prompt)), "inference_seconds": 0.001}

    def score(self, prompt, labels, normalization):
        self.calls += 1
        return {"raw_output": None, "parsed_prediction": labels[0], "valid_output": True,
                "recovered_prediction": None, "invalid_reason": None, "max_normalized_score": 1 / len(labels),
                "prompt_tokens": len(self.tokenize(prompt)), "inference_seconds": 0.001}


class SuiteCrashTests(unittest.TestCase):
    def test_six_complete_runs_are_skipped_and_seventh_resumes_at_next_record(self):
        cfg = json.loads((ROOT / "configs/llm.json").read_text())
        taxonomy = intents()
        train = [{"example_id": f"train-{label}-{i}", "group_id": f"tg-{label}-{i}", "label": label,
                  "instruction": f"please help with {label} {i}"} for label in taxonomy for i in range(3)]
        validation = [{"example_id": f"val-{label}-{i}", "group_id": f"vg-{label}-{i}", "label": label,
                       "instruction": f"query about {label} {i}"} for label in taxonomy for i in range(2)]
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            write_json(root / "data/splits/manifest.json", {})
            stack.enter_context(patch("src.run_icl.ROOT", root))
            stack.enter_context(patch("src.run_icl.load_development_data", return_value=(train, validation, taxonomy)))
            stack.enter_context(patch("src.run_icl.source_version", return_value={"source_sha256": "fixed"}))
            path = root / "results/validation" / cfg["name"] / "suites/001"
            # Six 24-message configurations, then nine saved records in stage seven.
            engine = CrashEngine(cfg, fail_after=6 * 24 + 9)
            with self.assertRaises(KeyboardInterrupt):
                suite(cfg, engine=engine, suite_dir=path)
            progress = validate_saved_suite(path, cfg, [1, 2])
            self.assertEqual(progress["completed_configurations"], 6)
            self.assertEqual(progress["stages"][6]["next_prediction"], 10)
            completed = {str(p.relative_to(path)): p.read_bytes() for child in path.iterdir() if child.is_dir()
                         and child.name != "few_2_balanced_similarity_generate" for p in child.iterdir() if p.is_file()}
            partial = path / "few_2_balanced_similarity_generate/predictions.jsonl"
            prefix = partial.read_bytes()
            # Status/dry-run must not instantiate the model or start inference.
            config_file = root / "config.json"
            write_json(config_file, cfg)
            with patch("src.run_icl.CpuEngine") as constructor, patch("sys.argv", ["run_icl", "suite", "--config", str(config_file), "--resume-latest", "--dry-run"]):
                main()
                constructor.assert_not_called()
            resumed = CrashEngine(cfg)
            suite(cfg, engine=resumed, suite_dir=path)
            self.assertEqual(resumed.calls, 24 - 9 + 2 * 24)
            self.assertTrue(partial.read_bytes().startswith(prefix))
            for name, original in completed.items():
                self.assertEqual((path / name).read_bytes(), original, name)
            self.assertEqual(suite_progress(path)["completed_configurations"], 9)


if __name__ == "__main__":
    unittest.main()
