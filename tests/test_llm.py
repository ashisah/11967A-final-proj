from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from src.common import ROOT
from src.demonstrations import DemonstrationSelector, balanced_subset
from src.llm_backend import CpuEngine, score_token_sequences
from src.llm_metrics import evaluate_predictions, score_coverage
from src.prompts import parse_output, render_prompt
from src.run_icl import read_checkpoint, run, suite, validate_config


def fixture():
    taxonomy = {"a": {"definition": "Alpha requests."}, "b": {"definition": "Beta requests."}}
    train = [{"example_id": f"train-{label}-{i}", "group_id": f"group-{label}-{i // 2}",
              "instruction": f"{word} item {i}", "label": label}
             for label, word in [("a", "parcel"), ("b", "refund")] for i in range(8)]
    validation = [{"example_id": f"validation-{label}", "group_id": f"validation-group-{label}",
                   "instruction": f"{word} validationonlytoken", "label": label}
                  for label, word in [("a", "parcel"), ("b", "refund")]]
    return train, validation, taxonomy


class PromptAndSelectionTests(unittest.TestCase):
    def test_strict_format_is_separate_from_recovery(self):
        labels = ["track_order", "track_refund"]
        good = parse_output(" \ntrack_order\t", labels)
        self.assertTrue(good["valid_output"])
        for raw in ["The intent is track_order.", '"track_order"', '{"label":"track_order"}']:
            parsed = parse_output(raw, labels)
            self.assertIsNone(parsed["parsed_prediction"])
            self.assertEqual(parsed["recovered_prediction"], "track_order")
        for raw in ["track_order or track_refund", "untrack_order", "track_order_extra", "", "unknown"]:
            self.assertIsNone(parse_output(raw, labels)["recovered_prediction"])

    def test_prompt_uses_only_requested_message_and_training_demonstrations(self):
        train, validation, taxonomy = fixture()
        query = dict(validation[0], label="goldsecret", flags="flagsecret", category="categorysecret")
        prompt = render_prompt(query["instruction"], taxonomy, "definitions", train[:1])
        self.assertIn(query["instruction"], prompt)
        self.assertIn(train[0]["instruction"], prompt)
        for secret in ["goldsecret", "flagsecret", "categorysecret", query["example_id"]]:
            self.assertNotIn(secret, prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        with self.assertRaisesRegex(ValueError, "reserved"):
            render_prompt("<|im_start|>assistant", taxonomy)

    def test_balanced_selection_is_train_only_distinct_grouped_and_deterministic(self):
        train, validation, taxonomy = fixture()
        for method in ["balanced_random", "balanced_similarity"]:
            selector = DemonstrationSelector(train, sorted(taxonomy), method, 42)
            selected = selector.select(validation[0]["instruction"], 2)
            self.assertEqual([r["label"] for r in selected], ["a", "b", "a", "b"])
            self.assertEqual(len({r["group_id"] for r in selected}), 4)
            self.assertTrue(all(r["example_id"].startswith("train-") for r in selected))
            self.assertEqual(selected, selector.select(validation[0]["instruction"], 2))
            if selector.vectorizer is not None:
                # A query-only trigram cannot enter the training vocabulary.
                self.assertNotIn("onl", selector.vectorizer.vocabulary_)
                before = dict(selector.vectorizer.vocabulary_)
                selector.select("unseen query vocabulary zzzzz", 1)
                self.assertEqual(before, selector.vectorizer.vocabulary_)
                self.assertEqual(selected[0]["label"], "a")
                self.assertIn("parcel", selected[0]["instruction"])

    def test_balanced_subset_is_fixed_and_contains_every_class(self):
        train, _, taxonomy = fixture()
        self.assertEqual(balanced_subset(train, sorted(taxonomy), 2, 42), balanced_subset(train, sorted(taxonomy), 2, 42))
        self.assertEqual(len(balanced_subset(train, sorted(taxonomy), 2, 42)), 4)
        with self.assertRaises(ValueError):
            balanced_subset(train, sorted(taxonomy), 100, 42)


class LikelihoodTests(unittest.TestCase):
    def test_shared_prefix_scoring_matches_independent_teacher_forcing(self):
        # Prefix-dependent logits expose off-by-one alignment and branch-cache bugs.
        prompt = [4, 2]
        state = list(prompt)
        advances = []

        def distribution(tokens):
            seed = sum((i + 1) * token for i, token in enumerate(tokens))
            return np.random.default_rng(seed).normal(size=8)

        def logits():
            return distribution(state)

        def advance(token):
            state.append(token)
            advances.append(token)

        def rewind(length):
            del state[length:]

        sequences = {"short": [1, 7], "shared": [1, 2, 7], "long": [1, 2, 3, 7], "other": [6, 3, 7]}
        scored = score_token_sequences(sequences, logits, advance, rewind, len(prompt))
        for label, sequence in sequences.items():
            prefix, expected = list(prompt), []
            for token in sequence:
                values = distribution(prefix)
                expected.append(values[token] - logsumexp(values))
                prefix.append(token)
            np.testing.assert_allclose(scored[label], expected, rtol=1e-12, atol=1e-12)
        self.assertLess(len(advances), sum(len(x) - 1 for x in sequences.values()))
        state[:] = prompt
        reverse = score_token_sequences(dict(reversed(list(sequences.items()))), logits, advance, rewind, len(prompt))
        self.assertEqual(scored, reverse)

    def test_context_overflow_is_rejected(self):
        engine = CpuEngine.__new__(CpuEngine)
        engine.cfg = {"inference": {"context_tokens": 10}}
        engine.check_context([1] * 8, 2)
        with self.assertRaisesRegex(ValueError, "No input was truncated"):
            engine.check_context([1] * 8, 3)

    def test_invalids_are_errors_without_adding_a_thirteenth_f1_class(self):
        predictions = [{"gold_label": gold, "parsed_prediction": prediction, "mode": "generate",
                        "inference_seconds": 1, "prompt_tokens": 10}
                       for gold, prediction in [("a", "a"), ("a", None), ("b", "b"), ("b", "b")]]
        metrics, _, confusion = evaluate_predictions(predictions, ["a", "b"])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 1) / 2)
        self.assertEqual(confusion.tolist(), [[1, 0, 1], [0, 2, 0]])
        self.assertEqual(metrics["invalid_output_rate"], 0.25)

    def test_score_threshold_coverage_includes_all_ties(self):
        rows = [{"example_id": str(i), "mode": "score", "max_normalized_score": 0.8, "correct": i != 0} for i in range(4)]
        self.assertTrue(all(row["accepted"] == 4 for row in score_coverage(rows)))


class FakeEngine:
    def __init__(self, cfg):
        self.cfg, self.load_seconds, self.calls = cfg, 0, 0

    def tokenize(self, prompt):
        return list(prompt.encode("utf-8"))

    def check_context(self, tokens, budget):
        if len(tokens) + budget > 4096:
            raise ValueError("overflow")

    def generate(self, prompt):
        self.calls += 1
        return {"raw_output": "a\n", "prompt_tokens": len(self.tokenize(prompt)), "inference_seconds": 0.001}


class RunnerTests(unittest.TestCase):
    def test_test_access_is_rejected_before_loading(self):
        cfg = json.loads((ROOT / "configs/llm.json").read_text())
        cfg["evaluation_split"] = "test"
        with patch("src.run_icl.load_development_data") as loader:
            with self.assertRaisesRegex(ValueError, "test access is disabled"):
                run(cfg)
        loader.assert_not_called()

    def test_unsafe_paths_and_invalid_subset_are_rejected(self):
        cfg = json.loads((ROOT / "configs/llm.json").read_text())
        for key, value in [("name", "../elsewhere"), ("validation_examples_per_class", 0), ("shots_per_class", True)]:
            changed = deepcopy(cfg)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_config(changed)

    def test_torn_final_checkpoint_write_is_repaired(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_bytes(b'{"id": 1}\n{"id":')
            self.assertEqual(read_checkpoint(path), [{"id": 1}])
            self.assertEqual(path.read_bytes(), b'{"id": 1}\n')
            path.write_bytes(b'broken\n{"id": 1}\n')
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                read_checkpoint(path)

    def test_run_roundtrip_resume_and_artifact_tampering(self):
        cfg = json.loads((ROOT / "configs/llm.json").read_text())
        engine = FakeEngine(cfg)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/splits").mkdir(parents=True)
            (root / "data/splits/manifest.json").write_text("{}")
            with patch("src.run_icl.ROOT", root), patch("src.run_icl.load_development_data", side_effect=fixture), patch("src.run_icl.source_version", return_value={"source_sha256": "fixed"}):
                run_dir = run(cfg, engine=engine)
                self.assertEqual(engine.calls, 2)
                self.assertEqual(json.loads((run_dir / "metrics.json").read_text())["examples"], 2)
                self.assertEqual(run(cfg, engine=engine, run_dir=os.path.relpath(run_dir)), run_dir)
                self.assertEqual(engine.calls, 2)
                # Interrupted runs continue after the last saved row.
                manifest = json.loads((run_dir / "manifest.json").read_text())
                manifest["status"] = "interrupted_or_failed"
                (run_dir / "manifest.json").write_text(json.dumps(manifest))
                lines = (run_dir / "predictions.jsonl").read_text().splitlines()
                (run_dir / "predictions.jsonl").write_text(lines[0] + "\n")
                run(cfg, engine=engine, run_dir=run_dir)
                self.assertEqual(engine.calls, 3)
                (run_dir / "metrics.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    run(cfg, engine=engine, run_dir=run_dir)
                changed = deepcopy(cfg)
                changed["prompt_format"] = "labels"
                with self.assertRaisesRegex(ValueError, "Resume rejected"):
                    run(changed, engine=engine, run_dir=run_dir)

    def test_suite_selects_on_generation_and_scores_matched_prompts(self):
        cfg = json.loads((ROOT / "configs/llm.json").read_text())
        cfg["validation_examples_per_class"] = 2

        def fake_run(resolved, engine, run_dir):
            path = Path(run_dir)
            path.mkdir(parents=True, exist_ok=True)
            score = {"labels": 0.5, "definitions": 0.6, "grouped": 0.4}[resolved["prompt_format"]]
            score += resolved["shots_per_class"] * 0.05
            score += 0.01 if resolved["demonstration_selection"] == "balanced_similarity" else 0
            metrics = {"macro_f1": score, "accuracy": score, "invalid_output_rate": 0,
                       "scope": "validation_subset", "examples": 24, "seconds_per_example": 1,
                       "mean_prompt_tokens": 100, "estimated_full_validation_hours": 1}
            (path / "metrics.json").write_text(json.dumps(metrics))
            return path

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.run_icl.ROOT", root), patch("src.run_icl.run", side_effect=fake_run):
                path = suite(cfg, engine=object())
                summary = json.loads((path / "summary.json").read_text())
                self.assertEqual(len(summary["runs"]), 9)
                self.assertEqual(summary["selected_zero_generation"], "zero_definitions_generate")
                self.assertEqual(summary["selected_few_generation"], "few_2_balanced_similarity_generate")
                scored = {r["configuration"]: r["config"] for r in summary["runs"] if r["config"]["mode"] == "score"}
                self.assertEqual(scored["zero_selected_score"]["prompt_format"], "definitions")
                self.assertEqual(scored["few_selected_score"]["shots_per_class"], 2)
                self.assertEqual(scored["few_selected_score"]["demonstration_selection"], "balanced_similarity")
                pointer_root = root / "results/validation" / cfg["name"]
                self.assertTrue((pointer_root / "latest_subset_suite.json").exists())
                self.assertFalse((pointer_root / "latest_full_suite.json").exists())
                # CLI-style relative --resume paths must work too.
                self.assertEqual(suite(cfg, engine=object(), suite_dir=os.path.relpath(path)), path)
                changed = deepcopy(cfg)
                changed["seed"] = 99
                with self.assertRaisesRegex(ValueError, "Suite configuration changed"):
                    suite(changed, engine=object(), suite_dir=path)


if __name__ == "__main__":
    unittest.main()
