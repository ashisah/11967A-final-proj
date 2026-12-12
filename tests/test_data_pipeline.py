import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.common import normalized, write_jsonl
from src.data_access import load_split
from src.preprocess import build_groups, near_edges, prepare
from src.split_data import assign_groups


def source(i, instruction, intent="track_order", flags="B"):
    return {"example_id": f"id-{i}", "source_row": i, "instruction": instruction,
            "intent": intent, "category": "ORDER", "flags": flags, "response": "not model input"}


class DuplicateTests(unittest.TestCase):
    def test_exact_collapse_preserves_original_text_and_lineage(self):
        text = "  WHERE  is my Order? "
        rows = [source(1, text), source(2, "where is my order?", flags="BQ")]
        kept, _, _, _, _, summary = prepare(rows, {"track_order"}, {"id-2"}, 0.92)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["instruction"], text)
        self.assertEqual(kept[0]["source_example_ids"], ["id-1", "id-2"])
        self.assertEqual(kept[0]["flags"], "B")
        self.assertEqual(kept[0]["source_flag_variants"], ["B", "BQ"])
        self.assertTrue(kept[0]["reviewed_group"])
        self.assertEqual(summary["selected_exact_duplicate_rows_removed"], 1)
        self.assertNotIn("response", kept[0])

    def test_exact_conflict_is_quarantined_including_excluded_label(self):
        rows = [source(1, "help me locate order", "track_order"), source(2, "HELP me locate order", "outside_scope")]
        kept, _, quarantined, membership, _, summary = prepare(rows, {"track_order"}, set(), 0.92)
        self.assertFalse(kept)
        self.assertEqual(len(quarantined), 2)
        self.assertTrue(all(r["status"] == "quarantine_label_conflict" for r in membership))
        self.assertEqual(summary["conflicting_components_all_intents"], 1)

    def test_near_edges_match_dense_reference_and_are_batch_independent(self):
        texts = [normalized(s) for s in ["where is my package", "where is my package?", "where is my packages?", "cancel my purchase", "CANCEL MY PURCHASE!"]]
        matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False, dtype=np.float64).fit_transform(texts)
        scores = (matrix @ matrix.T).toarray()
        expected = {(i, j) for i in range(len(texts)) for j in range(i + 1, len(texts)) if scores[i, j] >= 0.75}
        self.assertTrue(expected)
        for batch in [1, 2, 99]:
            found = {(i, j) for i, j, _ in near_edges(texts, 0.75, batch)}
            self.assertEqual(found, expected)

    def test_transitive_near_conflict_quarantines_whole_component(self):
        rows = [source(1, "alpha", "track_order"), source(2, "beta", "track_order"), source(3, "gamma", "get_refund")]
        with patch("src.preprocess.near_edges", return_value=iter([(0, 1, 0.96), (1, 2, 0.97)])):
            kept, _, quarantined, _, _, _ = prepare(rows, {"track_order", "get_refund"}, set(), 0.92)
        self.assertFalse(kept)
        self.assertEqual(len(quarantined), 3)
        self.assertEqual(len({r["group_id"] for r in quarantined}), 1)

    def test_missing_instruction_is_not_silently_trained(self):
        groups, _, invalid = build_groups([source(1, " \t\n")], 0.92)
        self.assertFalse(groups)
        self.assertEqual(len(invalid), 1)


class SplitTests(unittest.TestCase):
    def fixture(self):
        return [{"example_id": f"{label}-{group}-{variant}", "group_id": f"{label}-{group}", "label": label,
                 "reviewed_group": group == 0 and variant == 0}
                for label in ["a", "b"] for group in range(30) for variant in range(2)]

    def test_deterministic_stratified_group_split_and_review_pinning(self):
        rows = self.fixture()
        ratios = {"train": 0.8, "validation": 0.1, "test": 0.1}
        assignment = assign_groups(rows, ratios, 42)
        self.assertEqual(assignment, assign_groups(list(reversed(rows)), ratios, 42))
        groups = defaultdict(set)
        for r in rows:
            groups[r["group_id"]].add(assignment[r["example_id"]])
            if r["reviewed_group"]:
                self.assertEqual(assignment[r["example_id"]], "train")
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
        for label in ["a", "b"]:
            for name, ratio in ratios.items():
                self.assertEqual(sum(r["label"] == label and assignment[r["example_id"]] == name for r in rows), round(60 * ratio))
        self.assertNotEqual(assignment, assign_groups(rows, ratios, 43))

    def test_unsplittable_groups_fail_instead_of_leaking(self):
        rows = [dict(r, group_id=r["label"]) for r in self.fixture()]
        with self.assertRaisesRegex(ValueError, "Cannot stratify"):
            assign_groups(rows, {"train": 0.8, "validation": 0.1, "test": 0.1}, 42)

    def test_cross_label_group_rejected(self):
        rows = [dict(r, group_id="one") for r in self.fixture()]
        with self.assertRaisesRegex(ValueError, "Conflicting labels"):
            assign_groups(rows, {"train": 0.8, "validation": 0.1, "test": 0.1}, 42)

    def test_test_loader_is_closed_during_development(self):
        with self.assertRaisesRegex(ValueError, "final evaluation"):
            load_split("test")

    def test_frozen_artifacts_reject_changed_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "examples.jsonl"
            write_jsonl(path, [{"example_id": "a"}], frozen=True)
            write_jsonl(path, [{"example_id": "a"}], frozen=True)
            with self.assertRaisesRegex(RuntimeError, "frozen artifact"):
                write_jsonl(path, [{"example_id": "b"}], frozen=True)


if __name__ == "__main__":
    unittest.main()
