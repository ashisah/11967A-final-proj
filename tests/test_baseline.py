import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

from src.baseline import check_splits, classification_metrics, fit_and_evaluate, run
from src.common import ROOT


def fixture():
    cfg = json.loads((ROOT / "configs/baseline.json").read_text())
    train = []
    for label, word in [("delivery", "parcel"), ("refund", "reimbursement")]:
        for i in range(4):
            train.append({"example_id": f"train-{label}-{i}", "group_id": f"train-group-{label}-{i}",
                          "instruction": f"please help with {word} request number {i}", "label": label,
                          "category": "categorysecret", "flags": "flagsecret"})
    validation = [{"example_id": f"validation-{label}", "group_id": f"validation-group-{label}",
                   "instruction": f"{word} validationonlytoken", "label": label}
                  for label, word in [("delivery", "parcel"), ("refund", "reimbursement")]]
    return cfg, train, validation, ["delivery", "refund"]


class BaselineTests(unittest.TestCase):
    def test_validation_and_metadata_do_not_enter_vocabulary_or_idf(self):
        cfg, train, validation, labels = fixture()
        model, _, _, _, predictions = fit_and_evaluate(train, validation, cfg, labels)
        vectorizer = model.named_steps["tfidf"]
        self.assertNotIn("validationonlytoken", vectorizer.vocabulary_)
        self.assertNotIn("categorysecret", vectorizer.vocabulary_)
        self.assertNotIn("flagsecret", vectorizer.vocabulary_)
        # parcel occurs in four of the eight TRAIN documents, never using validation.
        expected_idf = np.log((1 + len(train)) / (1 + 4)) + 1
        self.assertAlmostEqual(vectorizer.idf_[vectorizer.vocabulary_["parcel"]], expected_idf)
        self.assertEqual([p["example_id"] for p in predictions], [r["example_id"] for r in validation])
        for prediction in predictions:
            self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1.0)
            self.assertEqual(max(prediction["probabilities"], key=prediction["probabilities"].get), prediction["parsed_prediction"])

    def test_metrics_and_confusion_match_hand_computed_case(self):
        metrics, per_class, confusion = classification_metrics(["a", "a", "b", "b"], ["a", "a", "a", "b"], ["a", "b"])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], 11 / 15)
        self.assertEqual(metrics["errors"], 1)
        self.assertEqual([r["support"] for r in per_class], [2, 2])
        self.assertEqual(confusion.tolist(), [[2, 0], [1, 1]])

    def test_overlap_is_rejected_before_fitting(self):
        _, train, validation, labels = fixture()
        cases = [("example_id", train[0]["example_id"]), ("group_id", train[0]["group_id"]),
                 ("instruction", "  " + train[0]["instruction"].upper() + "  ")]
        for field, value in cases:
            with self.subTest(field=field):
                changed = deepcopy(validation)
                changed[0][field] = value
                with self.assertRaisesRegex(ValueError, "overlap"):
                    check_splits(train, changed, labels)

    def test_missing_or_unknown_class_is_rejected(self):
        _, train, validation, labels = fixture()
        for changed in [validation[:1], [dict(r, label="unknown") for r in validation]]:
            with self.assertRaisesRegex(ValueError, "intent inventory"):
                check_splits(train, changed, labels)

    def test_test_configuration_is_rejected_before_loading_any_data(self):
        cfg, _, _, _ = fixture()
        cfg["evaluation_split"] = "test"
        with patch("src.baseline.load_split") as loader:
            with self.assertRaisesRegex(ValueError, "test access is disabled"):
                run(cfg)
        loader.assert_not_called()

    def test_saved_pipeline_reproduces_probabilities(self):
        cfg, train, validation, labels = fixture()
        model, metrics, _, _, predictions = fit_and_evaluate(train, validation, cfg, labels)
        self.assertEqual(metrics["configuration_selection"], "Single fixed configuration; no hyperparameter search.")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            probabilities = restored.predict_proba([r["instruction"] for r in validation])
        for scores, prediction in zip(probabilities, predictions):
            self.assertEqual(dict(zip(restored.classes_, scores)), prediction["probabilities"])


if __name__ == "__main__":
    unittest.main()
