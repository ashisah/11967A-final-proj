"""Evaluate all messages. Invalid predictions count against the 12-class score."""
from __future__ import annotations

import numpy as np

from .baseline import classification_metrics

INVALID = "__invalid__"


def evaluate_predictions(predictions, labels):
    if not predictions:
        raise ValueError("Cannot evaluate an empty run")
    gold = [r["gold_label"] for r in predictions]
    predicted = [r["parsed_prediction"] or INVALID for r in predictions]
    metrics, per_class, _ = classification_metrics(gold, predicted, labels)
    # Include an invalid COLUMN without adding an invalid class to macro-F1.
    confusion = np.zeros((len(labels), len(labels) + 1), dtype=int)
    for actual, guess in zip(gold, predicted):
        confusion[labels.index(actual), labels.index(guess) if guess in labels else len(labels)] += 1
    invalid = sum(p == INVALID for p in predicted)
    seconds = sum(r["inference_seconds"] for r in predictions)
    metrics.update({"invalid_outputs": invalid, "invalid_output_rate": invalid / len(predictions),
                    "prediction_seconds": seconds, "seconds_per_example": seconds / len(predictions),
                    "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in predictions])),
                    "metric_policy": "All messages; macro-F1 over the 12 intended labels. Invalid outputs are errors.",
                    "format_compliance_applicable": predictions[0]["mode"] == "generate"})
    return metrics, per_class, confusion


def score_coverage(predictions):
    """Descriptive validation risk/coverage; no fitted or deployed threshold."""
    if not predictions or predictions[0]["mode"] != "score":
        return []
    ranked = sorted(predictions, key=lambda r: (-r["max_normalized_score"], r["example_id"]))
    rows = []
    for target in [0.25, 0.5, 0.75, 0.9, 1.0]:
        count = max(1, int(np.ceil(len(ranked) * target)))
        threshold = ranked[count - 1]["max_normalized_score"]
        # A threshold accepts all ties, matching an actual >= routing rule.
        accepted = [r for r in ranked if r["max_normalized_score"] >= threshold]
        accuracy = sum(r["correct"] for r in accepted) / len(accepted)
        rows.append({"target_coverage": target, "actual_coverage": len(accepted) / len(ranked),
                     "accepted": len(accepted), "min_normalized_score": threshold,
                     "accepted_accuracy": accuracy, "accepted_error_rate": 1 - accuracy})
    return rows
