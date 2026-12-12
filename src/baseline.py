"""Step 6: train-only TF-IDF/logistic regression; validation-only evaluation."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .common import ROOT, code_version, config, intents, normalized, sha256, write_csv, write_json, write_jsonl, write_text
from .data_access import load_split


def validate_config(cfg):
    if cfg["training_split"] != "train" or cfg["evaluation_split"] != "validation":
        raise ValueError("The baseline uses train for fitting and validation for evaluation; test access is disabled.")
    if not isinstance(cfg["seed"], int) or not isinstance(cfg["cpu_threads"], int) or cfg["cpu_threads"] < 1:
        raise ValueError("An integer seed and positive cpu_threads are required")


def check_splits(train, validation, labels):
    if not train or not validation:
        raise ValueError("Training and validation must both contain examples")
    for name, rows in [("train", train), ("validation", validation)]:
        if len({r["example_id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate example IDs in {name}")
        if {r["label"] for r in rows} != set(labels):
            raise ValueError(f"{name} must contain exactly the configured intent inventory")
        if any(not normalized(r["instruction"]) for r in rows):
            raise ValueError(f"Empty instruction in {name}")
    for field in ["example_id", "group_id"]:
        if {r[field] for r in train} & {r[field] for r in validation}:
            raise ValueError(f"Training/validation overlap in {field}")
    if {normalized(r["instruction"]) for r in train} & {normalized(r["instruction"]) for r in validation}:
        raise ValueError("Normalized exact message overlaps training and validation")


def build_pipeline(cfg):
    validate_config(cfg)
    vectorizer = dict(cfg["tfidf"])
    vectorizer["ngram_range"] = tuple(vectorizer["ngram_range"])
    return Pipeline([
        ("tfidf", TfidfVectorizer(**vectorizer)),
        ("classifier", LogisticRegression(random_state=cfg["seed"], **cfg["logistic_regression"])),
    ])


def classification_metrics(gold, predicted, labels):
    precision, recall, f1, support = precision_recall_fscore_support(gold, predicted, labels=labels, zero_division=0)
    per_class = [{"label": label, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                 for label, p, r, f, n in zip(labels, precision, recall, f1, support)]
    metrics = {"accuracy": float(accuracy_score(gold, predicted)),
               "macro_f1": float(f1_score(gold, predicted, labels=labels, average="macro", zero_division=0)),
               "examples": len(gold), "correct": sum(a == b for a, b in zip(gold, predicted)),
               "errors": sum(a != b for a, b in zip(gold, predicted))}
    return metrics, per_class, confusion_matrix(gold, predicted, labels=labels)


def fit_and_evaluate(train, validation, cfg, labels):
    """Only instructions are features; labels, flags, categories, and IDs are not."""
    check_splits(train, validation, labels)
    pipeline = build_pipeline(cfg)
    train_text = [r["instruction"] for r in train]
    gold = [r["label"] for r in validation]
    with threadpool_limits(limits=cfg["cpu_threads"]):
        tick = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(train_text, [r["label"] for r in train])
        fit_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        probabilities = pipeline.predict_proba([r["instruction"] for r in validation])
        prediction_seconds = time.perf_counter() - tick
    predicted = pipeline.classes_[np.argmax(probabilities, axis=1)].tolist()
    metrics, per_class, confusion = classification_metrics(gold, predicted, labels)
    metrics.update({"evaluation_split": "validation", "invalid_output_rate": 0.0,
                    "fit_seconds": fit_seconds, "validation_prediction_seconds": prediction_seconds,
                    "prediction_milliseconds_per_example": prediction_seconds * 1000 / len(validation),
                    "vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
                    "optimizer_iterations": pipeline.named_steps["classifier"].n_iter_.tolist(),
                    "configuration_selection": "Single fixed configuration; no hyperparameter search."})
    counts = Counter(r["label"] for r in train)
    majority = min(counts, key=lambda label: (-counts[label], label))
    reference, _, _ = classification_metrics(gold, [majority] * len(gold), labels)
    metrics["majority_class_reference"] = dict(reference, label=majority, selection_source="train labels only")
    predictions = []
    for row, predicted_label, scores in zip(validation, predicted, probabilities):
        predictions.append({
            "example_id": row["example_id"], "group_id": row["group_id"], "instruction": row["instruction"],
            "gold_label": row["label"], "raw_output": predicted_label, "parsed_prediction": predicted_label,
            "valid_output": True, "correct": predicted_label == row["label"],
            "flags": row.get("flags", ""), "flag_codes": row.get("flag_codes", []),
            "probabilities": {label: float(score) for label, score in zip(pipeline.classes_, scores)},
            "max_probability": float(max(scores)), "probability_note": "Model probabilities; calibration not evaluated.",
            "method": cfg["name"], "seed": cfg["seed"], "prompt_version": None,
        })
    return pipeline, metrics, per_class, confusion, predictions


def render_report(run_dir, cfg, metrics, per_class, predictions):
    errors = [r for r in predictions if not r["correct"]]
    lines = ["# Step 6: TF-IDF plus logistic-regression baseline", "",
             "This classifier turns words and adjacent word pairs into numeric features, then learns how those features relate to the 12 intents. It is a CPU sanity baseline for the later in-context-learning versus fine-tuning comparison.", "",
             f"Trained on **{metrics['training_examples']:,} training messages** and evaluated on **{metrics['examples']:,} validation messages**. Vocabulary, inverse document frequencies, class weights, and classifier parameters were learned from training only. The test set was not loaded or evaluated.", "",
             "| Validation measure | Result |", "|---|---:|",
             f"| Accuracy | {metrics['accuracy']:.4%} |", f"| Macro-F1 | {metrics['macro_f1']:.4%} |",
             f"| Correct / total | {metrics['correct']} / {metrics['examples']} |", f"| Errors | {metrics['errors']} |",
             "| Invalid outputs | 0 (classifier always chooses an allowed label) |",
             f"| Always predict the most common training class: accuracy | {metrics['majority_class_reference']['accuracy']:.4%} |",
             f"| Always predict the most common training class: macro-F1 | {metrics['majority_class_reference']['macro_f1']:.4%} |",
             f"| Training time | {metrics['fit_seconds']:.3f} seconds |",
             f"| Validation prediction time | {metrics['validation_prediction_seconds']:.3f} seconds |", "",
             "Accuracy is the fraction of messages classified correctly. Macro-F1 averages the precision/recall balance equally over the 12 classes, so small classes count as much as large ones. These are validation results, not a final test estimate.", "",
             "## Fixed configuration", "",
             "The resolved settings below are also saved in `config.json`. The default uses individual words and adjacent word pairs, with balanced class weights to account for unequal class sizes after deduplication. This command fits one supplied configuration and does not run a hyperparameter search.", "",
             "```json", json.dumps(cfg, indent=2), "```", "",
             "The original messages remain intact on disk. Lowercasing inside the vectorizer is a model feature choice, distinct from the normalization used to find duplicate messages. Input consists only of customer instruction text: no response, category, flag, or gold label is appended.", "",
             "## Per-class validation results", "", "| Intent | Precision | Recall | F1 | Examples |", "|---|---:|---:|---:|---:|"]
    for row in per_class:
        lines.append(f"| {row['label']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |")
    lines += ["", "## Validation errors", ""]
    if errors:
        lines += ["These are original validation messages, ordered by highest model probability among the errors. The probabilities have not been calibrated.", "",
                  "| Example ID | Message | Source label | Predicted label |", "|---|---|---|---|"]
        for row in sorted(errors, key=lambda r: -r["max_probability"])[:10]:
            message = row["instruction"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
            lines.append(f"| {row['example_id']} | {message} | {row['gold_label']} | {row['parsed_prediction']} |")
    else:
        lines.append("There were no validation errors. This does not establish perfect generalization; the synthetic dataset may be easy for lexical models.")
    lines += ["", "## Interpretation and reproducibility", "",
              "This score is a reference for later LLM experiments. Strong performance indicates that surface wording can solve much of this particular synthetic benchmark. It does not establish performance on real customer traffic, eliminate label ambiguity, or replace the required in-context-learning versus fine-tuning comparison. Lexical duplicate grouping does not guarantee that all semantic paraphrases are separated.", "",
              "Every run is saved in a separate timestamped directory. Re-run with `make baseline`; `results/validation/tfidf_logreg/latest.json` points to the latest successful run. The fitted pipeline can later be evaluated after step 14 locks the experiment. Do not refit using validation or test examples.", "",
              f"Run directory: `{run_dir.relative_to(ROOT)}`.", "",
              "Saved artifacts: `config.json`, `metrics.json`, `per_class.csv`, `confusion_matrix.csv` (rows are source labels; columns are predictions), `predictions.jsonl`, `errors.jsonl`, `model.joblib`, and `manifest.json`. The manifest records exact software/configuration, code and input hashes, hardware, timing, and output hashes. Load only locally trusted joblib files.", ""]
    return "\n".join(lines)


def run(cfg):
    started = datetime.now(timezone.utc)
    tick = time.perf_counter()
    validate_config(cfg)
    source = code_version()
    manifest_path = ROOT / "data/splits/manifest.json"
    split_manifest = json.loads(manifest_path.read_text())
    if sha256(ROOT / "configs/intents.json") != split_manifest["taxonomy_sha256"] or sha256(ROOT / "configs/data.json") != split_manifest["config_sha256"]:
        raise ValueError("Intent/data configuration has changed since the splits were frozen")
    train, validation = load_split("train"), load_split("validation")
    labels = sorted(intents())
    pipeline, metrics, per_class, confusion, predictions = fit_and_evaluate(train, validation, cfg, labels)
    metrics["training_examples"] = len(train)
    run_id = started.strftime("%Y%m%dT%H%M%S%fZ")
    output_root = ROOT / "results/validation/tfidf_logreg"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.json", cfg)
    write_json(run_dir / "metrics.json", metrics)
    write_csv(run_dir / "per_class.csv", per_class, ["label", "precision", "recall", "f1", "support"])
    write_csv(run_dir / "confusion_matrix.csv", [dict(gold_label=label, **{p: int(n) for p, n in zip(labels, row)}) for label, row in zip(labels, confusion)], ["gold_label", *labels])
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    write_jsonl(run_dir / "errors.jsonl", [r for r in predictions if not r["correct"]])
    joblib.dump(pipeline, run_dir / "model.joblib", compress=3)
    # Verify that the saved model reproduces the in-memory validation predictions.
    with threadpool_limits(limits=cfg["cpu_threads"]):
        restored = joblib.load(run_dir / "model.joblib")
        if restored.predict([r["instruction"] for r in validation]).tolist() != [r["parsed_prediction"] for r in predictions]:
            raise RuntimeError("Saved-model round-trip changed validation predictions")
    write_text(run_dir / "report.md", render_report(run_dir, cfg, metrics, per_class, predictions))
    outputs = sorted(run_dir.iterdir())
    manifest = {
        "run_id": run_id, "stage": "step_6_baseline", "started_at_utc": started.isoformat(),
        "ended_at_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": time.perf_counter() - tick,
        "seed": cfg["seed"], "code": source, "dataset": config(), "training_config": cfg,
        "model": {"type": "sklearn.pipeline.Pipeline(TfidfVectorizer, LogisticRegression)", "version": version("scikit-learn")},
        "tokenizer": "TfidfVectorizer built-in word tokenizer", "prompt_template": None,
        "demonstration_selection": None, "adaptation": "supervised non-LLM baseline",
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(), "logical_cpu_count": os.cpu_count(), "threads_used": cfg["cpu_threads"]},
        "python": sys.version, "packages": {p: version(p) for p in ["numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"]},
        "split_manifest_sha256": sha256(manifest_path),
        "input_splits": {name: split_manifest["files"][name] for name in ["train", "validation"]},
        "test_accessed": False, "model_round_trip_verified": True,
        "outputs_sha256": {p.name: sha256(p) for p in outputs},
    }
    write_json(run_dir / "manifest.json", manifest)
    write_json(output_root / "latest.json", {"run_id": run_id, "path": str(run_dir.relative_to(ROOT)), "manifest_sha256": sha256(run_dir / "manifest.json")})
    write_text(ROOT / "reports/baseline.md", (run_dir / "report.md").read_text())
    print(json.dumps({"run_directory": str(run_dir), **metrics}, indent=2))
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.json")
    args = parser.parse_args()
    run(json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
