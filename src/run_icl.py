"""Steps 7–11: CPU pilots and resumable, train/validation-only LLM experiments."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import resource
import sys
import time

from threadpoolctl import threadpool_limits

from .baseline import check_splits
from .common import ROOT, code_version, digest, intents, sha256, write_csv, write_json, write_text
from .data_access import load_split
from .demonstrations import DemonstrationSelector, balanced_subset
from .llm_backend import CpuEngine
from .llm_metrics import INVALID, evaluate_predictions, score_coverage
from .prompts import PROMPT_VERSION, SYSTEM, parse_output, prompt_digest, render_prompt
from .recovery import (append_checkpoint, find_latest_suite, read_checkpoint, suite_configuration,
                       suite_lock, suite_progress, verify_resume)


def validate_config(cfg):
    if cfg["training_split"] != "train" or cfg["evaluation_split"] != "validation":
        raise ValueError("Only train/validation are allowed; test access is disabled")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", cfg["name"]):
        raise ValueError("Unsafe model name")
    if cfg["mode"] not in {"generate", "score"}:
        raise ValueError("mode must be generate or score")
    if cfg["prompt_format"] not in {"labels", "definitions", "grouped"}:
        raise ValueError("Unknown prompt format")
    if cfg["demonstration_selection"] not in {"balanced_random", "balanced_similarity"}:
        raise ValueError("Unknown demonstration selection")
    if cfg["score_normalization"] not in {"sum", "mean"}:
        raise ValueError("Unknown score normalization")
    if not isinstance(cfg["seed"], int) or isinstance(cfg["seed"], bool):
        raise ValueError("seed must be an integer")
    shots = cfg["shots_per_class"]
    if not isinstance(shots, int) or isinstance(shots, bool) or shots not in {0, 1, 2, 4}:
        raise ValueError("shots_per_class must be 0, 1, 2, or 4")
    count = cfg["validation_examples_per_class"]
    if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 1):
        raise ValueError("validation_examples_per_class must be positive or null")
    if cfg["model"]["chat_format"] != "qwen2.5-chatml-v1":
        raise ValueError("Only the versioned Qwen2.5 chat format is supported")
    for key in ["context_tokens", "cpu_threads", "batch_tokens", "max_new_tokens"]:
        if type(cfg["inference"][key]) is not int or cfg["inference"][key] < 1:
            raise ValueError(f"{key} must be positive")
    model = cfg["model"]
    if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]) or not re.fullmatch(r"[0-9a-f]{64}", model["sha256"]):
        raise ValueError("Pin the model commit and SHA-256")
    if Path(model["filename"]).name != model["filename"] or not model["filename"].endswith(".gguf"):
        raise ValueError("Unsafe model filename")


def load_development_data():
    manifest_path = ROOT / "data/splits/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if sha256(ROOT / "configs/intents.json") != manifest["taxonomy_sha256"] or sha256(ROOT / "configs/data.json") != manifest["config_sha256"]:
        raise ValueError("The taxonomy/data configuration differs from the frozen split")
    taxonomy = intents()
    train, validation = load_split("train"), load_split("validation")
    check_splits(train, validation, sorted(taxonomy))
    return train, validation, taxonomy


def source_version():
    source = code_version()
    source["llm_requirements_sha256"] = sha256(ROOT / "requirements-llm.txt")
    return source


def run_fingerprint(cfg, source, scope, example_ids):
    return digest(json.dumps({"config": cfg, "code": source, "scope": scope,
                              "split": sha256(ROOT / "data/splits/manifest.json"),
                              "example_ids": example_ids, "prompt_version": PROMPT_VERSION}, sort_keys=True))


def verify_completed_run(path):
    manifest_path = Path(path) / "manifest.json"
    if not manifest_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete":
        return False
    for name, expected in manifest["outputs_sha256"].items():
        if sha256(Path(path) / name) != expected:
            raise ValueError("Completed run artifact checksum mismatch")
    return True


def validate_saved_suite(path, cfg, shot_counts):
    """Read-only dry run of source/input guards and saved checkpoint integrity."""
    path = Path(path)
    if json.loads((path / "suite.json").read_text()) != suite_configuration(cfg, shot_counts):
        raise ValueError("Suite configuration changed; use a new suite directory")
    _, validation, taxonomy = load_development_data()
    ids = [r["example_id"] for r in balanced_subset(validation, sorted(taxonomy), cfg["validation_examples_per_class"], cfg["seed"])]
    source = source_version()
    split_hash = sha256(ROOT / "data/splits/manifest.json")
    for snapshot in path.glob("*/run.json"):
        saved = json.loads(snapshot.read_text())
        if saved["example_ids"] != ids:
            raise ValueError("Checkpoint IDs differ from the frozen evaluation order")
        fingerprint = run_fingerprint(saved["config"], source, saved["scope"], ids)
        verify_resume(snapshot, saved, fingerprint, saved["config"], saved["scope"], ids, source, split_hash)
        verify_completed_run(snapshot.parent)
    return suite_progress(path)


def print_progress(progress):
    print(f"Suite: {progress['suite_directory']}", flush=True)
    print(f"Saved: {progress['saved_predictions']:,}/{progress['total_predictions'] or '?'} predictions; "
          f"{progress['completed_configurations']}/{progress['total_configurations']} configurations complete", flush=True)
    for stage in progress["stages"]:
        line = f"  {stage['configuration']}: {stage['saved_predictions']}/{stage['expected_predictions'] or '?'} ({stage['status']})"
        if stage["next_prediction"] is not None and stage["saved_predictions"]:
            line += f"; resume at {stage['next_prediction']}"
        print(line, flush=True)


def render_report(cfg, metrics, per_class, scope):
    compliance = "Observed strict-parser format failures" if cfg["mode"] == "generate" else "Allowed labels are selected by construction; format compliance is not tested"
    lines = ["# Local LLM classification run", "", f"Scope: **{scope}**, {metrics['examples']} messages. Test data was not loaded.", "",
             f"Model: `{cfg['model']['base_id']}` / `{cfg['model']['quantization']}`. Mode: `{cfg['mode']}`.",
             f"Prompt: `{cfg['prompt_format']}`; demonstrations: {cfg['shots_per_class']} per class / `{cfg['demonstration_selection']}`.", "",
             "| Measure | Value |", "|---|---:|", f"| Accuracy | {metrics['accuracy']:.4%} |",
             f"| Macro-F1, all messages | {metrics['macro_f1']:.4%} |",
             f"| Invalid outputs | {metrics['invalid_outputs']} ({metrics['invalid_output_rate']:.2%}) |",
             f"| Inference seconds / message | {metrics['seconds_per_example']:.3f} |",
             f"| Mean prompt tokens | {metrics['mean_prompt_tokens']:.1f} |", "", compliance + ".", "",
             "Candidate-score normalization is not probability calibration. No human-review threshold has been fitted.", "",
             "| Label | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r['label']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['support']} |" for r in per_class]
    return "\n".join(lines) + "\n"


def run(cfg, engine=None, run_dir=None, scope="validation"):
    validate_config(cfg)  # Reject test configuration before any data/model access.
    if scope not in {"validation", "pilot_train"}:
        raise ValueError("Only validation and explicitly labeled training pilots are allowed")
    started = datetime.now(timezone.utc)
    tick = time.perf_counter()
    train, validation, taxonomy = load_development_data()
    labels = sorted(taxonomy)
    rows = train[:1] if scope == "pilot_train" else balanced_subset(validation, labels, cfg["validation_examples_per_class"], cfg["seed"])
    effective_scope = "pilot_train" if scope == "pilot_train" else "validation_full" if cfg["validation_examples_per_class"] is None else "validation_subset"
    pool = train if scope != "pilot_train" else [r for r in train if r["group_id"] != rows[0]["group_id"]]
    selector = DemonstrationSelector(pool, labels, cfg["demonstration_selection"], cfg["seed"])
    source = source_version()
    fingerprint = run_fingerprint(cfg, source, effective_scope, [r["example_id"] for r in rows])
    root = ROOT / ("results/pilots" if scope == "pilot_train" else "results/validation") / cfg["name"]
    if run_dir is None:
        run_dir = root / started.strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(os.path.abspath(run_dir))
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot = run_dir / "run.json"
    migration = None
    if snapshot.exists():
        saved = json.loads(snapshot.read_text())
        migration = verify_resume(snapshot, saved, fingerprint, cfg, effective_scope,
                                  [r["example_id"] for r in rows], source, sha256(ROOT / "data/splits/manifest.json"))
        if verify_completed_run(run_dir):
            print(f"Skipping completed configuration: {run_dir.name}", flush=True)
            return run_dir
    else:
        if any(run_dir.iterdir()):
            raise ValueError("Refusing to use a nonempty directory without a run snapshot")
        write_json(snapshot, {"fingerprint": fingerprint, "config": cfg, "scope": effective_scope,
                              "started_at_utc": started.isoformat(), "example_ids": [r["example_id"] for r in rows],
                              "code": source, "prompt_version": PROMPT_VERSION, "system_prompt": SYSTEM})
        write_json(run_dir / "config.json", cfg)
    predictions_path = run_dir / "predictions.jsonl"
    predictions = read_checkpoint(predictions_path)
    if [p["example_id"] for p in predictions] != [r["example_id"] for r in rows[:len(predictions)]]:
        raise ValueError("Checkpoint IDs differ from the frozen evaluation order")
    resumed_count = len(predictions)
    if resumed_count:
        print(f"Resuming {run_dir.name}: {resumed_count}/{len(rows)} saved; next prediction {resumed_count + 1}", flush=True)
    own_engine = engine is None
    status = "running"
    try:
        if own_engine:
            engine = CpuEngine(cfg)
        if engine.cfg["model"] != cfg["model"] or engine.cfg["inference"] != cfg["inference"] or engine.cfg["seed"] != cfg["seed"]:
            raise ValueError("Loaded engine differs from run configuration")
        # Preflight every prompt before starting expensive inference. Never truncate.
        prepared = []
        for row in rows:
            demos = selector.select(row["instruction"], cfg["shots_per_class"])
            prompt = render_prompt(row["instruction"], taxonomy, cfg["prompt_format"], demos)
            tokens = engine.tokenize(prompt)
            answer_budget = cfg["inference"]["max_new_tokens"] if cfg["mode"] == "generate" else max(len(engine.tokenize(prompt + label)) - len(tokens) for label in labels) + 1
            engine.check_context(tokens, answer_budget)
            prepared.append((row, demos, prompt))
        # Reconstruct saved prompts before appending anything to a recovered run.
        for saved_prediction, (row, demos, prompt) in zip(predictions, prepared):
            if (saved_prediction["instruction"] != row["instruction"] or saved_prediction["gold_label"] != row["label"]
                    or saved_prediction["prompt_sha256"] != prompt_digest(prompt)
                    or saved_prediction["rendered_prompt"] != prompt
                    or saved_prediction["demonstration_ids"] != [r["example_id"] for r in demos]
                    or saved_prediction["mode"] != cfg["mode"]):
                raise ValueError("Saved prediction inputs differ from the reconstructed prompt/configuration")
        with predictions_path.open("a", encoding="utf-8") as output, threadpool_limits(limits=cfg["inference"]["cpu_threads"]):
            for row, demos, prompt in prepared[len(predictions):]:
                if cfg["mode"] == "generate":
                    result = engine.generate(prompt)
                    result.update(parse_output(result["raw_output"], labels))
                else:
                    result = engine.score(prompt, labels, cfg["score_normalization"])
                record = {"example_id": row["example_id"], "group_id": row["group_id"], "instruction": row["instruction"],
                          "gold_label": row["label"], "flags": row.get("flags", ""), "flag_codes": row.get("flag_codes", []),
                          "mode": cfg["mode"], "model": cfg["model"]["base_id"], "seed": cfg["seed"],
                          "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_digest(prompt), "rendered_prompt": prompt,
                          "source_sha256": source["source_sha256"],
                          "demonstration_ids": [r["example_id"] for r in demos],
                          "demonstration_group_ids": [r["group_id"] for r in demos], **result}
                record["correct"] = record["parsed_prediction"] == record["gold_label"]
                append_checkpoint(output, record)
                predictions.append(record)
                if len(predictions) == 1 or len(predictions) % 10 == 0 or len(predictions) == len(rows):
                    print(f"{cfg['mode']} {cfg['prompt_format']} {cfg['shots_per_class']} shots/class {cfg['demonstration_selection']}: {len(predictions)}/{len(rows)}", flush=True)
        metrics, per_class, confusion = evaluate_predictions(predictions, labels)
        metrics.update({"scope": effective_scope, "evaluation_split": "train" if scope == "pilot_train" else "validation",
                        "model_load_seconds": engine.load_seconds,
                        "estimated_full_validation_hours": metrics["seconds_per_example"] * len(validation) / 3600})
        write_json(run_dir / "metrics.json", metrics)
        write_csv(run_dir / "per_class.csv", per_class, ["label", "precision", "recall", "f1", "support"])
        write_csv(run_dir / "confusion_matrix.csv", [dict(gold_label=label, **{p: int(n) for p, n in zip([*labels, INVALID], counts)}) for label, counts in zip(labels, confusion)], ["gold_label", *labels, INVALID])
        errors = [p for p in predictions if not p["correct"]]
        write_text(run_dir / "errors.jsonl", "".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in errors))
        if cfg["mode"] == "score":
            coverage = score_coverage(predictions)
            write_csv(run_dir / "validation_coverage.csv", coverage, list(coverage[0]))
        write_text(run_dir / "report.md", render_report(cfg, metrics, per_class, effective_scope))
        status = "complete"
    except BaseException:
        status = "interrupted_or_failed"
        raise
    finally:
        outputs = sorted(p for p in run_dir.iterdir() if p.is_file() and p.name != "manifest.json")
        max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest = {"status": status, "fingerprint": fingerprint, "scope": effective_scope,
                    "started_at_utc": json.loads(snapshot.read_text())["started_at_utc"],
                    "last_session_started_at_utc": started.isoformat(), "ended_at_utc": datetime.now(timezone.utc).isoformat(),
                    "session_seconds": time.perf_counter() - tick, "completed_examples": len(predictions), "expected_examples": len(rows),
                    "resumed_predictions": resumed_count, "resume_compatibility": migration,
                    "original_code": json.loads(snapshot.read_text())["code"],
                    "model": cfg["model"], "tokenizer": {"source": "embedded GGUF", "revision": cfg["model"]["revision"], "file_sha256": cfg["model"]["sha256"]},
                    "code": source, "prompt_version": PROMPT_VERSION, "backend": getattr(engine, "backend_info", None),
                    "split_manifest_sha256": sha256(ROOT / "data/splits/manifest.json"), "test_accessed": False,
                    "hardware": {"platform": platform.platform(), "machine": platform.machine(), "logical_cpu_count": os.cpu_count(),
                                 "cpu_threads": cfg["inference"]["cpu_threads"], "gpu_layers": 0, "process_peak_rss_bytes": int(max_rss * (1 if sys.platform == "darwin" else 1024))},
                    "python": sys.version, "packages": {name: version(name) for name in ["llama-cpp-python", "numpy", "scipy", "scikit-learn", "Jinja2", "MarkupSafe", "typing_extensions", "diskcache"]},
                    "outputs_sha256": {p.name: sha256(p) for p in outputs}}
        write_json(run_dir / "manifest.json", manifest)
        if own_engine and engine is not None:
            engine.close()
    print(json.dumps({"run_directory": str(run_dir), **metrics}), flush=True)
    return run_dir


def suite(cfg, engine=None, suite_dir=None, shot_counts=(1, 2)):
    validate_config(cfg)
    if not shot_counts or any(type(n) is not int or n not in {1, 2, 4} for n in shot_counts):
        raise ValueError("Suite shot counts must be drawn from 1, 2, 4")
    suite_dir = Path(os.path.abspath(suite_dir)) if suite_dir else ROOT / "results/validation" / cfg["name"] / "suites" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with suite_lock(suite_dir):
        own_engine = engine is None
        try:
            if own_engine:
                engine = CpuEngine(cfg)
            return _execute_suite(cfg, engine, suite_dir, shot_counts)
        finally:
            if own_engine and engine is not None:
                engine.close()


def _execute_suite(cfg, engine, suite_dir, shot_counts):
    validate_config(cfg)
    if not shot_counts or any(type(n) is not int or n not in {1, 2, 4} for n in shot_counts):
        raise ValueError("Suite shot counts must be drawn from 1, 2, 4")
    suite_dir = Path(os.path.abspath(suite_dir)) if suite_dir else ROOT / "results/validation" / cfg["name"] / "suites" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    suite_dir.mkdir(parents=True, exist_ok=True)
    suite_config = suite_configuration(cfg, shot_counts)
    if (suite_dir / "suite.json").exists() and json.loads((suite_dir / "suite.json").read_text()) != suite_config:
        raise ValueError("Suite configuration changed; use a new suite directory")
    write_json(suite_dir / "suite.json", suite_config, frozen=True)
    runs = []

    def execute(key, overrides):
        resolved = deepcopy(cfg)
        resolved.update(overrides)
        path = run(resolved, engine=engine, run_dir=suite_dir / key)
        metrics = json.loads((path / "metrics.json").read_text())
        item = {"configuration": key, "path": str(path.relative_to(ROOT)), "config": resolved, "metrics": metrics}
        runs.append(item)
        return item

    def best(items):
        return min(items, key=lambda x: (-x["metrics"]["macro_f1"], x["metrics"]["invalid_output_rate"], x["configuration"]))

    zero = [execute(f"zero_{fmt}_generate", {"mode": "generate", "prompt_format": fmt, "shots_per_class": 0}) for fmt in ["labels", "definitions", "grouped"]]
    chosen_zero = best(zero)
    few = []
    for shots in shot_counts:
        for method in ["balanced_random", "balanced_similarity"]:
            few.append(execute(f"few_{shots}_{method}_generate", {"mode": "generate", "prompt_format": chosen_zero["config"]["prompt_format"], "shots_per_class": shots, "demonstration_selection": method}))
    chosen_few = best(few)
    # A matched inference-mode ablation, using prompts selected by generation.
    for name, chosen in [("zero_selected_score", chosen_zero), ("few_selected_score", chosen_few)]:
        resolved = chosen["config"]
        execute(name, {key: resolved[key] for key in ["prompt_format", "shots_per_class", "demonstration_selection"]} | {"mode": "score"})
    summary = {"status": "complete", **suite_config, "test_accessed": False, "runs": runs,
               "selected_zero_generation": chosen_zero["configuration"], "selected_few_generation": chosen_few["configuration"],
               "selection_note": "Subset selection is exploratory when validation_examples_per_class is set. Scoring uses generation-selected prompts; it is a matched ablation, not an independent scoring-prompt search."}
    write_json(suite_dir / "summary.json", summary)
    fields = ["configuration", "scope", "examples", "accuracy", "macro_f1", "invalid_output_rate", "seconds_per_example", "mean_prompt_tokens", "estimated_full_validation_hours"]
    write_csv(suite_dir / "comparison.csv", [{"configuration": r["configuration"], **{key: r["metrics"][key] for key in fields if key != "configuration"}} for r in runs], fields)
    lines = ["# CPU LLM experiment comparison", "", f"Model: `{cfg['model']['base_id']}`; `{cfg['model']['quantization']}`; CPU only.", "",
             "Scope: **" + runs[0]["metrics"]["scope"] + "**. Each configuration uses the same evaluation IDs. The test set was not loaded.", "",
             "| Configuration | N | Accuracy | Macro-F1 | Invalid rate | Seconds/message |", "|---|---:|---:|---:|---:|---:|"]
    for item in runs:
        m = item["metrics"]
        lines.append(f"| {item['configuration']} | {m['examples']} | {m['accuracy']:.2%} | {m['macro_f1']:.2%} | {m['invalid_output_rate']:.2%} | {m['seconds_per_example']:.3f} |")
    lines += ["", summary["selection_note"], "", "Scoring selects a valid label by construction; its invalid rate does not measure instruction following. Relative candidate scores are uncalibrated. Coverage tables are descriptive validation analyses, not a deployed review policy.", "",
              f"Selected zero-shot generation: `{chosen_zero['configuration']}`. Selected few-shot generation: `{chosen_few['configuration']}`.", "",
              f"Artifacts: `{suite_dir.relative_to(ROOT)}`.", ""]
    write_text(suite_dir / "report.md", "\n".join(lines))
    pointer_name = "latest_subset_suite.json" if cfg["validation_examples_per_class"] is not None else "latest_full_suite.json"
    write_json(ROOT / "results/validation" / cfg["name"] / pointer_name,
               {"path": str(suite_dir.relative_to(ROOT)), "summary_sha256": sha256(suite_dir / "summary.json")})
    print(f"Suite complete: {suite_dir}", flush=True)
    return suite_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pilot", "run", "suite", "status"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/llm.json")
    parser.add_argument("--mode", choices=["generate", "score"])
    parser.add_argument("--prompt-format", choices=["labels", "definitions", "grouped"])
    parser.add_argument("--shots-per-class", type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--selection", choices=["balanced_random", "balanced_similarity"])
    parser.add_argument("--examples-per-class", type=int, help="Explicit exploratory validation subset; omit for full validation")
    parser.add_argument("--score-normalization", choices=["sum", "mean"])
    resuming = parser.add_mutually_exclusive_group()
    resuming.add_argument("--resume", type=Path, help="Existing run/suite directory; exact configuration and source must match")
    resuming.add_argument("--resume-latest", action="store_true", help="Find the most recent matching suite and reuse its saved predictions")
    resuming.add_argument("--new", action="store_true", help="Start a new suite explicitly")
    parser.add_argument("--dry-run", action="store_true", help="Validate recovery and show progress without loading the model or running predictions")
    parser.add_argument("--shot-counts", type=int, nargs="+", default=[1, 2], choices=[1, 2, 4])
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for argument, key in [("mode", "mode"), ("prompt_format", "prompt_format"), ("shots_per_class", "shots_per_class"),
                          ("selection", "demonstration_selection"), ("examples_per_class", "validation_examples_per_class"), ("score_normalization", "score_normalization")]:
        value = getattr(args, argument)
        if value is not None:
            cfg[key] = value
    validate_config(cfg)
    if args.command in {"pilot", "run"} and (args.resume_latest or args.new or args.dry_run):
        parser.error("--resume-latest, --new, and --dry-run apply to suites/status")
    if args.command in {"suite", "status"}:
        destination = args.resume
        if destination is None and (args.resume_latest or args.command == "status" or args.dry_run):
            destination = find_latest_suite(ROOT / "results/validation" / cfg["name"] / "suites", cfg, args.shot_counts)
        if destination is not None:
            progress = validate_saved_suite(destination, cfg, args.shot_counts)
            print_progress(progress)
            if args.command == "status" or args.dry_run:
                return
        elif args.command == "status" or args.dry_run:
            print("No matching saved suite. A normal run will start a new suite.", flush=True)
            return
        suite(cfg, suite_dir=destination, shot_counts=args.shot_counts)
        return
    if args.command == "run":
        run(cfg, run_dir=args.resume)
        return
    engine = CpuEngine(cfg)
    try:
        if args.command == "pilot":
            if args.resume:
                raise ValueError("Use run/suite --resume for checkpoints")
            # Training pilots test wiring, not model quality; report them separately.
            for shots in [0, 2]:
                for mode in ["generate", "score"]:
                    resolved = deepcopy(cfg)
                    resolved.update({"mode": mode, "shots_per_class": shots})
                    run(resolved, engine=engine, scope="pilot_train")
            for mode in ["generate", "score"]:
                resolved = deepcopy(cfg)
                resolved.update({"mode": mode, "shots_per_class": 0, "validation_examples_per_class": args.examples_per_class or 1})
                run(resolved, engine=engine)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
