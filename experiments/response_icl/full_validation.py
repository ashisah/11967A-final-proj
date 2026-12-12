"""Run the selected original-model ICL condition on every validation message."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import time
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from experiments.response_icl import run
from src.common import ROOT, digest, sha256, write_json

CONDITION = "qwen15b/guided_shots1"
EXPECTED_EXAMPLES = 1019


def verify_package():
    manifest_path = ROOT / "RESPONSE_ICL_FULL_BUNDLE_MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name, expected in {**manifest["files_sha256"], **manifest["required_files_sha256"]}.items():
            if sha256(ROOT / name) != expected:
                raise ValueError(f"Full-validation package checksum mismatch: {name}")
    run.verify_package()


def selected_source(source):
    state = json.loads((source / "suite.json").read_text())
    if state["status"] != "complete" or CONDITION not in state["conditions"]:
        raise ValueError("The original ICL screen must be complete and contain the chosen condition")
    run.verify_completed(source, state)
    for name, expected in state["source_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"ICL screen source changed: {name}; preserve the screened prompt/code")
    config = deepcopy(state["config"])
    config["models"] = {"qwen15b": config["models"]["qwen15b"]}
    config["variants"] = ["guided"]
    config["shots_per_intent"] = [1]
    return state, config


def verify_material(source, state, queries, demos, policy):
    ids = [r["example_id"] for r in queries]
    if len(ids) != EXPECTED_EXAMPLES or len(set(ids)) != EXPECTED_EXAMPLES:
        raise ValueError("Expected all 1,019 distinct validation messages")
    if any(row["split"] != "validation" for row in queries):
        raise ValueError("Only validation messages may be generated")
    demo_ids = [r["example_id"] for r in demos[1]]
    if len(demo_ids) != 12 or demo_ids != state["demonstration_ids"]["1"]:
        raise ValueError("Use the exact same twelve training demonstrations in the same order")
    lookup = {row["example_id"]: row for row in queries}
    records = [json.loads(line) for line in (source / CONDITION / "predictions.jsonl").read_text().splitlines()]
    for old in records:
        row = lookup[old["example_id"]]
        if old.get("adapter") is not None or old["demonstration_ids"] != demo_ids:
            raise ValueError("Source screen adapter/demonstration mismatch")
        if any(old[field] != row[field] for field in ("instruction", "allowed_context", "reference_response")):
            raise ValueError("Screen message, evidence or reference changed")
        if old["exact_prompt"] != run.render_prompt(row, policy, demos[1], "guided"):
            raise ValueError("Full-validation prompts differ from the screened guided prompt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--source-suite", type=Path, default=ROOT / "results/responses/icl_gpu/screen-v1")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/responses/icl_gpu/full-validation-v1")
    parser.add_argument("--specialist-batch", type=Path, default=ROOT / "results/responses/specialists/sequential-v1")
    parser.add_argument("--hourly-rate", type=float, help="Verified whole-instance USD/hour; optional")
    args = parser.parse_args()
    if args.hourly_rate is not None and (not math.isfinite(args.hourly_rate) or args.hourly_rate < 0):
        parser.error("Hourly rate must be finite and nonnegative")
    verify_package()
    source, suite = args.source_suite.resolve(), args.run_dir.resolve()
    if suite == source or suite.is_relative_to(source):
        raise ValueError("Use a separate run directory; preserve the screen and its metrics")
    # The BERTScore job also holds this lock, so the GPU screen/scorer cannot overlap this run.
    with (source / ".suite.lock").open("a") as source_lock:
        try:
            fcntl.flock(source_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("The ICL screen or its BERTScore job is still running") from None
        screened, config = selected_source(source)
        data_cfg, policy, queries, demos = run.material(config, full=True)
        verify_material(source, screened, queries, demos, policy)
        maximum = run.preflight(config, queries, demos, policy, run.primary_tokenizer(config))
        run.emit("response_icl_full_audit", condition=CONDITION, conditions=1,
                 examples_per_condition=len(queries), total_replies=len(queries),
                 demonstrations=len(demos[1]), same_demonstrations_and_prompt_as_screen=True,
                 primary_max_prompt_tokens=maximum, adapter=None, precision=config["precision"],
                 bertscore_computed=False, test_accessed=False)
        if args.audit_only:
            return
        suite.mkdir(parents=True, exist_ok=True)
        with (suite / ".suite.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("The full-validation ICL job is already running") from None
            sources = {**screened["source_sha256"], str(Path(__file__).relative_to(ROOT)): sha256(Path(__file__))}
            identity = {"config": config, "models": ["qwen15b"], "prompt_version": run.PROMPT_VERSION,
                        "source_sha256": sources, "source_screen_fingerprint": screened["fingerprint"],
                        "selected_condition": CONDITION, "query_ids": [r["example_id"] for r in queries],
                        "demonstration_ids": {"1": [r["example_id"] for r in demos[1]]},
                        "dataset_manifest_sha256": sha256(ROOT / data_cfg["output_dir"] / "manifest.json"),
                        "runtime_packages": {p: version(p) for p in ("torch", "numpy", "transformers", "tokenizers", "safetensors")}}
            fingerprint = digest(json.dumps(identity, sort_keys=True))
            previous = json.loads((suite / "suite.json").read_text()) if (suite / "suite.json").exists() else {}
            if previous and previous["fingerprint"] != fingerprint:
                raise ValueError("Source/data/settings/libraries changed; use a new --run-dir")
            if previous.get("status") == "complete":
                run.verify_completed(suite, previous)
                run.emit("already_complete", run_dir=str(suite), condition=CONDITION, examples=len(queries))
                return
            for name, expected in sources.items():
                target = suite / "source_snapshot" / name
                if target.exists():
                    if sha256(target) != expected:
                        raise ValueError("Source snapshot checksum mismatch")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes((ROOT / name).read_bytes())
            state = {**previous, **identity, "fingerprint": fingerprint, "status": "waiting_for_training",
                     "scope": "full validation", "test_accessed": False, "bertscore_computed": False,
                     "sessions": previous.get("sessions", [])}
            write_json(suite / "suite.json", state)
            started, active = time.perf_counter(), None
            try:
                with run.wait_for_specialists(args.specialist_batch.resolve()):
                    state["status"] = "running"
                    active = time.perf_counter()
                    write_json(suite / "suite.json", state)
                    run.run_suite(config, ["qwen15b"], suite, queries, demos, policy, fingerprint, state)
                    state.update(status="complete", active_session_seconds=time.perf_counter() - active)
            except BaseException as exc:
                state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
                raise
            finally:
                elapsed = time.perf_counter() - started
                active_seconds = time.perf_counter() - active if active is not None else 0.0
                state["sessions"].append({"status": state["status"], "wall_seconds_including_wait": elapsed,
                    "active_seconds": active_seconds, "waiting_seconds": elapsed - active_seconds,
                    "hourly_rate_usd": args.hourly_rate,
                    "active_compute_estimate_usd": active_seconds / 3600 * args.hourly_rate if args.hourly_rate is not None else None,
                    "ended_at_utc": datetime.now(timezone.utc).isoformat()})
                state["total_recorded_active_seconds"] = sum(s["active_seconds"] for s in state["sessions"])
                write_json(suite / "suite.json", state)
        run.emit("response_icl_full_complete", run_dir=str(suite), conditions=1, examples=len(queries))


if __name__ == "__main__":
    main()
