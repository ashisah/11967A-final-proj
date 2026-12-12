"""Run four independent specialist fine-tunes sequentially on one GPU."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ..common import ROOT, sha256, write_json
from .data import load_response_split, read_config, source_fingerprint
from .grounding import GROUPS
from .train import load_material

ORDER = ("orders", "delivery", "refunds", "escalation")


def configurations():
    original = read_config("configs/responses/generalist_lora.v1.json")
    configs = {}
    for group in ORDER:
        cfg = read_config(f"configs/responses/{group}_lora.v1.json")
        expected = {**original, "run_name": f"harborlight-{group}-lora-v1", "partition": group,
                    "intents": GROUPS[group], "initialization": "original_base_fresh_lora"}
        if cfg != expected:
            raise ValueError(f"{group}: configuration must preserve the generalist's original backbone and hyperparameters")
        configs[group] = cfg
    return configs


def partition_audit(configs):
    counts, partitions = {}, {"train": [], "validation": []}
    for group, cfg in configs.items():
        _, _, train, validation, _ = load_material(cfg)
        counts[group] = {"train": len(train), "validation": len(validation),
                         "optimizer_steps": cfg["epochs"] * math.ceil(len(train) / (cfg["microbatch_size"] * cfg["gradient_accumulation_steps"]))}
        for name, rows in (("train", train), ("validation", validation)):
            partitions[name].extend(r["example_id"] for r in rows)
    for name, ids in partitions.items():
        generalist, _ = load_response_split(name)
        if len(ids) != len(set(ids)) or set(ids) != {r["example_id"] for r in generalist}:
            raise ValueError(f"Specialist {name} sets must be disjoint and cover the full generalist set")
    return counts


def verify_update():
    path = ROOT / "SPECIALISTS_BUNDLE_MANIFEST.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        for relative, expected in manifest["files_sha256"].items():
            if sha256(ROOT / relative) != expected:
                raise ValueError(f"Specialist upload checksum mismatch: {relative}")
        if source_fingerprint() != manifest["source"]:
            raise ValueError("Specialist source/configuration fingerprint does not match the upload")
        cfg = read_config()
        if sha256(ROOT / cfg["output_dir"] / "manifest.json") != manifest["required_dataset_manifest_sha256"]:
            raise ValueError("Specialist upload requires the original frozen response dataset")


def existing_action(run_dir, cfg, source, dataset_sha):
    """Only skip or resume THIS specialist's compatible run; never import adapters."""
    path = run_dir / "run.json"
    if not path.exists():
        return "fresh"
    meta = json.loads(path.read_text())
    if (meta["configuration"] != cfg or meta["source"] != source or meta["mode"] != "train"
            or meta["data_audit"]["dataset_manifest_sha256"] != dataset_sha):
        raise ValueError(f"Run source/data/configuration mismatch: {run_dir}")
    if meta.get("initialization", {}).get("adapter") != "fresh_lora" or meta["initialization"].get("initial_adapter") is not None:
        raise ValueError(f"Run was not initialized from the original backbone and a fresh adapter: {run_dir}")
    if meta["status"] == "complete":
        for relative, expected in meta["outputs_sha256"].items():
            if sha256(run_dir / relative) != expected:
                raise ValueError(f"Completed specialist artifact checksum mismatch: {relative}")
        return "skip"
    if not (run_dir / "latest_checkpoint.json").exists():
        raise ValueError(f"No resumable checkpoint in {run_dir}. Preserve it and use a new --batch-dir for a fresh sequence.")
    return "resume"


def child_command(group, run_dir, action, hourly_rate=None):
    command = [sys.executable, "-u", "-m", "src.responses.train", "train", "--config",
               str(ROOT / f"configs/responses/{group}_lora.v1.json"),
               "--resume" if action == "resume" else "--run-dir", str(run_dir)]
    if hourly_rate is not None:
        command.extend(["--hourly-rate", str(hourly_rate)])
    return command


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, default=ROOT / "results/responses/specialists/sequential-v1")
    parser.add_argument("--hourly-rate", type=float, help="Verified whole-instance USD/hour; optional")
    parser.add_argument("--audit-only", action="store_true", help="Check partitions/configuration without starting training")
    args = parser.parse_args()
    if args.hourly_rate is not None and (not math.isfinite(args.hourly_rate) or args.hourly_rate < 0):
        parser.error("Hourly rate must be finite and nonnegative")
    verify_update()
    configs = configurations()
    counts = partition_audit(configs)
    print(json.dumps({"event": "specialist_preflight", "order": ORDER, "counts": counts,
                      "initialization": "Original Qwen backbone plus a NEW LoRA adapter per process",
                      "group_instruction_added": False, "test_accessed": False}, indent=2), flush=True)
    if args.audit_only:
        return
    batch = args.batch_dir.resolve()
    batch.mkdir(parents=True, exist_ok=True)
    lock = (batch / ".queue.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("This specialist sequence already has a running launcher") from None
    source = source_fingerprint()
    data_cfg = read_config()
    dataset_sha = sha256(ROOT / data_cfg["output_dir"] / "manifest.json")
    plan = {"order": list(ORDER), "source": source, "dataset_manifest_sha256": dataset_sha,
            "configurations": configs, "counts": counts, "test_accessed": False}
    try:
        write_json(batch / "plan.json", plan, frozen=True)
    except BaseException:
        lock.close()
        raise
    status_path = batch / "queue.json"
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    state = {"status": "running", "started_at_utc": utc_now(), "jobs": previous.get("jobs", {}),
             "order": list(ORDER), "test_accessed": False, "sessions": previous.get("sessions", [])}
    started = time.perf_counter()
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                   "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
    try:
        for group in ORDER:
            run_dir = batch / group
            action = existing_action(run_dir, configs[group], source, dataset_sha)
            state["current_specialist"] = group
            state["jobs"][group] = {"status": "complete" if action == "skip" else "running", "action": action, "run_dir": str(run_dir)}
            write_json(status_path, state)
            print(json.dumps({"event": "specialist_start", "specialist": group, "action": action, "run_dir": str(run_dir)}), flush=True)
            if action != "skip":
                run_dir.mkdir(parents=True, exist_ok=True)
                command = child_command(group, run_dir, action, args.hourly_rate)
                # A new OS process loads ORIGINAL model weights and its own new adapter.
                # Wait for it to exit before launching the next specialist.
                with (run_dir / "console.log").open("a", encoding="utf-8") as console:
                    with subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                        for line in process.stdout:
                            console.write(line); console.flush()
                            print(line, end="", flush=True)
                        returncode = process.wait()
                if returncode:
                    raise RuntimeError(f"{group} exited with code {returncode}; sequence stopped. See {run_dir / 'console.log'}")
                if existing_action(run_dir, configs[group], source, dataset_sha) != "skip":
                    raise RuntimeError(f"{group} did not produce a complete training run")
            meta = json.loads((run_dir / "run.json").read_text())
            best = json.loads((run_dir / "best_validation.json").read_text())
            state["jobs"][group].update(status="complete", best_validation=best,
                    recorded_training_seconds=meta["total_recorded_session_seconds"],
                    recorded_compute_estimate_usd=meta.get("total_recorded_active_instance_estimate_usd"))
            write_json(status_path, state)
            print(json.dumps({"event": "specialist_complete", "specialist": group, "best_validation": best}), flush=True)
        state.update(status="complete", current_specialist=None)
    except BaseException as exc:
        state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
        group = state.get("current_specialist")
        if group:
            state["jobs"].setdefault(group, {})["status"] = state["status"]
        raise
    finally:
        state["sessions"].append({"started_at_utc": state["started_at_utc"], "ended_at_utc": utc_now(),
                                  "status": state["status"], "launcher_wall_seconds": time.perf_counter() - started})
        state["total_recorded_training_seconds"] = sum(j.get("recorded_training_seconds", 0) for j in state["jobs"].values())
        write_json(status_path, state)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    print(json.dumps({"status": state["status"], "batch_dir": str(batch), "jobs": state["jobs"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
