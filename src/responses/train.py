"""Audit, GPU-pilot, or fine-tune an independent response adapter; no test data."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from ..common import ROOT, digest, sha256, write_json, write_jsonl
from .data import load_response_split, read_config, source_fingerprint
from .grounding import GROUPS, INTENT_GROUP
from .prompting import PROMPT_VERSION, encode_row, messages_for


def partition_rows(train, validation, cfg):
    partition = cfg["partition"]
    if partition not in {"generalist", *GROUPS}:
        raise ValueError(f"Unknown response partition: {partition}")
    for rows in (train, validation):
        for row in rows:
            if row["gold_intent"] not in INTENT_GROUP or row["gold_specialist"] != INTENT_GROUP[row["gold_intent"]]:
                raise ValueError(f"Invalid intent/specialist membership: {row['example_id']}")
    if partition == "generalist":
        return train, validation
    if set(cfg.get("intents", [])) != set(GROUPS[partition]):
        raise ValueError("Specialist intents must match the frozen group mapping")
    if cfg.get("initialization") != "original_base_fresh_lora":
        raise ValueError("Specialists must declare original_base_fresh_lora initialization")
    selected = tuple([r for r in rows if r["gold_intent"] in GROUPS[partition]] for rows in (train, validation))
    if any(not rows for rows in selected):
        raise ValueError("An empty specialist partition cannot be trained or validated")
    return selected


def load_material(cfg):
    data_cfg = read_config(cfg["dataset_config"])
    policy = json.loads((ROOT / data_cfg["policy_file"]).read_text())
    train, manifest = load_response_split("train", data_cfg)
    validation, _ = load_response_split("validation", data_cfg)
    train, validation = partition_rows(train, validation, cfg)
    return data_cfg, policy, train, validation, manifest


def fresh_lora_model(cfg, dtype, device):
    """Always load original backbone weights and create a NEW adapter.

    Resuming this adapter's own optimizer/checkpoint is a later, separate step.
    No generalist/specialist adapter path is accepted here.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    if cfg["partition"] != "generalist":
        original = read_config("configs/responses/generalist_lora.v1.json")
        if any(cfg[key] != original[key] for key in ("model_id", "model_revision", "tokenizer_revision")):
            raise ValueError("Specialists must start from the pinned original Qwen checkpoint")
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["model_revision"],
            cache_dir=ROOT / "models/hf", trust_remote_code=False, use_safetensors=True,
            torch_dtype=dtype, attn_implementation=cfg["attention_implementation"]).to(device)
    if getattr(model, "peft_config", None):
        raise ValueError("Backbone already has an adapter; fresh original weights are required")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]))
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def load_tokenizer(cfg):
    from transformers import AutoTokenizer
    path = ROOT / cfg["tokenizer_cache"]
    lock = json.loads((path / "provenance.json").read_text())
    if lock["model_id"] != cfg["model_id"] or lock["revision"] != cfg["tokenizer_revision"]:
        raise ValueError("Tokenizer provenance mismatch")
    for name, expected in lock["sha256"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Tokenizer checksum changed: {name}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "right"
    return tokenizer


def audit_tokens(cfg):
    import numpy as np
    data_cfg, policy, train, validation, manifest = load_material(cfg)
    tokenizer = load_tokenizer(cfg)
    encoded = {}
    statistics = {}
    for name, rows in [("train", train), ("validation", validation)]:
        encoded[name] = [encode_row(r, policy, tokenizer, cfg["max_sequence_length"]) for r in rows]
        lengths = [len(r["input_ids"]) for r in encoded[name]]
        targets = [r["response_tokens"] for r in encoded[name]]
        statistics[name] = {"examples": len(rows), "max_total_tokens": max(lengths), "p95_total_tokens": float(np.quantile(lengths, 0.95)),
                            "total_assistant_tokens": sum(targets), "mean_assistant_tokens": float(np.mean(targets)), "truncated_examples": 0}
    report = {"model_id": cfg["model_id"], "revision": cfg["model_revision"], "tokenizer_revision": cfg["tokenizer_revision"],
              "prompt_version": PROMPT_VERSION, "max_sequence_length": cfg["max_sequence_length"], "statistics": statistics,
              "dataset_manifest_sha256": sha256(ROOT / data_cfg["output_dir"] / "manifest.json"),
              "configuration_sha256": digest(json.dumps(cfg, sort_keys=True)), "test_accessed": False}
    path = (ROOT / data_cfg["output_dir"] / "token_audit.json") if cfg["partition"] == "generalist" else (
        ROOT / "results/responses/audits" / f"token_audit.{cfg['partition']}.json")
    write_json(path, report)
    print(json.dumps(report, indent=2), flush=True)
    return tokenizer, policy, train, validation, encoded, report


def pilot_subset(rows, count, seed):
    selected = []
    for label in sorted({r["gold_intent"] for r in rows}):
        candidates = sorted((r for r in rows if r["gold_intent"] == label), key=lambda r: digest(f"{seed}:pilot:{r['example_id']}"))
        selected.extend(candidates[:count])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["audit", "pilot", "train"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/responses/generalist_lora.v1.json")
    parser.add_argument("--resume", type=Path, help="Existing run directory; source/data/config must match exactly")
    parser.add_argument("--run-dir", type=Path, help="New run directory, used by the sequential specialist launcher")
    parser.add_argument("--hourly-rate", type=float, help="Actual USD/hour for the whole EC2 instance; optional cost estimate")
    args = parser.parse_args()
    if args.resume and args.run_dir:
        parser.error("Use either --run-dir for a fresh adapter or --resume for that adapter's own checkpoint")
    cfg = json.loads(args.config.read_text())
    if args.hourly_rate is not None and args.hourly_rate < 0:
        parser.error("Hourly rate must be nonnegative")
    if args.mode == "audit":
        audit_tokens(cfg)
        return
    import numpy as np
    import torch
    from .training import optimize, synchronize
    if not torch.cuda.is_available():
        raise RuntimeError("GPU training requires an NVIDIA CUDA device. Run 'audit' locally, then use the EC2 GPU for pilot/train.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU to this independent adapter job using CUDA_VISIBLE_DEVICES; do not launch it under DDP")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg["precision"]]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16; select a compatible declared precision/configuration")
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"]); torch.cuda.manual_seed_all(cfg["seed"])
    torch.set_num_threads(4)
    tokenizer, policy, train, validation, encoded, token_audit = audit_tokens(cfg)
    data_cfg = read_config(cfg["dataset_config"])
    source = source_fingerprint()
    fingerprint = digest(json.dumps({"source": source, "config": cfg, "mode": args.mode, "dataset": token_audit["dataset_manifest_sha256"], "tokenizer": sha256(ROOT / cfg["tokenizer_cache"] / "provenance.json")}, sort_keys=True))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    default_parent = ROOT / "results/responses" / ("pilots" if args.mode == "pilot" else "generalist")
    if cfg["partition"] != "generalist":
        default_parent = ROOT / "results/responses" / ("specialist_pilots" if args.mode == "pilot" else "specialists") / cfg["partition"]
    run_dir = args.resume.resolve() if args.resume else (args.run_dir.resolve() if args.run_dir else default_parent / stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = (run_dir / ".run.lock").open("a")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another process already owns this training run") from None
    resume_checkpoint = None
    previous = None
    if not args.resume and (run_dir / "run.json").exists():
        raise ValueError("Run directory already contains a run; use --resume rather than replacing it")
    if args.resume:
        previous = json.loads((run_dir / "run.json").read_text())
        if previous["fingerprint"] != fingerprint:
            raise ValueError("Resume source/data/configuration mismatch")
        if previous["status"] == "complete":
            print(f"Already complete: {run_dir}")
            return
        pointer = json.loads((run_dir / "latest_checkpoint.json").read_text())
        resume_checkpoint = run_dir / pointer["path"]
        if sha256(resume_checkpoint / "manifest.json") != pointer["manifest_sha256"]:
            raise ValueError("Latest-checkpoint manifest checksum mismatch")
        # Archive incomplete checkpoint writes; never present them as recoverable.
        for partial in run_dir.glob("checkpoint-*.writing"):
            partial.rename(partial.with_name("interrupted-" + stamp + "-" + partial.name))
    started = time.perf_counter()
    hardware = {"platform": platform.platform(), "gpu": torch.cuda.get_device_name(0), "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                "visible_gpus": torch.cuda.device_count(), "torch": torch.__version__, "cuda": torch.version.cuda, "aws": cfg["aws"]}
    meta = {"status": "running", "mode": args.mode, "scope": "training/validation subset" if args.mode == "pilot" else "full frozen train/validation",
            "fingerprint": fingerprint, "source": source, "configuration": cfg, "hardware": hardware,
            "packages": {p: version(p) for p in ["numpy", "torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors"]},
            "test_accessed": False, "started_at_utc": datetime.now(timezone.utc).isoformat(), "data_audit": token_audit,
            "sessions": previous.get("sessions", []) if previous else []}
    meta["initialization"] = {"base_model_id": cfg["model_id"], "base_model_revision": cfg["model_revision"],
                              "adapter": "fresh_lora", "initial_adapter": None,
                              "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None}
    environment = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (run_dir / ("environment-" + stamp + ".txt")).write_text(environment)
    write_json(run_dir / "run.json", meta)
    try:
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(cfg["model_id"], "model.safetensors", revision=cfg["model_revision"], cache_dir=ROOT / "models/hf")
        meta["base_weights_sha256"] = sha256(weights)
        model = fresh_lora_model(cfg, dtype, "cuda:0")
        model.print_trainable_parameters()
        meta["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        meta["total_parameters"] = sum(p.numel() for p in model.parameters())
        if args.mode == "pilot":
            train = pilot_subset(train, cfg["pilot"]["train_examples_per_intent"], cfg["seed"])
            validation = pilot_subset(validation, cfg["pilot"]["validation_examples_per_intent"], cfg["seed"])
            encoded = {"train": [encode_row(r, policy, tokenizer, cfg["max_sequence_length"]) for r in train],
                       "validation": [encode_row(r, policy, tokenizer, cfg["max_sequence_length"]) for r in validation]}
        meta["example_counts"] = {"train": len(train), "validation": len(validation)}
        meta["example_ids_sha256"] = {name: digest(json.dumps([r["example_id"] for r in rows]))
                                      for name, rows in (("train", train), ("validation", validation))}
        torch.cuda.reset_peak_memory_stats()
        progress = optimize(model, encoded["train"], encoded["validation"], tokenizer, cfg, run_dir, fingerprint,
                            "cuda:0", dtype, resume_checkpoint, cfg["pilot"]["optimizer_steps"] if args.mode == "pilot" else None)
        model.save_pretrained(run_dir / "final_adapter", safe_serialization=True)
        tokenizer.save_pretrained(run_dir / "final_adapter")
        if args.mode == "pilot":
            # Pilot generation spans all 12 intents and is explicitly not full validation.
            # Restore the selected best adapter weights without stacking another adapter.
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(str(run_dir / "best_adapter/adapter_model.safetensors")))
            model.eval()
            samples = []
            for row in validation:
                inputs = tokenizer.apply_chat_template(messages_for(row, policy), tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda:0")
                synchronize("cuda:0"); tick = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(inputs, attention_mask=torch.ones_like(inputs), do_sample=False, max_new_tokens=cfg["pilot"]["max_new_tokens"], use_cache=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                synchronize("cuda:0")
                generated = output[0, inputs.shape[1]:]
                samples.append({"example_id": row["example_id"], "gold_intent": row["gold_intent"], "instruction": row["instruction"], "allowed_context": row["allowed_context"],
                                "reference_response": row["reference_response"], "raw_response": tokenizer.decode(generated, skip_special_tokens=True),
                                "generated_tokens": len(generated), "generation_seconds": time.perf_counter() - tick, "scope": "pilot_validation_subset"})
            write_jsonl(run_dir / "pilot_predictions.jsonl", samples)
        synchronize("cuda:0")
        duration = time.perf_counter() - started
        hourly = args.hourly_rate if args.hourly_rate is not None else cfg["aws"]["instance_hourly_usd"]
        meta.update(status="complete", progress=progress, session_wall_seconds=duration,
                    peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(), peak_reserved_gpu_bytes=torch.cuda.max_memory_reserved(),
                    session_active_instance_compute_estimate_usd=duration / 3600 * hourly if hourly is not None else None,
                    hourly_rate_usd=hourly, cost_scope="This session from model loading onward; excludes earlier provisioning/idle time and storage. Not an invoice.")
        meta["outputs_sha256"] = {str(p.relative_to(run_dir)): sha256(p) for p in [run_dir / "best_adapter/adapter_model.safetensors", run_dir / "final_adapter/adapter_model.safetensors", run_dir / "best_validation.json", run_dir / "training_log.jsonl"]}
        print(json.dumps({"run_dir": str(run_dir), "status": "complete", "best_validation": json.loads((run_dir / "best_validation.json").read_text()), "session_wall_seconds": duration}, indent=2))
    except BaseException as exc:
        meta.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc), session_wall_seconds=time.perf_counter() - started)
        raise
    finally:
        meta["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        hourly = args.hourly_rate if args.hourly_rate is not None else cfg["aws"]["instance_hourly_usd"]
        session = {k: meta[k] for k in ["started_at_utc", "ended_at_utc", "status", "session_wall_seconds"]}
        session["hourly_rate_usd"] = hourly
        session["active_instance_estimate_usd"] = meta["session_wall_seconds"] / 3600 * hourly if hourly is not None else None
        meta["sessions"].append(session)
        meta["total_recorded_session_seconds"] = sum(s["session_wall_seconds"] for s in meta["sessions"])
        meta["total_recorded_active_instance_estimate_usd"] = sum(s["active_instance_estimate_usd"] for s in meta["sessions"]) if all(s["active_instance_estimate_usd"] is not None for s in meta["sessions"]) else None
        write_json(run_dir / "run.json", meta)
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()


if __name__ == "__main__":
    main()
