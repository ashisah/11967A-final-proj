"""Resumable GPU prompt comparisons; original models only, no LoRA or training."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from analysis.local_response_icl import PROMPT_VERSION, choose_examples, render_prompt, select_queries
from src.common import ROOT, digest, sha256, write_json, write_jsonl
from src.responses.data import load_response_split, read_config

CONFIG = ROOT / "experiments/response_icl/config.v1.json"


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def emit(event, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def verify_package():
    path = ROOT / "RESPONSE_ICL_BUNDLE_MANIFEST.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        for relative, expected in {**manifest["files_sha256"], **manifest["required_files_sha256"]}.items():
            if file_hash(ROOT / relative) != expected:
                raise ValueError(f"Response ICL package/input checksum mismatch: {relative}")


def material(config, full=False):
    data_cfg = read_config()
    train, _ = load_response_split("train", data_cfg)
    validation, _ = load_response_split("validation", data_cfg)
    queries = select_queries(validation, config["validation_examples_per_intent"], full=full)
    policy = json.loads((ROOT / data_cfg["policy_file"]).read_text())
    demonstrations = {count: choose_examples(train, count, config["seed"]) for count in config["shots_per_intent"]}
    return data_cfg, policy, queries, demonstrations


def conditions(config, models):
    return [(model, variant, shots) for model in models for variant in config["variants"] for shots in config["shots_per_intent"]]


def primary_tokenizer(config):
    from src.responses.train import load_tokenizer
    model = config["models"]["qwen15b"]
    return load_tokenizer({"model_id": model["model_id"], "tokenizer_revision": model["revision"],
                           "tokenizer_cache": model["tokenizer_cache"]})


def preflight(config, queries, demonstrations, policy, tokenizer):
    maximum = 0
    for variant in config["variants"]:
        for shots in config["shots_per_intent"]:
            for row in queries:
                prompt = render_prompt(row, policy, demonstrations[shots], variant)
                length = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
                if length + config["max_new_tokens"] > config["context_tokens"]:
                    raise ValueError(f"{row['example_id']} requires {length}+{config['max_new_tokens']} tokens; no text was truncated")
                if config["score_reference_nll"]:
                    reference_length = len(tokenizer(prompt + row["reference_response"] + tokenizer.eos_token,
                                                     add_special_tokens=False)["input_ids"])
                    if reference_length > config["context_tokens"]:
                        raise ValueError("Reference scoring would overflow the declared context")
                maximum = max(maximum, length)
    return maximum


@contextlib.contextmanager
def wait_for_specialists(batch):
    state_file = batch / "queue.json"
    if not state_file.exists():
        raise RuntimeError(f"Specialist queue status is missing: {state_file}. Start/finish the specialist sequence first.")
    with (batch / ".queue.lock").open("a") as lock:
        last = None
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                state = json.loads(state_file.read_text())
                current = (state.get("status"), state.get("current_specialist"))
                if current != last:
                    emit("waiting_for_specialist_training", status=current[0], specialist=current[1])
                    last = current
                time.sleep(10)
        try:
            state = json.loads(state_file.read_text())
            if state["status"] != "complete":
                raise RuntimeError("Specialist sequence stopped before completion; fix/resume training before starting response ICL")
            for group in ("orders", "delivery", "refunds", "escalation"):
                if json.loads((batch / group / "run.json").read_text())["status"] != "complete":
                    raise RuntimeError(f"Specialist {group} is not complete")
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def reference_loss(model, tokenizer, prompt, reference, device):
    """Separate teacher-forced scoring AFTER generation; no reference enters generation."""
    import torch
    from src.responses.training import response_loss_sum
    prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(prompt + reference + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    if ids[:len(prefix)] != prefix:
        raise ValueError("Reference token boundary is not aligned with the prompt")
    labels = torch.tensor([[-100] * len(prefix) + ids[len(prefix):]], device=device)
    inputs = torch.tensor([ids], device=device)
    with torch.inference_mode():
        logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
        loss, count = response_loss_sum(logits, labels)
    return float(loss.item()), count


def generate_one(model, tokenizer, prompt, row, config, device):
    import torch
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    if inputs.input_ids.shape[1] + config["max_new_tokens"] > config["context_tokens"]:
        raise ValueError("Generation would overflow the declared context")
    torch.cuda.synchronize(); started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, temperature=None, top_p=None, top_k=None,
                    max_new_tokens=config["max_new_tokens"], use_cache=True,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    generated = output[0, inputs.input_ids.shape[1]:]
    eos = tokenizer.eos_token_id
    ended = bool(len(generated) and int(generated[-1]) == eos)
    result = {"raw_response": tokenizer.decode(generated, skip_special_tokens=True),
              "prompt_tokens": int(inputs.input_ids.shape[1]), "generated_tokens": len(generated),
              "generation_seconds": seconds, "stop_reason": "eos" if ended else "length"}
    if config["score_reference_nll"]:
        total, tokens = reference_loss(model, tokenizer, prompt, row["reference_response"], device)
        result.update(reference_loss_sum=total, reference_tokens=tokens, reference_nll=total / tokens)
    return result


def summarize(records):
    total = sum(r.get("reference_loss_sum", 0) for r in records)
    tokens = sum(r.get("reference_tokens", 0) for r in records)
    nll = total / tokens if tokens else None
    return {"examples": len(records), "empty_replies": sum(not r["raw_response"].strip() for r in records),
            "length_limited": sum(r["stop_reason"] == "length" for r in records),
            "generation_seconds": sum(r["generation_seconds"] for r in records),
            "reference_tokens": tokens, "reference_nll": nll,
            "reference_ppl": math.exp(min(nll, 700)) if nll is not None else None}


def verify_completed(suite, state):
    for name, condition in state["conditions"].items():
        path = suite / name / "predictions.jsonl"
        if sha256(path) != condition["predictions_sha256"]:
            raise ValueError("Completed ICL response file checksum mismatch")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if ([r["example_id"] for r in records] != state["query_ids"]
                or any(r["fingerprint"] != state["fingerprint"] for r in records)):
            raise ValueError("Completed ICL response IDs/fingerprints mismatch")


def run_suite(config, models, suite, queries, demonstrations, policy, fingerprint, state):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one bfloat16-capable NVIDIA GPU")
    torch.set_num_threads(4)
    state["hardware"] = {"gpu": torch.cuda.get_device_name(0), "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                         "torch": torch.__version__, "cuda": torch.version.cuda}
    state["packages"] = {p: version(p) for p in ("numpy", "transformers", "tokenizers", "safetensors")}
    cache = ROOT / "models/hf"
    for model_key in models:
        spec = config["models"][model_key]
        model_conditions = [(variant, shots) for m, variant, shots in conditions(config, models) if m == model_key]
        pending = [suite / model_key / f"{v}_shots{s}" / "predictions" / f"{r['example_id']}.json"
                   for v, s in model_conditions for r in queries]
        all_saved = all(p.exists() and json.loads(p.read_text()).get("fingerprint") == fingerprint for p in pending)
        model = None
        try:
            if not all_saved:
                emit("loading_original_model", model=spec["model_id"], adapter=None)
                weights = hf_hub_download(spec["model_id"], "model.safetensors", revision=spec["revision"], cache_dir=cache)
                weight_hash = file_hash(weights)
                if spec["expected_weights_sha256"] and weight_hash != spec["expected_weights_sha256"]:
                    raise ValueError("Original model weight checksum differs from the declared checkpoint")
                tokenizer = primary_tokenizer(config) if spec["tokenizer_cache"] else AutoTokenizer.from_pretrained(
                    spec["model_id"], revision=spec["revision"], cache_dir=cache, trust_remote_code=False)
                max_tokens = preflight(config, queries, demonstrations, policy, tokenizer)
                emit("token_budget_checked", model=model_key, max_prompt_tokens=max_tokens)
                torch.manual_seed(config["seed"]); torch.cuda.manual_seed_all(config["seed"])
                model = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["revision"], cache_dir=cache,
                            torch_dtype=torch.bfloat16, attn_implementation=config["attention_implementation"],
                            trust_remote_code=False, use_safetensors=True).to("cuda:0").eval()
                if getattr(model, "peft_config", None):
                    raise ValueError("ICL must use the original model with no trained adapter")
                model.requires_grad_(False)
                assets = suite / "tokenizers" / model_key
                tokenizer.save_pretrained(assets)
                state.setdefault("model_provenance", {})[model_key] = {**spec, "weights_sha256": weight_hash,
                    "tokenizer_sha256": {p.name: file_hash(p) for p in assets.iterdir() if p.is_file()}}
            for variant, shots in model_conditions:
                name = f"{model_key}/{variant}_shots{shots}"
                folder = suite / name
                records = []
                emit("condition_start", condition=name, examples=len(queries), demonstrations=len(demonstrations[shots]))
                for row in queries:
                    path = folder / "predictions" / (row["example_id"] + ".json")
                    if path.exists():
                        record = json.loads(path.read_text())
                        if record["fingerprint"] != fingerprint or record["example_id"] != row["example_id"]:
                            raise ValueError("Saved response belongs to another experiment")
                        records.append(record)
                        continue
                    prompt = render_prompt(row, policy, demonstrations[shots], variant)
                    result = generate_one(model, tokenizer, prompt, row, config, "cuda:0")
                    record = {"fingerprint": fingerprint, "example_id": row["example_id"], "split": "validation",
                              "gold_intent": row["gold_intent"], "gold_specialist": row["gold_specialist"],
                              "instruction": row["instruction"], "allowed_context": row["allowed_context"],
                              "reference_response": row["reference_response"], "exact_prompt": prompt,
                              "demonstration_ids": [r["example_id"] for r in demonstrations[shots]],
                              "model_id": spec["model_id"], "model_revision": spec["revision"], "adapter": None,
                              "precision": config["precision"], "batch_size": 1, "variant": variant, **result}
                    write_json(path, record)
                    records.append(record)
                    emit("response_saved", condition=name, completed=len(records), total=len(queries), example_id=row["example_id"])
                write_jsonl(folder / "predictions.jsonl", records)
                summary = {"status": "complete", **summarize(records), "predictions_sha256": sha256(folder / "predictions.jsonl")}
                write_json(folder / "summary.json", summary)
                state.setdefault("conditions", {})[name] = summary
                write_json(suite / "suite.json", state)
                emit("condition_complete", condition=name, **summary)
        finally:
            if model is not None:
                del model
                torch.cuda.empty_cache()
    state["peak_allocated_gpu_bytes"] = torch.cuda.max_memory_allocated()
    state["peak_reserved_gpu_bytes"] = torch.cuda.max_memory_reserved()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--models", nargs="+", choices=["qwen15b", "qwen05b"], default=["qwen15b", "qwen05b"])
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/responses/icl_gpu/screen-v1")
    parser.add_argument("--specialist-batch", type=Path, default=ROOT / "results/responses/specialists/sequential-v1")
    parser.add_argument("--full-validation", action="store_true", help="Explicitly run ALL conditions on all 1019 messages")
    parser.add_argument("--hourly-rate", type=float, help="Verified whole-instance USD/hour; optional")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("Do not repeat a model")
    if args.hourly_rate is not None and (not math.isfinite(args.hourly_rate) or args.hourly_rate < 0):
        parser.error("Hourly rate must be finite and nonnegative")
    verify_package()
    config = json.loads(CONFIG.read_text())
    data_cfg, policy, queries, demos = material(config, args.full_validation)
    max_tokens = preflight(config, queries, demos, policy, primary_tokenizer(config))
    emit("response_icl_audit", conditions=len(conditions(config, args.models)), examples_per_condition=len(queries),
         total_replies=len(conditions(config, args.models)) * len(queries), primary_max_prompt_tokens=max_tokens,
         adapter=None, precision=config["precision"], bertscore_computed=False, test_accessed=False)
    if args.audit_only:
        return
    suite = args.run_dir.resolve()
    suite.mkdir(parents=True, exist_ok=True)
    with (suite / ".suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This response ICL sequence already has a running process") from None
        paths = [Path(__file__), CONFIG, ROOT / "analysis/local_response_icl.py", ROOT / "src/common.py",
                 ROOT / "src/responses/data.py", ROOT / "src/responses/grounding.py", ROOT / "src/responses/prompting.py",
                 ROOT / "src/responses/train.py", ROOT / "src/responses/training.py", ROOT / "requirements-responses.txt"]
        identity = {"config": config, "models": args.models, "prompt_version": PROMPT_VERSION,
                    "query_ids": [r["example_id"] for r in queries], "demonstration_ids": {str(k): [r["example_id"] for r in v] for k,v in demos.items()},
                    "dataset_manifest_sha256": sha256(ROOT / data_cfg["output_dir"] / "manifest.json"),
                    "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in paths}}
        fingerprint = digest(json.dumps(identity, sort_keys=True))
        previous = json.loads((suite / "suite.json").read_text()) if (suite / "suite.json").exists() else {}
        if previous and previous["fingerprint"] != fingerprint:
            raise ValueError("ICL source/data/configuration changed; use a new --run-dir")
        if previous.get("status") == "complete":
            verify_completed(suite, previous)
            emit("already_complete", run_dir=str(suite)); return
        state = {**previous, **identity, "fingerprint": fingerprint, "status": "waiting_for_training",
                 "scope": "full validation" if len(queries)==1019 else "validation subset", "test_accessed": False,
                 "bertscore_computed": False, "sessions": previous.get("sessions", [])}
        write_json(suite / "suite.json", state)
        started = time.perf_counter()
        active = None
        try:
            with wait_for_specialists(args.specialist_batch.resolve()):
                state["status"] = "running"
                active = time.perf_counter()
                write_json(suite / "suite.json", state)
                run_suite(config, args.models, suite, queries, demos, policy, fingerprint, state)
                state.update(status="complete", active_session_seconds=time.perf_counter()-active)
        except BaseException as exc:
            state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
            raise
        finally:
            elapsed = time.perf_counter()-started
            active_seconds = time.perf_counter()-active if active is not None else 0.0
            state["sessions"].append({"status": state["status"], "wall_seconds_including_wait": time.perf_counter()-started,
                                      "active_seconds": active_seconds, "waiting_seconds": elapsed-active_seconds,
                                      "hourly_rate_usd": args.hourly_rate,
                                      "active_compute_estimate_usd": active_seconds/3600*args.hourly_rate if args.hourly_rate is not None else None,
                                      "ended_at_utc": datetime.now(timezone.utc).isoformat()})
            state["total_recorded_active_seconds"] = sum(s["active_seconds"] for s in state["sessions"])
            write_json(suite / "suite.json", state)
    emit("response_icl_complete", run_dir=str(suite), conditions=len(state["conditions"]))


if __name__ == "__main__":
    main()
