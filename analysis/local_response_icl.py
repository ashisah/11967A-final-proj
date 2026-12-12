"""Local CPU response prompting with original Qwen GGUFs; no LoRA or test data.

This is prompt-development work. Final GPU comparisons must match inference
precision/backend across ICL and fine-tuned response models.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import platform
import random
import resource
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.common import ROOT, digest, sha256, write_json, write_jsonl
from src.responses.data import load_response_split, read_config
from src.responses.grounding import INTENT_GROUP
from src.responses.prompting import messages_for

PROMPT_VERSION = "harborlight-local-response-icl-v1"
GUIDANCE = (" State the relevant known facts, explain the applicable policy, and give the supported next step. "
            "If required information is missing, identify what is missing. Return only the customer-facing reply.")


def choose_examples(train, shots, seed):
    if shots < 0:
        raise ValueError("The number of examples must be nonnegative")
    if any(row["split"] != "train" for row in train):
        raise ValueError("In-context examples must come only from training")
    rng = random.Random(seed)
    selected, used_groups = [], set()
    for label in sorted(INTENT_GROUP):
        candidates = sorted((r for r in train if r["gold_intent"] == label), key=lambda r: r["example_id"])
        rng.shuffle(candidates)
        chosen = []
        for row in candidates:
            if len(chosen) == shots:
                break
            if row["group_id"] not in used_groups:
                chosen.append(row); used_groups.add(row["group_id"])
        if len(chosen) != shots:
            raise ValueError(f"Not enough distinct training groups for {label}")
        selected.extend(chosen)
    # Interleave intent classes; keep one fixed set/order for every validation query.
    return [selected[label * shots + shot] for shot in range(shots) for label in range(len(INTENT_GROUP))]


def render_prompt(query, policy, demonstrations=(), variant="plain"):
    if variant not in {"plain", "guided"}:
        raise ValueError("Unknown response prompt variant")
    system, user = messages_for(query, policy)
    turns = [{**system, "content": system["content"] + (GUIDANCE if variant == "guided" else "")}]
    for i, row in enumerate(demonstrations):
        if row["split"] != "train":
            raise ValueError("Non-training demonstration")
        if row["group_id"] == query["group_id"]:
            raise ValueError("Query and demonstration share a duplicate group")
        if i == 0:
            # State the complete shared policy with the first example.
            example = messages_for(row, policy)[1]["content"]
        else:
            # Each example has its OWN snapshot; do not repeat the common policy 12 times.
            example = "Evidence snapshot:\n" + json.dumps(row["allowed_context"], ensure_ascii=False, separators=(",", ":"))
            example += "\n\nCustomer message:\n" + json.dumps(row["instruction"], ensure_ascii=False)
        turns.extend([{"role": "user", "content": example}, {"role": "assistant", "content": row["reference_response"]}])
    # Keep the query policy, snapshot and message identical to the generalist prompt.
    turns.append(user)
    for turn in turns:
        if any(token in turn["content"] for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
            raise ValueError("A message contains a reserved chat delimiter")
    return "".join(f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n" for turn in turns) + "<|im_start|>assistant\n"


def select_queries(validation, per_intent=1, example_ids=None, full=False):
    if full:
        return sorted(validation, key=lambda r: r["example_id"])
    if example_ids:
        lookup = {r["example_id"]: r for r in validation}
        if len(set(example_ids)) != len(example_ids) or not set(example_ids) <= lookup.keys():
            raise ValueError("Requested example IDs must be unique and belong to validation")
        return [lookup[eid] for eid in example_ids]
    if per_intent < 1:
        raise ValueError("Use a positive number of validation examples per intent")
    selected = []
    for label in sorted(INTENT_GROUP):
        rows = sorted((r for r in validation if r["gold_intent"] == label), key=lambda r: digest("42:local-response:" + r["example_id"]))
        if len(rows) < per_intent:
            raise ValueError("Too many requested validation examples")
        selected.extend(rows[:per_intent])
    return sorted(selected, key=lambda r: r["example_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/llm.json")
    parser.add_argument("--variant", choices=["plain", "guided"], default="plain")
    parser.add_argument("--shots-per-intent", type=int, choices=[0, 1, 2], default=0)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--examples-per-intent", type=int, default=1)
    selection.add_argument("--example-id", action="append")
    selection.add_argument("--full-validation", action="store_true")
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--resume", type=Path, help="Resume the exact same local experiment")
    args = parser.parse_args()
    if args.context_tokens < 1 or args.max_new_tokens < 1:
        parser.error("Context and answer token limits must be positive")
    cfg = json.loads(args.model_config.read_text())
    cfg["inference"].update(context_tokens=args.context_tokens, max_new_tokens=args.max_new_tokens)
    cfg.update(mode="response_generate", prompt_format=args.variant, shots_per_class=args.shots_per_intent,
               demonstration_selection="fixed_balanced_training")
    data_cfg = read_config()
    policy_path = ROOT / data_cfg["policy_file"]
    policy = json.loads(policy_path.read_text())
    train, _ = load_response_split("train", data_cfg)
    validation, _ = load_response_split("validation", data_cfg)
    demos = choose_examples(train, args.shots_per_intent, cfg["seed"])
    queries = select_queries(validation, args.examples_per_intent, args.example_id, args.full_validation)
    prompts = {r["example_id"]: render_prompt(r, policy, demos, args.variant) for r in queries}
    sources = [Path(__file__).resolve(), ROOT / "src/llm_backend.py", ROOT / "src/download_model.py",
               ROOT / "src/common.py", ROOT / "src/responses/data.py", ROOT / "src/responses/prompting.py",
               ROOT / "src/responses/grounding.py", ROOT / "requirements-llm.txt", ROOT / "requirements.txt"]
    identity = {"config": cfg, "variant": args.variant, "prompt_version": PROMPT_VERSION,
                "shots_per_intent": args.shots_per_intent,
                "demonstration_ids": [r["example_id"] for r in demos], "query_ids": [r["example_id"] for r in queries],
                "policy_sha256": sha256(policy_path), "dataset_manifest_sha256": sha256(ROOT / data_cfg["output_dir"] / "manifest.json"),
                "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources}}
    fingerprint = digest(json.dumps(identity, sort_keys=True))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = args.resume.resolve() if args.resume else ROOT / "results/responses/local_icl" / stamp
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This local experiment already has a running process") from None
        meta = {"status": "running", "fingerprint": fingerprint, **identity, "adapter": None,
                "scope": "full validation" if len(queries) == len(validation) else "validation subset",
                "examples": len(queries), "test_accessed": False, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "hardware": platform.platform(), "comparison_scope": "Local 4-bit CPU prompt development; matched GPU precision comparison pending"}
        if args.resume:
            previous = json.loads((run / "run.json").read_text())
            if previous["fingerprint"] != fingerprint:
                raise ValueError("Cannot resume with different source, data, prompt, examples or model")
            meta["sessions"] = previous.get("sessions", [])
        for relative, expected in identity["source_sha256"].items():
            snapshot = run / "source_snapshot" / relative
            if snapshot.exists():
                if sha256(snapshot) != expected:
                    raise ValueError("Source snapshot checksum mismatch")
            else:
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_bytes((ROOT / relative).read_bytes())
        started = time.perf_counter()
        engine = None
        try:
            print(json.dumps({"event": "loading_original_qwen", "run_dir": str(run), "examples": len(queries),
                              "demonstrations": len(demos), "model": cfg["model"]["base_id"], "adapter": None}), flush=True)
            write_json(run / "run.json", meta)
            from src.llm_backend import CpuEngine
            engine = CpuEngine(cfg)
            lengths = {eid: len(engine.tokenize(prompt)) for eid, prompt in prompts.items()}
            for length in lengths.values():
                if length + args.max_new_tokens > args.context_tokens:
                    raise ValueError(f"Prompt requires {length}+{args.max_new_tokens} tokens; increase context or reduce examples. No text was truncated.")
            meta.update(model_load_seconds=engine.load_seconds, backend=engine.backend_info,
                        min_prompt_tokens=min(lengths.values()), max_prompt_tokens=max(lengths.values()))
            print(json.dumps({"event": "prompt_preflight", "max_prompt_tokens": max(lengths.values()),
                              "answer_tokens_reserved": args.max_new_tokens, "context_tokens": args.context_tokens}), flush=True)
            predictions = []
            for row in queries:
                path = run / "predictions" / (row["example_id"] + ".json")
                if path.exists():
                    saved = json.loads(path.read_text())
                    if saved["fingerprint"] != fingerprint or saved["example_id"] != row["example_id"]:
                        raise ValueError("Saved prediction fingerprint/ID mismatch")
                    predictions.append(saved)
                    continue
                tick = time.perf_counter()
                result = engine.generate(prompts[row["example_id"]])
                prediction = {"fingerprint": fingerprint, "example_id": row["example_id"], "split": "validation",
                    "gold_intent": row["gold_intent"], "gold_specialist": row["gold_specialist"],
                    "instruction": row["instruction"], "allowed_context": row["allowed_context"],
                    "reference_response": row["reference_response"], "raw_response": result["raw_output"],
                    "exact_prompt": prompts[row["example_id"]], "demonstration_ids": [r["example_id"] for r in demos],
                    "query_wall_seconds": time.perf_counter() - tick, **result}
                write_json(path, prediction)
                predictions.append(prediction)
                print(json.dumps({"event": "response_saved", "completed": len(predictions), "total": len(queries),
                                  "example_id": row["example_id"], "seconds": prediction["query_wall_seconds"],
                                  "output_tokens": result["output_tokens"], "finish_reason": result["finish_reason"]}), flush=True)
            write_jsonl(run / "predictions.jsonl", predictions)
            meta.update(status="complete", generated=len(predictions),
                        length_limited=sum(r["finish_reason"] == "length" for r in predictions),
                        empty_replies=sum(not r["raw_response"].strip() for r in predictions),
                        generation_wall_seconds=sum(r["query_wall_seconds"] for r in predictions),
                        predictions_sha256=sha256(run / "predictions.jsonl"))
        except BaseException as exc:
            meta.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
            raise
        finally:
            if engine is not None:
                engine.close()
            meta.setdefault("sessions", []).append({"status": meta["status"], "wall_seconds": time.perf_counter() - started})
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            meta["peak_process_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
            write_json(run / "run.json", meta)
    print(json.dumps({"status": meta["status"], "run_dir": str(run),
                      **{key: meta[key] for key in ("examples", "max_prompt_tokens", "generation_wall_seconds", "length_limited", "peak_process_rss_bytes")}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
