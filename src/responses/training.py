"""Assistant-only loss and resumable single-device LoRA optimization."""
from __future__ import annotations

import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..common import sha256, write_json


def collate(examples, pad_id, device):
    length = max(len(r["input_ids"]) for r in examples)
    return {
        "input_ids": torch.tensor([r["input_ids"] + [pad_id] * (length - len(r["input_ids"])) for r in examples], device=device),
        "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (length - len(r["input_ids"])) for r in examples], device=device),
        "labels": torch.tensor([r["labels"] + [-100] * (length - len(r["labels"])) for r in examples], device=device),
    }


def response_loss_sum(logits, labels):
    """Causal shift: predict label[t+1] with logits[t]; exclude prompt/padding."""
    targets = labels[:, 1:]
    active = targets != -100
    count = int(active.sum().item())
    if not count:
        raise ValueError("No assistant response tokens in the batch")
    # Upcast only scored positions, avoiding a full prompt-by-vocabulary FP32 copy.
    loss = F.cross_entropy(logits[:, :-1][active].float(), targets[active], reduction="sum")
    return loss, count


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(model, optimizer, scheduler, scaler, directory, progress, fingerprint):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    directory = Path(directory)
    temporary = directory.with_name(directory.name + ".writing")
    if directory.exists() or temporary.exists():
        raise ValueError(f"Checkpoint path already exists: {directory}")
    temporary.mkdir(parents=True)
    state = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(model).items()}
    save_file(state, str(temporary / "adapter.safetensors"))
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "rng": rng_state(), "progress": progress}, temporary / "state.pt")
    write_json(temporary / "manifest.json", {"fingerprint": fingerprint, "progress": progress,
                                           "sha256": {name: sha256(temporary / name) for name in ["adapter.safetensors", "state.pt"]}})
    for path in temporary.iterdir():
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    temporary.rename(directory)


def restore_checkpoint(model, optimizer, scheduler, scaler, directory, fingerprint):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    directory = Path(directory)
    meta = json.loads((directory / "manifest.json").read_text())
    if meta["fingerprint"] != fingerprint:
        raise ValueError("Checkpoint source/data/configuration fingerprint mismatch")
    for name, expected in meta["sha256"].items():
        if name not in {"adapter.safetensors", "state.pt"} or sha256(directory / name) != expected:
            raise ValueError("Checkpoint checksum mismatch")
    set_peft_model_state_dict(model, load_file(str(directory / "adapter.safetensors")))
    # Only load our own checksum-verified local optimizer/RNG checkpoint, never downloaded pickles.
    state = torch.load(directory / "state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"])
    return state["progress"]


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def autocast_context(device, dtype):
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=str(device).startswith("cuda"))


def evaluate_nll(model, examples, pad_id, device, dtype, batch_size=1):
    model.eval()
    total, tokens = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch = collate(examples[start:start + batch_size], pad_id, device)
            with autocast_context(device, dtype):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                loss, count = response_loss_sum(logits, batch["labels"])
            total += float(loss.item())
            tokens += count
    model.train()
    return {"response_nll": total / tokens, "response_ppl": math.exp(min(total / tokens, 700)), "response_tokens": tokens, "examples": len(examples)}


def optimize(model, train, validation, tokenizer, cfg, run_dir, fingerprint, device, dtype, resume=None, max_steps=None):
    from transformers import get_linear_schedule_with_warmup
    run_dir = Path(run_dir)
    micro = cfg["microbatch_size"]
    accumulation = cfg["gradient_accumulation_steps"]
    updates_per_epoch = math.ceil(math.ceil(len(train) / micro) / accumulation)
    total_steps = cfg["epochs"] * updates_per_epoch
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total_steps * cfg["warmup_ratio"]), total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=str(device).startswith("cuda") and dtype == torch.float16)
    progress = {"epoch": 0, "offset": 0, "optimizer_step": 0, "response_tokens_seen": 0, "best_validation_nll": None}
    if resume:
        progress = restore_checkpoint(model, optimizer, scheduler, scaler, resume, fingerprint)
    log = run_dir / "training_log.jsonl"
    if resume and log.exists():
        lines = log.read_text().splitlines()
        kept = []
        for i, line in enumerate(lines):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if i != len(lines) - 1:
                    raise ValueError("Interior training-log corruption") from None
                continue
            if event["optimizer_step"] <= progress["optimizer_step"]:
                kept.append(json.dumps(event, sort_keys=True))
        repaired = "".join(line + "\n" for line in kept)
        if repaired != log.read_text():
            backup = log.with_name("training_log.before-resume-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".jsonl")
            log.rename(backup)
            log.write_text(repaired)

    def emit(event):
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
            handle.flush()
        print(json.dumps(event, sort_keys=True), flush=True)

    def checkpoint():
        path = run_dir / f"checkpoint-{progress['optimizer_step']:06d}"
        save_checkpoint(model, optimizer, scheduler, scaler, path, dict(progress), fingerprint)
        write_json(run_dir / "latest_checkpoint.json", {"path": path.name, "manifest_sha256": sha256(path / "manifest.json")})
        checkpoints = sorted(run_dir.glob("checkpoint-*"))
        # Keep the two newest resumable states; best adapter is stored separately.
        import shutil
        for old in checkpoints[:-2]:
            if old.is_dir():
                shutil.rmtree(old)

    optimizer.zero_grad(set_to_none=True)
    model.train()
    for epoch in range(progress["epoch"], cfg["epochs"]):
        permutation = list(range(len(train)))
        random.Random(cfg["seed"] + epoch).shuffle(permutation)
        offset = progress["offset"] if epoch == progress["epoch"] else 0
        while offset < len(permutation) and progress["optimizer_step"] < total_steps:
            tick = time.perf_counter()
            group = permutation[offset:offset + micro * accumulation]
            group_tokens = sum(sum(label != -100 for label in train[i]["labels"][1:]) for i in group)
            total_loss = 0.0
            for start in range(0, len(group), micro):
                batch = collate([train[i] for i in group[start:start + micro]], tokenizer.pad_token_id, device)
                with autocast_context(device, dtype):
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                    loss, _ = response_loss_sum(logits, batch["labels"])
                    normalized_loss = loss / group_tokens
                total_loss += float(loss.detach().item())
                scaler.scale(normalized_loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["max_grad_norm"])
            if not math.isfinite(float(grad_norm)):
                raise FloatingPointError("Non-finite gradient norm; resume from the last valid checkpoint after diagnosing precision/LR")
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old_scale:
                raise FloatingPointError("FP16 optimizer update was skipped after overflow; do not count it as a completed update")
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            offset += len(group)
            progress.update(epoch=epoch, offset=offset, optimizer_step=progress["optimizer_step"] + 1,
                            response_tokens_seen=progress["response_tokens_seen"] + group_tokens)
            synchronize(device)
            seconds = time.perf_counter() - tick
            emit({"event": "train", **progress, "response_nll": total_loss / group_tokens,
                  "learning_rate": scheduler.get_last_lr()[0], "gradient_norm": float(grad_norm),
                  "optimizer_step_seconds": seconds, "response_tokens_per_second": group_tokens / seconds})
            at_epoch_end = offset >= len(permutation)
            finished = progress["optimizer_step"] >= total_steps
            if at_epoch_end or finished:
                scores = evaluate_nll(model, validation, tokenizer.pad_token_id, device, dtype)
                if progress["best_validation_nll"] is None or scores["response_nll"] < progress["best_validation_nll"]:
                    progress["best_validation_nll"] = scores["response_nll"]
                    model.save_pretrained(run_dir / "best_adapter", safe_serialization=True)
                    tokenizer.save_pretrained(run_dir / "best_adapter")
                    write_json(run_dir / "best_validation.json", {**scores, "optimizer_step": progress["optimizer_step"]})
                emit({"event": "validation", "optimizer_step": progress["optimizer_step"], **scores})
            if at_epoch_end:
                progress.update(epoch=epoch + 1, offset=0)
            if finished or at_epoch_end or progress["optimizer_step"] % cfg["save_every_optimizer_steps"] == 0:
                checkpoint()
            if finished:
                return progress
    return progress
