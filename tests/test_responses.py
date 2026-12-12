import contextlib
import io
import json
import math
import random
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.common import ROOT
from src.responses.data import load_response_split, read_config
from src.responses.grounding import author_reference, return_eligibility, simulate_context, workflow_decision
from src.responses.prepare import join_selected_source_rows, reference_quality_errors
from src.responses.prompting import messages_for

try:
    import torch
    import numpy as np
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from transformers import Qwen2Config, Qwen2ForCausalLM
    HAVE_TRAINING = True
except ImportError:
    HAVE_TRAINING = False


def policy():
    return json.loads((ROOT / "configs/responses/company_policy.v1.json").read_text())


def context():
    examples = json.loads((ROOT / "configs/responses/context_examples.v1.json").read_text())
    case = next(r for r in examples["examples"] if r["id"] == "refund-request-eligible")
    return {**examples["base_allowed_context"], **case["allowed_context_overrides"]}


class GroundingTests(unittest.TestCase):
    def test_same_message_different_evidence_changes_cancellation_answer(self):
        examples = json.loads((ROOT / "configs/responses/context_examples.v1.json").read_text())
        decisions = []
        for name in ["cancel-processing", "cancel-shipped", "cancel-unknown"]:
            case = next(r for r in examples["examples"] if r["id"] == name)
            allowed = {**examples["base_allowed_context"], **case["allowed_context_overrides"]}
            reply, decision = author_reference("cancel_order", allowed, policy())
            self.assertFalse(reference_quality_errors(reply, allowed))
            decisions.append(decision)
        self.assertEqual(decisions, ["request_allowed", "request_blocked", "order_not_provided"])

    def test_refund_day_30_boundary_unknown_and_final_sale(self):
        state = context()
        state["order"]["delivered_at"] = "2026-11-08"
        self.assertEqual(return_eligibility(state, policy()), "eligible_return")
        state["order"]["delivered_at"] = "2026-11-07"
        self.assertEqual(return_eligibility(state, policy()), "outside_window")
        state["order"]["delivered_at"] = "2026-12-01"
        state["order"]["is_final_sale"] = None
        self.assertEqual(return_eligibility(state, policy()), "unknown")
        state["order"]["is_final_sale"] = True
        self.assertEqual(return_eligibility(state, policy()), "final_sale")

    def test_paid_state_can_be_reported_without_claiming_execution(self):
        state = context()
        state["refund"] = {"status": "paid", "amount": 60, "currency": "USD", "approved_at": "2026-12-02", "paid_at": "2026-12-05"}
        text, decision = author_reference("track_refund", state, policy())
        self.assertEqual(decision, "refund_paid")
        self.assertIn("USD 60.00", text)
        self.assertIn("2026-12-05", text)
        self.assertFalse(reference_quality_errors(text, state))
        self.assertIn("unsupported_first_person_completed_action", reference_quality_errors("I have issued your refund.", state))

    def test_prompt_uses_whitelist_and_excludes_gold_and_references(self):
        row = {"instruction": "Where is my order?", "allowed_context": context(),
               "gold_intent": "GOLD_SECRET", "gold_specialist": "GROUP_SECRET", "expected_workflow": "WORKFLOW_SECRET",
               "reference_response": "REFERENCE_SECRET", "source_response": "SOURCE_SECRET"}
        prompt = json.dumps(messages_for(row, policy()))
        for secret in ["GOLD_SECRET", "GROUP_SECRET", "WORKFLOW_SECRET", "REFERENCE_SECRET", "SOURCE_SECRET"]:
            self.assertNotIn(secret, prompt)
        self.assertIn(row["instruction"], prompt)
        self.assertIn("HL-1004", prompt)

    def test_simulation_is_deterministic_and_has_no_intent_parameter(self):
        cfg = read_config()
        first = simulate_context("track order {{Order Number}}", "group-a", "train", cfg, policy())
        self.assertEqual(first, simulate_context("track order {{Order Number}}", "group-a", "train", cfg, policy()))
        other = simulate_context("track order {{Order Number}}", "group-a", "validation", cfg, policy())
        self.assertNotEqual(first["placeholder_bindings"], other["placeholder_bindings"])
        self.assertEqual(first["action_results"], [])

    def test_source_join_never_returns_unrequested_response(self):
        import csv
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["instruction", "intent", "category", "flags", "response"])
                writer.writeheader()
                writer.writerows([{"instruction": "hello", "intent": "complaint", "category": "FEEDBACK", "flags": "B", "response": "chosen"},
                                  {"instruction": "private", "intent": "complaint", "category": "FEEDBACK", "flags": "B", "response": "HELDOUT_SECRET"}])
            rows = [{"example_id": "bitext-00001", "source_example_ids": ["bitext-00001"], "source_row": 1, "instruction": "hello", "label": "complaint"}]
            selected = join_selected_source_rows(rows, path)
        self.assertEqual(set(selected), {"bitext-00001"})
        self.assertNotIn("HELDOUT_SECRET", json.dumps(selected))

    def test_test_response_loader_closed_before_any_file_access(self):
        with self.assertRaisesRegex(ValueError, "final-only"):
            load_response_split("test")

    def test_independent_reference_checks_flag_unbound_facts(self):
        self.assertIn("unsupported_iso_date", reference_quality_errors("Arrives on 2099-01-01.", context()))
        self.assertIn("unsupported_order_id", reference_quality_errors("Order HL-999999 is shipped.", context()))


@unittest.skipUnless(HAVE_TRAINING, "Run with .venv-responses to test the real tensor/LoRA backend")
class TrainingTests(unittest.TestCase):
    def test_causal_shift_mask_and_gradients(self):
        from src.responses.training import response_loss_sum
        logits = torch.zeros((1, 4, 5), requires_grad=True)
        labels = torch.tensor([[-100, -100, 2, 3]])
        loss, count = response_loss_sum(logits, labels)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(float(loss), 2 * math.log(5), places=5)
        loss.backward()
        self.assertEqual(float(logits.grad[0, 0].abs().sum()), 0)
        self.assertEqual(float(logits.grad[0, 3].abs().sum()), 0)
        self.assertGreater(float(logits.grad[0, 1].abs().sum()), 0)

    def test_padding_and_token_weighted_validation(self):
        from src.responses.training import collate, evaluate_nll
        examples = [{"input_ids": [1, 2, 3], "labels": [-100, -100, 3]},
                    {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, 4, 5]}]
        batch = collate(examples, 0, "cpu")
        self.assertEqual(batch["labels"][0].tolist(), [-100, -100, 3, -100, -100])
        class Uniform(torch.nn.Module):
            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 8)))
        result = evaluate_nll(Uniform(), examples, 0, "cpu", torch.float32, batch_size=2)
        self.assertEqual(result["response_tokens"], 4)
        self.assertAlmostEqual(result["response_nll"], math.log(8), places=5)

    def test_real_tokenizer_masks_prompt_and_refuses_truncation(self):
        from src.responses.train import load_tokenizer
        from src.responses.prompting import encode_row
        cfg = json.loads((ROOT / "configs/responses/generalist_lora.v1.json").read_text())
        if not (ROOT / cfg["tokenizer_cache"] / "provenance.json").exists():
            self.skipTest("Pinned tokenizer not downloaded")
        tokenizer = load_tokenizer(cfg)
        row = {"example_id": "fixture", "instruction": "Where is my refund?", "allowed_context": context(), "reference_response": "Please check the supplied refund record."}
        encoded = encode_row(row, policy(), tokenizer, cfg["max_sequence_length"])
        n = encoded["prompt_tokens"]
        self.assertTrue(all(x == -100 for x in encoded["labels"][:n]))
        self.assertEqual(encoded["labels"][n:], encoded["input_ids"][n:])
        self.assertEqual(encoded["labels"][-1], tokenizer.eos_token_id)
        with self.assertRaisesRegex(ValueError, "no silent truncation"):
            encode_row(row, policy(), tokenizer, 8)

    def test_real_lora_optimizer_checkpoint_resume_matches_uninterrupted(self):
        from src.responses import training
        torch.set_num_threads(1)
        cfg = {"seed": 42, "microbatch_size": 1, "gradient_accumulation_steps": 2, "epochs": 2,
               "learning_rate": 0.001, "weight_decay": 0.0, "warmup_ratio": 0.1, "max_grad_norm": 1.0, "save_every_optimizer_steps": 2}
        examples = [{"input_ids": [1, 10 + i, 3, 30 + i, 2], "labels": [-100, -100, -100, 30 + i, 2]} for i in range(8)]
        def model():
            torch.manual_seed(123)
            base = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, use_cache=False, sliding_window=None))
            adapted = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, lora_dropout=0.1, target_modules=["q_proj", "v_proj"]))
            adapted.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return adapted
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory); full = root / "full"; interrupted = root / "interrupted"; full.mkdir(); interrupted.mkdir()
            uninterrupted = model()
            tokenizer = SimpleNamespace(pad_token_id=0, save_pretrained=lambda _: None)
            training.optimize(uninterrupted, examples, examples[:2], tokenizer, cfg, full, "fixture-fingerprint", "cpu", torch.float32)
            expected = {k: v.clone() for k, v in get_peft_model_state_dict(uninterrupted).items()}
            partial = model()
            real_save = training.save_checkpoint
            def stop_after_checkpoint(*args, **kwargs):
                real_save(*args, **kwargs)
                raise KeyboardInterrupt()
            with patch.object(training, "save_checkpoint", side_effect=stop_after_checkpoint):
                with self.assertRaises(KeyboardInterrupt):
                    training.optimize(partial, examples, examples[:2], tokenizer, cfg, interrupted, "fixture-fingerprint", "cpu", torch.float32)
            resumed = model()
            training.optimize(resumed, examples, examples[:2], tokenizer, cfg, interrupted, "fixture-fingerprint", "cpu", torch.float32, interrupted / "checkpoint-000002")
            for key, value in get_peft_model_state_dict(resumed).items():
                torch.testing.assert_close(value, expected[key], atol=1e-7, rtol=1e-7)
            checkpoint = sorted(interrupted.glob("checkpoint-*"))[-1]
            opt = torch.optim.AdamW([p for p in resumed.parameters() if p.requires_grad])
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1)
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                training.restore_checkpoint(resumed, opt, sched, scaler, checkpoint, "different-fingerprint")


if __name__ == "__main__":
    unittest.main()
