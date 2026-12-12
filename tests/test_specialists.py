"""Independent initialization, exact partitions, and sequential queue recovery."""
import contextlib
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from src.common import ROOT, sha256, write_json
from src.responses import specialists
from src.responses.data import load_response_split
from src.responses.train import load_material, partition_rows

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from peft import get_peft_model_state_dict
    HAVE_TRAINING = True
except ImportError:
    HAVE_TRAINING = False


class SpecialistTests(unittest.TestCase):
    def test_frozen_disjoint_groups_cover_both_generalist_splits(self):
        configs = specialists.configurations()
        counts = specialists.partition_audit(configs)
        self.assertEqual(counts, {
            "orders": {"train": 1824, "validation": 227, "optimizer_steps": 342},
            "delivery": {"train": 2712, "validation": 338, "optimizer_steps": 510},
            "refunds": {"train": 2053, "validation": 256, "optimizer_steps": 387},
            "escalation": {"train": 1580, "validation": 198, "optimizer_steps": 297},
        })
        for name in ("train", "validation"):
            rows, _ = load_response_split(name)
            self.assertEqual(len(rows), sum(c[name] for c in counts.values()))

    def test_unknown_or_mismatched_specialist_membership_rejected(self):
        configs = specialists.configurations()
        _, _, train, validation, _ = load_material(configs["orders"])
        broken = deepcopy(train[:1])
        broken[0]["gold_specialist"] = "refunds"
        with self.assertRaisesRegex(ValueError, "membership"):
            partition_rows(broken, validation, configs["orders"])
        cfg = {**configs["orders"], "partition": "not-a-specialist"}
        with self.assertRaisesRegex(ValueError, "Unknown response partition"):
            partition_rows(train, validation, cfg)
        cfg = {**configs["orders"], "intents": ["get_refund"]}
        with self.assertRaisesRegex(ValueError, "frozen group mapping"):
            partition_rows(train, validation, cfg)

    def test_same_original_backbone_and_hyperparameters_required(self):
        original = specialists.read_config
        def changed(path):
            cfg = original(path)
            if path.endswith("orders_lora.v1.json"):
                cfg["model_id"] = "results/responses/generalist/best_adapter"
            return cfg
        with patch.object(specialists, "read_config", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "original backbone"):
                specialists.configurations()

    def test_resume_cannot_import_a_different_adapter(self):
        cfg = specialists.configurations()["orders"]
        source = {"sha256": "source"}
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.assertEqual(specialists.existing_action(run, cfg, source, "dataset"), "fresh")
            meta = {"configuration": cfg, "source": source, "mode": "train", "data_audit": {"dataset_manifest_sha256": "dataset"},
                    "initialization": {"adapter": "fresh_lora", "initial_adapter": None}, "status": "failed"}
            write_json(run / "run.json", meta)
            write_json(run / "latest_checkpoint.json", {"path": "checkpoint-000100"})
            self.assertEqual(specialists.existing_action(run, cfg, source, "dataset"), "resume")
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                specialists.existing_action(run, specialists.configurations()["refunds"], source, "dataset")
            meta["initialization"]["initial_adapter"] = "generalist/best_adapter"
            write_json(run / "run.json", meta)
            with self.assertRaisesRegex(ValueError, "fresh adapter"):
                specialists.existing_action(run, cfg, source, "dataset")

    def test_queue_runs_in_order_skips_completed_and_stops_on_failure(self):
        configs = specialists.configurations()
        source = {"sha256": "fixture", "files": {}}
        data_cfg = specialists.read_config()
        dataset_sha = sha256(ROOT / data_cfg["output_dir"] / "manifest.json")
        calls = []
        fail = [False]
        class Process:
            def __init__(self, command, **kwargs):
                self.group = Path(command[command.index("--config") + 1]).name.split("_lora")[0]
                self.run = Path(command[-1])
                calls.append(self.group)
                if len(calls) > 1:
                    previous = specialists.ORDER[specialists.ORDER.index(self.group) - 1]
                    prior = json.loads((self.run.parent / previous / "run.json").read_text())
                    self.assert_prior_complete = prior["status"] == "complete"
                    assert self.assert_prior_complete
                self.stdout = iter(["child output\n"])
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def wait(self):
                if fail[0]: return 1
                best = {"response_nll": 0.5, "optimizer_step": 2}
                write_json(self.run / "best_validation.json", best)
                meta = {"configuration": configs[self.group], "source": source, "mode": "train",
                        "data_audit": {"dataset_manifest_sha256": dataset_sha}, "status": "complete",
                        "initialization": {"adapter": "fresh_lora", "initial_adapter": None},
                        "outputs_sha256": {"best_validation.json": sha256(self.run / "best_validation.json")},
                        "total_recorded_session_seconds": 10.0, "total_recorded_active_instance_estimate_usd": None}
                write_json(self.run / "run.json", meta)
                return 0
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(specialists, "source_fingerprint", return_value=source), \
                patch.object(specialists, "verify_update"), \
                patch.object(specialists, "partition_audit", return_value={}), \
                patch.object(specialists.subprocess, "Popen", side_effect=Process):
            batch = Path(directory) / "success"
            argv = ["specialists", "--batch-dir", str(batch)]
            with patch("sys.argv", argv): specialists.main()
            self.assertEqual(calls, list(specialists.ORDER))
            state = json.loads((batch / "queue.json").read_text())
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["total_recorded_training_seconds"], 40)
            with patch("sys.argv", argv): specialists.main()
            self.assertEqual(calls, list(specialists.ORDER))
            calls.clear(); fail[0] = True
            failed_batch = Path(directory) / "failed"
            with patch("sys.argv", ["specialists", "--batch-dir", str(failed_batch)]):
                with self.assertRaisesRegex(RuntimeError, "sequence stopped"):
                    specialists.main()
            self.assertEqual(calls, ["orders"])
            self.assertEqual(json.loads((failed_batch / "queue.json").read_text())["status"], "failed")

    @unittest.skipUnless(HAVE_TRAINING, "Use .venv-responses for real LoRA tensors")
    def test_second_specialist_has_fresh_adapter_after_first_is_modified(self):
        from src.responses.train import fresh_lora_model
        torch.set_num_threads(1)
        torch.manual_seed(123)
        backbone = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                    max_position_embeddings=64, use_cache=False, sliding_window=None))
        configs = specialists.configurations()
        # Keep the real adapter rank/targets; only substitute a tiny backbone at the download boundary.
        with patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=lambda *a, **k: deepcopy(backbone)) as load:
            first = fresh_lora_model(configs["orders"], torch.float32, "cpu")
            with torch.no_grad():
                for name, parameter in first.named_parameters():
                    if "lora_B" in name: parameter.fill_(7)
            second = fresh_lora_model(configs["refunds"], torch.float32, "cpu")
            state = get_peft_model_state_dict(second)
            self.assertTrue(all(torch.count_nonzero(value).item() == 0 for name, value in state.items() if "lora_B" in name))
            self.assertTrue(all(torch.all(value == 7).item() for name, value in get_peft_model_state_dict(first).items() if "lora_B" in name))
            for call in load.call_args_list:
                self.assertEqual(call.args[0], "Qwen/Qwen2.5-1.5B-Instruct")
                self.assertEqual(call.kwargs["revision"], "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
            self.assertEqual(load.call_count, 2)
            torch.testing.assert_close(first.base_model.model.model.embed_tokens.weight, backbone.model.embed_tokens.weight)
            torch.testing.assert_close(second.base_model.model.model.embed_tokens.weight, backbone.model.embed_tokens.weight)


if __name__ == "__main__":
    unittest.main()
