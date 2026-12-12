import json
import tempfile
import unittest
from pathlib import Path

from experiments.response_validation import run
from src.common import ROOT, sha256, write_json


class ValidationTests(unittest.TestCase):
    def test_misrouted_messages_are_retained_in_predicted_group(self):
        rows = [{'example_id': 'one', 'gold_specialist': 'orders'}, {'example_id': 'two', 'gold_specialist': 'delivery'}]
        routes = {'one': {'selected_specialist': 'refunds'}, 'two': {'selected_specialist': 'delivery'}}
        batches = dict(run.tasks(rows, routes))
        self.assertEqual(batches['generalist'], rows)
        self.assertEqual(batches['refunds'], [rows[0]])
        self.assertEqual(batches['orders'], [])
        self.assertEqual(sum(len(batches[g]) for g in run.GROUPS), len(rows))

    def test_prompt_excludes_gold_and_reference_and_matches_common_prompt(self):
        policy = json.loads((ROOT / 'configs/responses/company_policy.v1.json').read_text())
        row = {'instruction': 'Where is my refund?', 'allowed_context': {}, 'gold_intent': 'SECRET_INTENT',
               'gold_specialist': 'SECRET_GROUP', 'reference_response': 'SECRET_REFERENCE'}
        prompt = run.prompt_for(row, policy)
        self.assertNotIn('SECRET', prompt)
        self.assertIn('Where is my refund?', prompt)
        self.assertEqual(prompt, run.icl.render_prompt(row, policy, [], 'plain'))

    def test_resume_rejects_different_route_adapter_or_reference(self):
        row = {'example_id': 'one', 'instruction': 'question', 'allowed_context': {}, 'reference_response': 'reference'}
        route = {'selected_specialist': 'orders'}
        saved = {**row, 'fingerprint': 'same', 'adapter_group': 'orders', 'routing': route}
        run.verify_saved(saved, row, 'same', 'orders', route)
        with self.assertRaises(ValueError):
            run.verify_saved(saved, row, 'same', 'refunds', route)
        with self.assertRaises(ValueError):
            run.verify_saved(saved, row, 'same', 'orders', {'selected_specialist': 'refunds'})
        with self.assertRaises(ValueError):
            run.verify_saved(saved, {**row, 'reference_response': 'changed'}, 'same', 'orders', route)

    def test_adapter_verification_rejects_modified_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'best_adapter').mkdir()
            weights = path / 'best_adapter/adapter_model.safetensors'
            weights.write_bytes(b'example weights')
            cfg = {'model_id': 'model', 'model_revision': 'rev', 'tokenizer_revision': 'rev', 'partition': 'orders'}
            write_json(path / 'run.json', {'status': 'complete', 'configuration': cfg, 'base_weights_sha256': 'base',
                'outputs_sha256': {'best_adapter/adapter_model.safetensors': sha256(weights)}})
            write_json(path / 'best_adapter/adapter_config.json', {'base_model_name_or_path': 'model'})
            run.adapter_spec(path, 'orders', cfg)
            weights.write_bytes(b'changed weights')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                run.adapter_spec(path, 'orders', cfg)


if __name__ == '__main__':
    unittest.main()
