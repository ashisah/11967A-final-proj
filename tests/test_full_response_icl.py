import contextlib
import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from experiments.response_icl import full_validation as full
from src.common import ROOT, sha256, write_json, write_jsonl


class FullICLTests(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads((ROOT / 'configs/responses/company_policy.v1.json').read_text())
        self.config = json.loads(full.run.CONFIG.read_text())
        self.demos = {1: [dict(example_id=f'train-{i}', group_id=f'train-group-{i}', split='train',
            instruction=f'demo {i}', allowed_context={}, reference_response=f'answer {i}') for i in range(12)]}
        self.queries = [dict(example_id=f'val-{i}', group_id=f'val-group-{i}', split='validation',
            instruction=f'question {i}', allowed_context={}, reference_response=f'reference {i}') for i in range(2)]

    def fixture(self, root):
        records = [{**r, 'fingerprint': 'screen', 'adapter': None,
                    'demonstration_ids': [d['example_id'] for d in self.demos[1]],
                    'exact_prompt': full.run.render_prompt(r, self.policy, self.demos[1], 'guided')}
                   for r in self.queries]
        path = root / full.CONDITION / 'predictions.jsonl'
        write_jsonl(path, records)
        state = {'status': 'complete', 'fingerprint': 'screen', 'config': self.config,
                 'source_sha256': {}, 'query_ids': [r['example_id'] for r in records],
                 'demonstration_ids': {'1': records[0]['demonstration_ids']},
                 'conditions': {full.CONDITION: {'predictions_sha256': sha256(path)}}}
        write_json(root / 'suite.json', state)
        return state, records

    def test_selects_only_original_15b_guided_with_twelve_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            self.fixture(source)
            _, config = full.selected_source(source)
            self.assertEqual(full.run.conditions(config, ['qwen15b']), [('qwen15b', 'guided', 1)])
            self.assertEqual(list(config['models']), ['qwen15b'])
            self.assertEqual(config['models']['qwen15b']['model_id'], 'Qwen/Qwen2.5-1.5B-Instruct')

    def test_material_rejects_changed_demo_order_or_prompt(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(full, 'EXPECTED_EXAMPLES', 2):
            source = Path(directory)
            state, records = self.fixture(source)
            full.verify_material(source, state, self.queries, self.demos, self.policy)
            with self.assertRaisesRegex(ValueError, 'same twelve'):
                full.verify_material(source, state, self.queries, {1: self.demos[1][::-1]}, self.policy)
            records[0]['exact_prompt'] += 'CHANGED'
            write_jsonl(source / full.CONDITION / 'predictions.jsonl', records)
            with self.assertRaisesRegex(ValueError, 'screened guided prompt'):
                full.verify_material(source, state, self.queries, self.demos, self.policy)

    def test_material_rejects_missing_duplicate_or_test_queries(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(full, 'EXPECTED_EXAMPLES', 2):
            source = Path(directory)
            state, _ = self.fixture(source)
            for queries in [self.queries[:1], [self.queries[0]] * 2]:
                with self.assertRaisesRegex(ValueError, 'distinct validation'):
                    full.verify_material(source, state, queries, self.demos, self.policy)
            queries = deepcopy(self.queries)
            queries[1]['split'] = 'test'
            with self.assertRaisesRegex(ValueError, 'Only validation'):
                full.verify_material(source, state, queries, self.demos, self.policy)

    def test_completed_full_run_is_verified_without_generating_again(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            source, output = root / 'screen', root / 'full'
            state, _ = self.fixture(source)
            config = deepcopy(self.config)
            config['models'] = {'qwen15b': config['models']['qwen15b']}
            config.update(variants=['guided'], shots_per_intent=[1])
            write_json(root / 'data/manifest.json', {})
            entry = root / 'entry.py'
            entry.write_text('# fixture launcher\n')
            def finish(cfg, models, suite, queries, demos, policy, fingerprint, current):
                self.assertEqual(full.run.conditions(cfg, models), [('qwen15b', 'guided', 1)])
                records = [{'example_id': r['example_id'], 'fingerprint': fingerprint} for r in queries]
                path = suite / full.CONDITION / 'predictions.jsonl'
                write_jsonl(path, records)
                current['conditions'] = {full.CONDITION: {'predictions_sha256': sha256(path)}}
            with contextlib.ExitStack() as stack:
                for name, value in [('ROOT', root), ('__file__', str(entry)), ('EXPECTED_EXAMPLES', 2)]:
                    stack.enter_context(patch.object(full, name, value))
                stack.enter_context(patch.object(full, 'verify_package'))
                stack.enter_context(patch.object(full, 'selected_source', return_value=(state, config)))
                stack.enter_context(patch.object(full, 'version', return_value='test'))
                stack.enter_context(patch.object(full.run, 'material', return_value=({'output_dir':'data'}, self.policy, self.queries, self.demos)))
                stack.enter_context(patch.object(full.run, 'primary_tokenizer'))
                stack.enter_context(patch.object(full.run, 'preflight', return_value=4227))
                stack.enter_context(patch.object(full.run, 'wait_for_specialists', side_effect=lambda _: contextlib.nullcontext()))
                generate = stack.enter_context(patch.object(full.run, 'run_suite', side_effect=finish))
                stack.enter_context(patch('sys.argv', ['full', '--source-suite', str(source), '--run-dir', str(output)]))
                full.main()
                full.main()
                self.assertEqual(generate.call_count, 1)
                self.assertEqual(json.loads((output / 'suite.json').read_text())['status'], 'complete')
                path = output / full.CONDITION / 'predictions.jsonl'
                path.write_text(path.read_text() + '\n')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    full.main()


if __name__ == '__main__':
    unittest.main()
