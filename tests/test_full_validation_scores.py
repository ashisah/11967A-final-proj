import tempfile
import unittest
from pathlib import Path
from experiments.bertscore import validation_suite as full
from src.common import write_json, write_jsonl, sha256


class FullScoringTests(unittest.TestCase):
    def fixture(self, folder, changed=False):
        folders = [folder / 'icl', folder / 'adapters']
        for suite, names in zip(folders, [['qwen15b/guided_shots1'], ['qwen15b/generalist','qwen15b/tfidf_specialists']]):
            conditions = {}
            for name in names:
                row = {'example_id':'one','fingerprint':'same','split':'validation','instruction':'question',
                    'gold_intent':'orders','allowed_context':{},'reference_response':'reference', 'raw_response':'answer'}
                if changed and suite == folders[1]:
                    row['reference_response'] = 'different reference'
                path = suite / name / 'predictions.jsonl'
                write_jsonl(path,[row]); conditions[name] = {'predictions_sha256':sha256(path)}
            write_json(suite / 'suite.json',{'status':'complete','query_ids':['one'],'fingerprint':'same','conditions':conditions})
        return folders

    def test_three_systems_with_same_evidence_and_references_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = full.audit(self.fixture(Path(directory)),expected_count=1)
            self.assertEqual(set(inputs),full.EXPECTED)

    def test_cross_suite_reference_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'identical validation'):
                full.audit(self.fixture(Path(directory),changed=True),expected_count=1)

    def test_small_screen_cannot_be_mistaken_for_full_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'1019 validation'):
                full.audit(self.fixture(Path(directory)))


if __name__ == '__main__':
    unittest.main()
