import json
import tempfile
import unittest
from pathlib import Path

from experiments.final_test import run,score
from src.common import ROOT,sha256,write_json,write_jsonl
from src.responses.data import load_response_split
from src.data_access import load_split
from src.responses.prepare import prepare_record


class FinalTestTests(unittest.TestCase):
    def test_development_loaders_still_reject_test(self):
        for loader in (load_split,load_response_split):
            with self.assertRaises(ValueError):loader('test')

    def test_test_record_uses_existing_context_and_reference_rules(self):
        cfg=json.loads((ROOT/'configs/responses/data.v1.json').read_text())
        policy=json.loads((ROOT/cfg['policy_file']).read_text())
        original=load_split('train')[0]
        raw={eid:{'response':'fixture source response'} for eid in original['source_example_ids']}
        expected=prepare_record(original,'test',raw,cfg,policy)
        actual=run.make_record(original,cfg,policy)
        for name in ('example_id','group_id','split','instruction','gold_intent','gold_specialist','allowed_context','reference_response','expected_workflow'):
            self.assertEqual(actual[name],expected[name])

    def test_test_prompt_does_not_include_hidden_query_metadata(self):
        policy=json.loads((ROOT/'configs/responses/company_policy.v1.json').read_text())
        row={'example_id':'fixture','group_id':'fixture','split':'test','instruction':'Where is my order?',
            'allowed_context':{},'reference_response':'HIDDEN_REFERENCE','gold_intent':'HIDDEN_LABEL','gold_specialist':'HIDDEN_GROUP'}
        for condition in run.CONDITIONS:
            prompt=run.prompt_for(row,policy,[],condition)
            self.assertNotIn('HIDDEN',prompt)
            self.assertIn('Where is my order?',prompt)

    def test_resume_rejects_changed_route_or_prompt(self):
        row={'example_id':'one','group_id':'group','instruction':'question','allowed_context':{},
             'reference_response':'reference','gold_intent':'orders'}
        route={'selected_specialist':'refunds'}
        saved={**row,'fingerprint':'same','split':'test','condition':run.CONDITIONS[2],
               'adapter_group':'refunds','routing':route,'exact_prompt':'prompt'}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'record.json';write_json(path,saved)
            run.read_saved(path,row,'same',run.CONDITIONS[2],'refunds',route,'prompt')
            with self.assertRaises(ValueError):
                run.read_saved(path,row,'same',run.CONDITIONS[2],'orders',route,'prompt')
            with self.assertRaises(ValueError):
                run.read_saved(path,row,'same',run.CONDITIONS[2],'refunds',route,'changed prompt')

    def fixture(self,path,changed=False):
        conditions={}
        for name in run.CONDITIONS:
            rows=[{'example_id':'one','group_id':'group','split':'test','fingerprint':'same','gold_intent':'orders',
                'instruction':'question','allowed_context':{},'reference_response':'reference','raw_response':'answer'}]
            if changed and name==run.CONDITIONS[-1]:rows[0]['reference_response']='different'
            dest=path/name/'predictions.jsonl';write_jsonl(dest,rows)
            conditions[name]={'predictions_sha256':sha256(dest)}
        write_json(path/'suite.json',{'status':'complete','fingerprint':'same','query_ids':['one'],'conditions':conditions})

    def test_final_scorer_checks_alignment_and_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder);self.fixture(path)
            _,inputs=score.load_inputs(path,expected_count=1)
            self.assertEqual(set(inputs),set(run.CONDITIONS))
            self.fixture(path,changed=True)
            with self.assertRaisesRegex(ValueError,'share messages'):
                score.load_inputs(path,expected_count=1)

    def test_group_bootstrap_is_paired_and_reproducible(self):
        rows=[{'group_id':'a','gold_intent':'intent'},{'group_id':'a','gold_intent':'intent'},{'group_id':'b','gold_intent':'intent'}]
        inputs={name:rows for name in run.CONDITIONS}
        def values(f):
            return [{'gold_intent':'intent','bertscore_f1':f,'bertscore_precision':f,'bertscore_recall':f,'empty_candidate':False} for _ in rows]
        scores={name:values(f) for name,f in zip(run.CONDITIONS,[.7,.8,.9])}
        first=score.bootstrap(inputs,scores,repetitions=20)
        self.assertEqual(first,score.bootstrap(inputs,scores,repetitions=20))
        self.assertAlmostEqual(first[-1]['mean_f1_difference'],.1)
        self.assertAlmostEqual(first[-1]['intent_macro_f1_ci_low'],.1)
        self.assertAlmostEqual(first[-1]['intent_macro_f1_ci_high'],.1)


if __name__=='__main__':
    unittest.main()
