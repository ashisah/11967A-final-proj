import json
import math
import tempfile
import unittest
from pathlib import Path

from experiments.bertscore import run
from src.common import sha256,write_json,write_jsonl


def row(eid='one',intent='a',candidate='reply',reference='reference'):
    return {'example_id':eid,'gold_intent':intent,'raw_response':candidate,'reference_response':reference,
            'split':'validation','fingerprint':'same','instruction':'question','allowed_context':{'order':None},
            'demonstration_ids':[],'stop_reason':'eos'}


class BERTScoreTests(unittest.TestCase):
    def test_overall_and_intent_macro_averages_are_different_when_unbalanced(self):
        rows=[row('a1','a'),row('a2','a'),row('b1','b')]
        scores=run.attach_scores(rows,[1]*3,[1]*3,[0.2,0.4,0.9],[[3,3]]*3)
        summary=run.aggregate(scores)
        self.assertAlmostEqual(summary['mean_f1'],0.5)
        self.assertAlmostEqual(summary['intent_macro_f1'],0.6)
        self.assertEqual(summary['by_intent']['a']['examples'],2)

    def test_empty_candidate_is_retained_and_scored_zero(self):
        rows=[row(candidate='  '),row('two',candidate='reply')]
        scores=run.attach_scores(rows,[float('nan'),0.8],[float('nan'),0.7],[float('nan'),0.75],[[2,3],[3,3]])
        summary=run.aggregate(scores)
        self.assertEqual(summary['examples'],2)
        self.assertEqual(summary['empty_candidates'],1)
        self.assertEqual(scores[0]['raw_response'],'  ')
        self.assertEqual(summary['mean_f1'],0.375)

    def test_nonfinite_or_wrong_length_scores_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'Non-finite'):
            run.attach_scores([row()],[0.8],[0.7],[float('nan')],[[3,3]])
        with self.assertRaisesRegex(ValueError,'output length'):
            run.attach_scores([row()],[0.8],[0.7],[],[[3,3]])

    def test_long_inputs_are_rejected_before_truncation(self):
        class Tokenizer:
            def encode(self,text,**kwargs):
                self.kwargs=kwargs
                return list(range(len(text)+2))
            def build_inputs_with_special_tokens(self,ids):return [0,2]
        tokenizer=Tokenizer()
        lengths=run.audit_lengths(tokenizer,[row(candidate=' hi ',reference='x')],8)
        self.assertEqual(lengths,[[4,3]])
        self.assertFalse(tokenizer.kwargs['truncation'])
        self.assertTrue(tokenizer.kwargs['add_prefix_space'])
        with self.assertRaisesRegex(ValueError,'No text was truncated'):
            run.audit_lengths(tokenizer,[row(candidate='x'*20)],8)

    def test_rank_orders_by_intent_macro_f1(self):
        summary=lambda macro,mean:{'intent_macro_f1':macro,'mean_f1':mean,'by_intent':{}}
        ranked=run.ranking({'a':summary(0.7,0.9),'b':summary(0.8,0.8),'c':summary(0.8,0.7)})
        self.assertEqual([r['condition'] for r in ranked],['b','c','a'])

    def test_saved_scores_cannot_be_reused_for_another_condition(self):
        rows=[row()]
        scores=run.attach_scores(rows,[0.8],[0.7],[0.75],[[3,3]])
        run.verify_score_alignment(scores,rows)
        with self.assertRaisesRegex(ValueError,'original responses'):
            run.verify_score_alignment(scores,[row(candidate='different reply')])

    def test_loader_checks_source_hashes_ids_and_shared_references(self):
        with tempfile.TemporaryDirectory() as directory:
            suite=Path(directory)
            for name in ['one','two']:
                write_jsonl(suite/name/'predictions.jsonl',[row()])
            state={'status':'complete','query_ids':['one'],'fingerprint':'same','conditions':{
                name:{'predictions_sha256':sha256(suite/name/'predictions.jsonl')} for name in ['one','two']}}
            write_json(suite/'suite.json',state)
            _,inputs,_=run.load_inputs(suite)
            self.assertEqual(len(inputs),2)
            write_jsonl(suite/'two/predictions.jsonl',[row(reference='DIFFERENT REFERENCE')])
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                run.load_inputs(suite)
            state['conditions']['two']['predictions_sha256']=sha256(suite/'two/predictions.jsonl')
            write_json(suite/'suite.json',state)
            with self.assertRaisesRegex(ValueError,'references differ'):
                run.load_inputs(suite)

    def test_loader_rejects_test_records(self):
        with tempfile.TemporaryDirectory() as directory:
            suite=Path(directory)
            record={**row(),'split':'test'}
            write_jsonl(suite/'one/predictions.jsonl',[record])
            write_json(suite/'suite.json',{'status':'complete','query_ids':['one'],'fingerprint':'same',
                'conditions':{'one':{'predictions_sha256':sha256(suite/'one/predictions.jsonl')}}})
            with self.assertRaisesRegex(ValueError,'validation replies only'):
                run.load_inputs(suite)


if __name__=='__main__':unittest.main()
