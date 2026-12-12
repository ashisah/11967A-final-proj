import copy
import json
import unittest
from experiments.routing_diagnostic import run
from experiments.bertscore import run as metric


def row(eid,gold='track_order',predicted='cancel_order',selected='orders'):
    return {'example_id':eid,'gold_intent':gold,'gold_specialist':run.INTENT_GROUP[gold],
        'instruction':'question','allowed_context':{},'reference_response':'reference','raw_response':'reply',
        'exact_prompt':'prompt','adapter_group':selected,
        'routing':{'predicted_intent':predicted,'selected_specialist':selected}}


def scores(rows,values):
    return metric.attach_scores(rows,values,values,values,[[2,2]]*len(rows))


class RoutingDiagnosticTests(unittest.TestCase):
    def test_only_wrong_group_messages_require_generation(self):
        rows=[row('a','cancel_order','cancel_order','orders'),row('b','change_order','cancel_order','orders'),row('c')]
        counts,wrong=run.partition(rows)
        self.assertEqual(counts,{'examples':3,'correct_intent':1,'wrong_intent_correct_group':1,'wrong_group':1})
        self.assertEqual([r['example_id'] for r in wrong],['c'])

    def test_inconsistent_mapping_is_rejected(self):
        bad=row('a');bad['gold_specialist']='refunds'
        with self.assertRaisesRegex(ValueError,'mapping mismatch'):run.partition([bad])

    def test_aggregate_reuses_unaffected_scores_and_preserves_originals(self):
        rows=[row('a','cancel_order','cancel_order','orders'),row('b')]
        old=scores(rows,[.9,.4]);snapshot=copy.deepcopy(old)
        wrong=[rows[1]];new=scores(wrong,[.8]);rescored=scores(wrong,[.4])
        details,full,summary=run.compare(rows,old,wrong,{},new,rescored)
        self.assertEqual(old,snapshot)
        self.assertAlmostEqual(summary['original_overall_mean_f1'],.65)
        self.assertAlmostEqual(summary['oracle_reconstructed_overall_mean_f1'],.85)
        self.assertAlmostEqual(summary['overall_mean_f1_difference'],.2)
        self.assertEqual(full[0]['score_provenance'],'reused original correct-group reply')
        self.assertAlmostEqual(details[0]['f1_difference_same_scoring_call'],.4)

    def test_correct_route_can_score_worse_without_hiding_it(self):
        rows=[row('a')];old=scores(rows,[.9]);new=scores(rows,[.8])
        _,_,summary=run.compare(rows,old,rows,{},new,old)
        self.assertEqual(summary['f1_decreased'],1)
        self.assertAlmostEqual(summary['overall_mean_f1_difference'],-.1)

    def test_original_scorer_reproduction_is_checked(self):
        rows=[row('a')]
        with self.assertRaisesRegex(ValueError,'reproduction drift'):
            run.compare(rows,scores(rows,[.9]),rows,{},scores(rows,[.8]),scores(rows,[.7]))

    def test_zero_misroutes_need_no_new_scores(self):
        rows=[row('a','track_order','track_order','delivery')];old=scores(rows,[.9])
        details,_,summary=run.compare(rows,old,[],{},[],[])
        self.assertEqual(details,[])
        self.assertEqual(summary['overall_mean_f1_difference'],0)
        self.assertIsNone(summary['misrouted_original_mean_f1'])

    def test_corrected_reply_keeps_message_evidence_reference_and_prompt(self):
        original=row('a')
        saved={**original,'diagnostic_fingerprint':'same','adapter_group':'delivery','original_routing':original['routing']}
        run.verify_corrected(saved,original,'same')
        with self.assertRaises(ValueError):run.verify_corrected({**saved,'exact_prompt':'changed'},original,'same')
        with self.assertRaises(ValueError):run.verify_corrected({**saved,'adapter_group':'orders'},original,'same')

    def test_original_prompt_is_preserved_despite_saved_json_key_order(self):
        policy=json.loads((run.ROOT/'configs/responses/company_policy.v1.json').read_text())
        original=row('a');original['allowed_context']={'z':1,'a':2}
        original['exact_prompt']=run.final.adapters.prompt_for(original,policy)
        reloaded=json.loads(json.dumps(original,sort_keys=True))
        self.assertNotEqual(reloaded['exact_prompt'],run.final.adapters.prompt_for(reloaded,policy))
        run.verify_original_prompt(reloaded,policy)
        with self.assertRaises(ValueError):run.verify_original_prompt({**reloaded,'instruction':'changed'},policy)


if __name__=='__main__':unittest.main()
