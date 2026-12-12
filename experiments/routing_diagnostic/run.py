"""Correct only wrong-group routes, then compare with the original test answers."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from experiments.final_test import run as final, score as final_score
from experiments.bertscore import run as metric
from src.common import ROOT, digest, read_jsonl, sha256, write_csv, write_json, write_jsonl
from src.responses.grounding import INTENT_GROUP
from src.responses.prompting import policy_input

NAME = 'qwen15b/tfidf_specialists'
OUTPUT = 'results/responses/routing_diagnostic/test-v1'


def partition(rows):
    counts = {'examples':len(rows),'correct_intent':0,'wrong_intent_correct_group':0,'wrong_group':0}
    wrong = []
    for row in rows:
        route=row['routing']
        if row['gold_specialist']!=INTENT_GROUP[row['gold_intent']] or route['selected_specialist']!=INTENT_GROUP[route['predicted_intent']]:
            raise ValueError('Intent-to-group mapping mismatch')
        if row['adapter_group']!=route['selected_specialist']:
            raise ValueError('Recorded generation adapter differs from predicted route')
        if route['selected_specialist']!=row['gold_specialist']:
            wrong.append(row);counts['wrong_group']+=1
        elif route['predicted_intent']!=row['gold_intent']:
            counts['wrong_intent_correct_group']+=1
        else:
            counts['correct_intent']+=1
    return counts,wrong


def verify_original_prompt(row,policy):
    # Saved JSON objects have sorted keys; reserializing them would change prompt tokens.
    # Parse/compare the saved prompt's fields, then use that exact original text for generation.
    system=final.adapters.messages_for(row,policy)[0]['content']
    prefix='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\nCompany policy:\n'
    suffix='<|im_end|>\n<|im_start|>assistant\n'
    prompt=row['exact_prompt']
    if not prompt.startswith(prefix) or not prompt.endswith(suffix):
        raise ValueError('Original specialist prompt differs from the frozen common format')
    policy_text,rest=prompt[len(prefix):-len(suffix)].split('\n\nEvidence snapshot:\n',1)
    evidence_text,message_text=rest.split('\n\nCustomer message:\n',1)
    if (json.loads(policy_text)!=policy_input(policy) or json.loads(evidence_text)!=row['allowed_context']
        or json.loads(message_text)!=row['instruction']):
        raise ValueError('Original prompt policy, evidence or customer message changed')


def source_inputs(source,lock):
    state,inputs=final_score.load_inputs(source)
    if state['lock_sha256']!=sha256(ROOT/final.LOCK):
        raise ValueError('Original test results used a different lock')
    rows=inputs[NAME]
    policy=json.loads((ROOT/lock['data_config']['policy_file']).read_text())
    for row in rows:
        verify_original_prompt(row,policy)
    folder=source/'metrics/bertscore-v1'
    meta=json.loads((folder/'run.json').read_text())
    if meta['status']!='complete' or meta['generation_fingerprint']!=state['fingerprint'] or meta['metric_configuration']!=lock['metric_config']:
        raise ValueError('Complete the original locked test scoring before this diagnostic')
    for path,expected in meta['outputs_sha256'].items():
        if sha256(folder/path)!=expected:raise ValueError('Original test score output changed')
    scores=read_jsonl(folder/NAME/'scores.jsonl')
    metric.verify_score_alignment(scores,rows)
    return state,rows,scores,meta,policy


def verify_corrected(saved,original,fingerprint):
    if saved['diagnostic_fingerprint']!=fingerprint or saved['adapter_group']!=original['gold_specialist']:
        raise ValueError('Corrected reply used different settings/adapter')
    for key in ('example_id','gold_intent','gold_specialist','instruction','allowed_context','reference_response','exact_prompt'):
        if saved[key]!=original[key]:raise ValueError('Corrected reply changed the original message, prompt, evidence or reference')
    if saved['original_routing']!=original['routing']:
        raise ValueError('Original routing provenance changed')


def corrected_replies(wrong,lock,specs,policy,output,fingerprint,meta):
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expose one bfloat16-capable NVIDIA GPU')
    cfg=lock['training_config'];gen=lock['generation_config']
    torch.set_num_threads(4);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    weights=hf_hub_download(cfg['model_id'],'model.safetensors',revision=cfg['model_revision'],cache_dir=ROOT/'models/hf')
    if final.icl.file_hash(weights)!=lock['base_weights_sha256']:raise ValueError('Backbone checksum changed')
    tokenizer=final.icl.primary_tokenizer(gen)
    results={}
    for group in final.adapters.GROUPS:
        selected=[r for r in wrong if r['gold_specialist']==group]
        pending=[]
        for row in selected:
            path=output/'predictions'/(row['example_id']+'.json')
            if path.exists():
                saved=json.loads(path.read_text());verify_corrected(saved,row,fingerprint);results[row['example_id']]=saved
            else:pending.append(row)
        if not pending:continue
        final.icl.emit('oracle_adapter_start',correct_specialist=group,new_replies=len(pending))
        started=time.perf_counter()
        base=AutoModelForCausalLM.from_pretrained(cfg['model_id'],revision=cfg['model_revision'],cache_dir=ROOT/'models/hf',
            torch_dtype=torch.bfloat16,attn_implementation='sdpa',trust_remote_code=False,use_safetensors=True)
        model=PeftModel.from_pretrained(base,specs[group]['adapter_dir'],is_trainable=False).to('cuda:0').eval()
        model.requires_grad_(False);model.config.use_cache=True
        meta.setdefault('adapter_load_seconds',{})[group]=time.perf_counter()-started
        try:
            for row in pending:
                # Exact original common prompt: the gold label selects weights only.
                result=final.icl.generate_one(model,tokenizer,row['exact_prompt'],row,gen,'cuda:0')
                saved={**row,**result,'diagnostic_fingerprint':fingerprint,'condition':'oracle_specialist_diagnostic',
                    'adapter_group':group,'adapter_sha256':specs[group]['adapter_sha256'],
                    'original_routing':row['routing'],'routing':None,'selector':'gold specialist; post-test diagnostic only'}
                verify_corrected(saved,row,fingerprint)
                write_json(output/'predictions'/(row['example_id']+'.json'),saved)
                results[row['example_id']]=saved
                final.icl.emit('oracle_response_saved',example_id=row['example_id'],correct_specialist=group)
        finally:
            del model,base
            torch.cuda.empty_cache()
    return results


def score_pairs(wrong,corrected,lock,original_meta,meta):
    import torch
    from bert_score import BERTScorer
    from huggingface_hub import snapshot_download
    cfg=lock['metric_config']
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    snapshot=Path(snapshot_download(repo_id=cfg['model_id'],revision=cfg['model_revision'],cache_dir=ROOT/'models/metric-hf',
        allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json','added_tokens.json']))
    assets={p.name:metric.file_hash(p) for p in snapshot.iterdir() if p.is_file()}
    if assets!=original_meta['scorer_files_sha256']:raise ValueError('Scorer model/tokenizer differs from original test scoring')
    scorer=BERTScorer(model_type=str(snapshot),num_layers=cfg['num_layers'],batch_size=cfg['batch_size'],nthreads=4,
        lang=cfg['language'],idf=cfg['idf'],rescale_with_baseline=cfg['rescale_with_baseline'],
        use_fast_tokenizer=cfg['use_fast_tokenizer'],device='cuda:0')
    scorer._model.float();scorer._tokenizer.model_max_length=cfg['max_scorer_tokens']
    all_rows=wrong+[corrected[r['example_id']] for r in wrong]
    lengths=metric.audit_lengths(scorer._tokenizer,all_rows,cfg['max_scorer_tokens'])
    _,_,check=scorer.score(['The order is processing.'],['The order is processing.'],batch_size=cfg['batch_size'])
    if not math.isfinite(float(check[0])) or abs(float(check[0])-1)>1e-4:raise ValueError('Scorer self-check failed')
    p,r,f=scorer.score([x['raw_response'] for x in all_rows],[x['reference_response'] for x in all_rows],batch_size=cfg['batch_size'],verbose=True)
    values=metric.attach_scores(all_rows,p.tolist(),r.tolist(),f.tolist(),lengths)
    meta['scorer_files_sha256']=assets;meta['bert_score_hash']=scorer.hash
    return values[:len(wrong)],values[len(wrong):]


def compare(rows,old_scores,wrong,corrected,new_scores,old_rescored):
    old={r['example_id']:r for r in old_scores};new={r['example_id']:r for r in new_scores}
    rescored={r['example_id']:r for r in old_rescored}
    details=[]
    for row in wrong:
        eid=row['example_id'];before=old[eid]['bertscore_f1'];after=new[eid]['bertscore_f1']
        details.append({'example_id':eid,'gold_intent':row['gold_intent'],'predicted_intent':row['routing']['predicted_intent'],
            'original_specialist':row['routing']['selected_specialist'],'correct_specialist':row['gold_specialist'],
            'original_saved_f1':before,'original_rescored_f1':rescored[eid]['bertscore_f1'],'correct_specialist_f1':after,
            'f1_difference_vs_saved':after-before,'f1_difference_same_scoring_call':after-rescored[eid]['bertscore_f1']})
    full_scores=[{**new[r['example_id']],'score_provenance':'new correct-specialist reply'} if r['example_id'] in new
        else {**old[r['example_id']],'score_provenance':'reused original correct-group reply'} for r in rows]
    baseline=metric.aggregate(old_scores);oracle=metric.aggregate(full_scores)
    n=len(wrong)
    drift=max((abs(d['original_rescored_f1']-d['original_saved_f1']) for d in details),default=0)
    if drift>1e-4:raise ValueError('Original score reproduction drift exceeds 0.0001; investigate before interpreting differences')
    summary={'total_test_messages':len(rows),'misrouted_messages':n,'reused_correct_group_replies':len(rows)-n,
        'original_overall_mean_f1':baseline['mean_f1'],'oracle_reconstructed_overall_mean_f1':oracle['mean_f1'],
        'overall_mean_f1_difference':oracle['mean_f1']-baseline['mean_f1'],
        'original_intent_macro_f1':baseline['intent_macro_f1'],'oracle_reconstructed_intent_macro_f1':oracle['intent_macro_f1'],
        'intent_macro_f1_difference':oracle['intent_macro_f1']-baseline['intent_macro_f1'],
        'misrouted_original_mean_f1':sum(d['original_saved_f1'] for d in details)/n if n else None,
        'misrouted_correct_specialist_mean_f1':sum(d['correct_specialist_f1'] for d in details)/n if n else None,
        'mean_paired_difference_same_scoring_call':sum(d['f1_difference_same_scoring_call'] for d in details)/n if n else None,
        'max_original_score_reproduction_difference':drift,'f1_increased':sum(d['f1_difference_same_scoring_call']>1e-6 for d in details),
        'f1_decreased':sum(d['f1_difference_same_scoring_call']< -1e-6 for d in details),
        'interpretation':'Post-test diagnostic, not an updated primary test result. Positive differences favor correct routing; factual review remains separate.'}
    return details,full_scores,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    bundle=json.loads((ROOT/'ROUTING_DIAGNOSTIC_BUNDLE_MANIFEST.json').read_text())
    for name,h in {**bundle['files_sha256'],**bundle['required_files_sha256']}.items():
        if sha256(ROOT/name)!=h:raise ValueError(f'Diagnostic package/input changed: {name}')
    lock=final.verify_lock();final.verify_runtime(lock)
    source=ROOT/final.OUTPUT;output=ROOT/OUTPUT
    output.mkdir(parents=True,exist_ok=True)
    with (source/'.suite.lock').open('a') as source_lock,(output/'.run.lock').open('a') as own_lock:
        for handle in (source_lock,own_lock):
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('Test evaluation or routing diagnostic is already running') from None
        state,rows,old_scores,original_meta,policy=source_inputs(source,lock)
        counts,wrong=partition(rows)
        final.icl.emit('routing_diagnostic_audit',**counts,new_replies=len(wrong),
            correct_adapter_counts=dict(Counter(r['gold_specialist'] for r in wrong)),original_test_results_modified=False)
        specs=final.specs_for(lock)
        if args.audit_only:return
        packages={p:version(p) for p in original_meta['packages']}
        if packages!=original_meta['packages']:raise ValueError('Scoring software differs from the original test run')
        identity={'final_lock_sha256':sha256(ROOT/final.LOCK),'original_test_fingerprint':state['fingerprint'],
            'original_scoring_fingerprint':original_meta['fingerprint'],'diagnostic_source_sha256':sha256(Path(__file__)),
            'misrouted_ids':[r['example_id'] for r in wrong],'packages':packages,'metric_configuration':lock['metric_config']}
        fingerprint=digest(json.dumps(identity,sort_keys=True))
        previous=json.loads((output/'run.json').read_text()) if (output/'run.json').exists() else {}
        if previous and previous['fingerprint']!=fingerprint:raise ValueError('Diagnostic settings/source changed; use a new versioned diagnostic')
        if previous.get('status')=='complete':
            for name,h in previous['outputs_sha256'].items():
                if sha256(output/name)!=h:raise ValueError('Saved diagnostic output changed')
            print((output/'summary.md').read_text(),flush=True);return
        meta={**previous,**identity,'fingerprint':fingerprint,'status':'running','routing_counts':counts,
            'original_test_results_modified':False,'sessions':previous.get('sessions',[])}
        write_json(output/'run.json',meta);started=time.perf_counter()
        try:
            corrected=corrected_replies(wrong,lock,specs,policy,output,fingerprint,meta) if wrong else {}
            old_rescored,new_scores=score_pairs(wrong,corrected,lock,original_meta,meta) if wrong else ([],[])
            details,full_scores,summary=compare(rows,old_scores,wrong,corrected,new_scores,old_rescored)
            write_jsonl(output/'corrected_predictions.jsonl',[corrected[r['example_id']] for r in wrong])
            write_jsonl(output/'corrected_scores.jsonl',new_scores)
            write_jsonl(output/'rescored_original_scores.jsonl',old_rescored)
            write_jsonl(output/'oracle_reconstructed_scores.jsonl',full_scores)
            write_jsonl(output/'paired_responses.jsonl',[{**d,'instruction':r['instruction'],'allowed_context':r['allowed_context'],
                'reference_response':r['reference_response'],'original_response':r['raw_response'],
                'correct_specialist_response':corrected[r['example_id']]['raw_response']} for d,r in zip(details,wrong)])
            write_csv(output/'comparison.csv',details,list(details[0]) if details else ['example_id'])
            write_json(output/'summary.json',{**counts,**summary})
            lines=['# Routing mistake diagnostic','',f"Wrong-group routes: {len(wrong)} / {len(rows)}. New replies: {len(wrong)}.",'',
                '| Example | Original specialist | Correct specialist | Original F1 | Correct-specialist F1 | Difference |',
                '|---|---|---|---:|---:|---:|']
            for d in details:lines.append(f"| {d['example_id']} | {d['original_specialist']} | {d['correct_specialist']} | {d['original_saved_f1']:.6f} | {d['correct_specialist_f1']:.6f} | {d['f1_difference_vs_saved']:+.6f} |")
            lines+=['',f"Original full-test mean F1: {summary['original_overall_mean_f1']:.6f}",
                f"Reconstructed oracle mean F1: {summary['oracle_reconstructed_overall_mean_f1']:.6f}",
                f"Overall difference: {summary['overall_mean_f1_difference']:+.6f}",'',summary['interpretation'],
                'Correct-group outputs are reused because the frozen adapter, prompt and deterministic decoding are identical.',
                'Original affected replies were also rescored beside corrected replies; paired differences from that same call are in comparison.csv.']
            (output/'summary.md').write_text('\n'.join(lines)+'\n')
            meta.update(status='complete',outputs_sha256={str(p.relative_to(output)):sha256(p) for p in output.rglob('*')
                if p.is_file() and p.suffix in ['.json','.jsonl','.csv','.md'] and p.name!='run.json'})
            print('\n'.join(lines),flush=True)
            final.icl.emit('routing_diagnostic_complete',output_dir=str(output),new_replies=len(wrong))
        except BaseException as exc:
            meta.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc));raise
        finally:
            meta['sessions'].append({'status':meta['status'],'wall_seconds':time.perf_counter()-started})
            write_json(output/'run.json',meta)


if __name__=='__main__':main()
