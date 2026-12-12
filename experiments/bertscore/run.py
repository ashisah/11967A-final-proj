"""Compute pinned BERTScore for every saved ICL condition; no new replies."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from src.common import ROOT, digest, sha256, write_csv, write_json, write_jsonl

CONFIG = ROOT / "experiments/bertscore/config.v1.json"


def file_hash(path):
    hasher=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):hasher.update(block)
    return hasher.hexdigest()


def verify_package():
    path=ROOT/'BERTSCORE_BUNDLE_MANIFEST.json'
    if path.exists():
        manifest=json.loads(path.read_text())
        for relative,expected in {**manifest['files_sha256'],**manifest['required_files_sha256']}.items():
            if file_hash(ROOT/relative)!=expected:
                raise ValueError(f'BERTScore package/input checksum mismatch: {relative}')


def load_inputs(suite):
    state=json.loads((suite/'suite.json').read_text())
    if state['status']!='complete':raise ValueError('Finish response generation before scoring')
    inputs={}; hashes={}; comparable={}; expected_demos=None
    for name,summary in sorted(state['conditions'].items()):
        path=suite/name/'predictions.jsonl'
        hashes[name]=sha256(path)
        if hashes[name]!=summary['predictions_sha256']:
            raise ValueError(f'Prediction checksum mismatch: {name}')
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        ids=[r['example_id'] for r in rows]
        if ids!=state['query_ids'] or len(set(ids))!=len(ids):
            raise ValueError('Conditions must contain the same unique validation IDs in the same order')
        for row in rows:
            if row['split']!='validation':raise ValueError('This development scorer accepts validation replies only')
            if row['fingerprint']!=state['fingerprint']:raise ValueError('Prediction source fingerprint mismatch')
            if not isinstance(row['raw_response'],str) or not isinstance(row['reference_response'],str) or not row['reference_response'].strip():
                raise ValueError('Every row needs a raw response string and a nonempty reference')
            key=(row['instruction'],row['gold_intent'],row['allowed_context'],row['reference_response'])
            if row['example_id'] in comparable and comparable[row['example_id']]!=key:
                raise ValueError('Condition messages, intents, evidence or references differ')
            comparable[row['example_id']]=key
            demos=row.get('demonstration_ids',[])
            if demos:
                if expected_demos is None:expected_demos=demos
                if demos!=expected_demos:raise ValueError('Few-shot conditions must use the same demonstrations')
        inputs[name]=rows
    if not inputs:raise ValueError('No completed conditions found')
    return state,inputs,hashes


def audit_lengths(tokenizer,rows,limit):
    lengths=[]
    for row in rows:
        pair=[]
        for field in ('raw_response','reference_response'):
            text=row[field].strip() # Same internal strip/prefix-space rule as BERTScore 0.3.13.
            ids=(tokenizer.encode(text,add_special_tokens=True,add_prefix_space=True,truncation=False)
                 if text else tokenizer.build_inputs_with_special_tokens([]))
            if len(ids)>limit:
                raise ValueError(f"{row['example_id']} {field} needs {len(ids)} scorer tokens; limit {limit}. No text was truncated.")
            pair.append(len(ids))
        lengths.append(pair)
    return lengths


def attach_scores(rows,precision,recall,f1,lengths):
    if not (len(rows)==len(precision)==len(recall)==len(f1)==len(lengths)):
        raise ValueError('Scorer output length does not match saved replies')
    output=[]
    for row,p,r,f,tokens in zip(rows,precision,recall,f1,lengths):
        if not row['raw_response'].strip():p=r=f=0.0
        if not all(math.isfinite(float(value)) for value in (p,r,f)):
            raise ValueError('Non-finite BERTScore; do not silently drop this example')
        output.append({'example_id':row['example_id'],'gold_intent':row['gold_intent'],
                       'raw_response':row['raw_response'],'reference_response':row['reference_response'],
                       'bertscore_precision':float(p),'bertscore_recall':float(r),'bertscore_f1':float(f),
                       'candidate_scorer_tokens':tokens[0],'reference_scorer_tokens':tokens[1],
                       'empty_candidate':not row['raw_response'].strip(),
                       'generation_length_limited':row.get('stop_reason')=='length','scorer_truncated':False})
    return output


def aggregate(scores):
    if not scores:raise ValueError('Cannot average zero responses')
    mean=lambda values:math.fsum(values)/len(values)
    groups=defaultdict(list)
    for row in scores:groups[row['gold_intent']].append(row)
    by_intent={label:{'examples':len(rows),'mean_f1':mean([r['bertscore_f1'] for r in rows])}
               for label,rows in sorted(groups.items())}
    return {'examples':len(scores),'mean_precision':mean([r['bertscore_precision'] for r in scores]),
            'mean_recall':mean([r['bertscore_recall'] for r in scores]),
            'mean_f1':mean([r['bertscore_f1'] for r in scores]),
            'intent_macro_f1':mean([r['mean_f1'] for r in by_intent.values()]),
            'empty_candidates':sum(r['empty_candidate'] for r in scores),
            'scorer_truncated_examples':0,'by_intent':by_intent}


def verify_score_alignment(scores,rows):
    if len(scores)!=len(rows):raise ValueError('Saved scores have a different example count')
    for score,row in zip(scores,rows):
        if any(score[field]!=row[field] for field in ('example_id','gold_intent','raw_response','reference_response')):
            raise ValueError('Saved scores do not match this condition\'s original responses')


def ranking(summaries):
    return sorted([{'condition':name,**{k:v for k,v in summary.items() if k!='by_intent'}}
                   for name,summary in summaries.items()],key=lambda r:(-r['intent_macro_f1'],-r['mean_f1'],r['condition']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,default=ROOT/'results/responses/icl_gpu/screen-v1')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--audit-only',action='store_true',help='Verify saved inputs without importing/loading the scorer')
    args=parser.parse_args()
    verify_package()
    suite=args.suite.resolve()
    with (suite/'.suite.lock').open('a') as generation_lock:
        try:fcntl.flock(generation_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('ICL generation is still running; finish it before scoring') from None
        state,inputs,input_hashes=load_inputs(suite)
        print(json.dumps({'event':'bertscore_input_audit','conditions':len(inputs),
                          'pairs':sum(len(r) for r in inputs.values()),'generation_rerun':False,'test_accessed':False}),flush=True)
        if args.audit_only:return
        config=json.loads(CONFIG.read_text())
        packages={p:version(p) for p in ['bert-score','torch','transformers','tokenizers','numpy','pandas','matplotlib','huggingface-hub','safetensors']}
        if packages['bert-score']!=config['package_version']:raise ValueError('Use the pinned BERTScore package version')
        output=args.output_dir.resolve() if args.output_dir else suite/'metrics/bertscore-v1'
        output.mkdir(parents=True,exist_ok=True)
        with (output/'.score.lock').open('a') as score_lock:
            try:fcntl.flock(score_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('This BERTScore job already has a running process') from None
            identity={'config':config,'packages':packages,'source_sha256':sha256(Path(__file__)),
                      'input_predictions_sha256':input_hashes,'generation_fingerprint':state['fingerprint']}
            fingerprint=digest(json.dumps(identity,sort_keys=True))
            old=json.loads((output/'run.json').read_text()) if (output/'run.json').exists() else {}
            if old and old['fingerprint']!=fingerprint:raise ValueError('Scorer/source/input settings changed; use a new --output-dir')
            if old.get('status')=='complete':
                for name,expected in old['outputs_sha256'].items():
                    if sha256(output/name)!=expected:raise ValueError('Completed score output checksum mismatch')
                print((output/'ranking.json').read_text(),flush=True)
                return
            meta={**old,**identity,'fingerprint':fingerprint,'status':'running','bertscore_computed':False,
                  'test_accessed':False,'scope':'saved validation replies; no generation or training',
                  'sessions':old.get('sessions',[])}
            started=time.perf_counter()
            write_json(output/'run.json',meta)
            try:
                import torch
                from bert_score import BERTScorer
                from huggingface_hub import snapshot_download
                if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
                    raise RuntimeError('Expose one NVIDIA GPU for this scoring job')
                torch.set_num_threads(4);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
                torch.backends.cuda.matmul.allow_tf32=False
                torch.backends.cudnn.allow_tf32=False
                print(json.dumps({'event':'loading_bertscore_model','model':config['model_id'],'revision':config['model_revision']}),flush=True)
                snapshot=Path(snapshot_download(repo_id=config['model_id'],revision=config['model_revision'],
                    cache_dir=ROOT/'models/metric-hf',allow_patterns=['config.json','model.safetensors','tokenizer.json',
                    'tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json','added_tokens.json']))
                meta['scorer_files_sha256']={p.name:file_hash(p) for p in snapshot.iterdir() if p.is_file()}
                scorer=BERTScorer(model_type=str(snapshot),num_layers=config['num_layers'],batch_size=config['batch_size'],
                    nthreads=4,lang=config['language'],idf=config['idf'],rescale_with_baseline=config['rescale_with_baseline'],
                    use_fast_tokenizer=config['use_fast_tokenizer'],device='cuda:0')
                scorer._model.float()
                scorer._tokenizer.model_max_length=config['max_scorer_tokens']
                meta.update(bert_score_hash=scorer.hash,scorer_dtype=str(next(scorer._model.parameters()).dtype),
                            gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda)
                p,r,f=scorer.score(['The order is processing.'],['The order is processing.'],batch_size=config['batch_size'])
                if not math.isfinite(float(f[0])) or abs(float(f[0])-1)>1e-4:
                    raise RuntimeError('Identical-sentence BERTScore self-check failed')
                summaries={}
                for name,rows in inputs.items():
                    folder=output/name
                    previous=folder/'summary.json'
                    if previous.exists():
                        saved=json.loads(previous.read_text())
                        if saved['fingerprint']!=fingerprint or sha256(folder/'scores.jsonl')!=saved['scores_sha256']:
                            raise ValueError('Saved condition scores do not match this experiment')
                        scores=[json.loads(line) for line in (folder/'scores.jsonl').read_text().splitlines()]
                    else:
                        lengths=audit_lengths(scorer._tokenizer,rows,config['max_scorer_tokens'])
                        print(json.dumps({'event':'scoring_condition','condition':name,'examples':len(rows)}),flush=True)
                        p,r,f=scorer.score([row['raw_response'] for row in rows],[row['reference_response'] for row in rows],
                                           batch_size=config['batch_size'],verbose=True)
                        scores=attach_scores(rows,p.tolist(),r.tolist(),f.tolist(),lengths)
                        write_jsonl(folder/'scores.jsonl',scores)
                    verify_score_alignment(scores,rows)
                    summary=aggregate(scores)
                    write_json(folder/'summary.json',{'fingerprint':fingerprint,'scores_sha256':sha256(folder/'scores.jsonl'),**summary})
                    summaries[name]=summary
                    print(json.dumps({'event':'condition_scored','condition':name,'mean_f1':summary['mean_f1'],
                                      'intent_macro_f1':summary['intent_macro_f1']}),flush=True)
                ranked=ranking(summaries)
                result={'ranked_by_intent_macro_f1':ranked,'highest_bertscore_condition':ranked[0]['condition'],
                        'highest_primary_qwen15b_condition':next(r['condition'] for r in ranked if r['condition'].startswith('qwen15b/')),
                        'final_answer_quality_selection':None,
                        'interpretation':'Similarity ranking only; review evidence/workflow errors before final selection'}
                write_json(output/'ranking.json',result)
                write_csv(output/'comparison.csv',ranked,list(ranked[0]))
                text=['# Validation BERTScore comparison','',
                      '| Setting | Mean precision | Mean recall | Mean F1 | Mean per-intent F1 |',
                      '|---|---:|---:|---:|---:|']
                for row in ranked:
                    text.append(f"| {row['condition']} | {row['mean_precision']:.6f} | {row['mean_recall']:.6f} | {row['mean_f1']:.6f} | {row['intent_macro_f1']:.6f} |")
                text+=['','Higher scores mean greater reference similarity, not a percentage of correct answers.',
                       f'These results use {len(state["query_ids"])} validation messages per setting. Factual/workflow checks remain separate.']
                (output/'comparison.md').write_text('\n'.join(text)+'\n')
                meta.update(status='complete',bertscore_computed=True,
                    peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(),peak_reserved_gpu_bytes=torch.cuda.max_memory_reserved(),
                    outputs_sha256={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.csv','.md'] and p.name!='run.json'})
                print(json.dumps({'event':'bertscore_complete','output_dir':str(output),**result},indent=2),flush=True)
            except BaseException as exc:
                meta.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
                raise
            finally:
                meta['sessions'].append({'status':meta['status'],'wall_seconds':time.perf_counter()-started,
                                          'ended_at_utc':datetime.now(timezone.utc).isoformat()})
                write_json(output/'run.json',meta)


if __name__=='__main__':main()
