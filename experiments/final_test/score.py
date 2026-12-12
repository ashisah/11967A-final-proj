"""Pinned BERTScore and paired group-bootstrap differences for final test only."""
import fcntl
import json
import math
import time
from importlib.metadata import version

from experiments.bertscore import run as metric
from experiments.final_test import run
from src.common import ROOT, digest, read_jsonl, sha256, write_csv, write_json, write_jsonl


def load_inputs(output, expected_count=1020):
    state = json.loads((output / 'suite.json').read_text())
    if state['status'] != 'complete' or set(state['conditions']) != set(run.CONDITIONS):
        raise ValueError('Complete all three locked test systems before scoring')
    inputs = {}; paired = None
    for name, summary in state['conditions'].items():
        path = output / name / 'predictions.jsonl'
        if sha256(path) != summary['predictions_sha256']:
            raise ValueError('Test prediction checksum mismatch')
        rows = read_jsonl(path)
        if (len(rows) != expected_count or [r['example_id'] for r in rows] != state['query_ids']
                or len({r['example_id'] for r in rows}) != expected_count):
            raise ValueError('Test example count/order mismatch')
        for row in rows:
            if row['split'] != 'test' or row['fingerprint'] != state['fingerprint']:
                raise ValueError('Only the locked test outputs may enter final scoring')
            if not isinstance(row['raw_response'],str) or not row['reference_response'].strip():
                raise ValueError('Invalid generated/reference text')
        pairs = [(r['example_id'],r['group_id'],r['gold_intent'],r['instruction'],r['allowed_context'],r['reference_response']) for r in rows]
        if paired is not None and pairs != paired:
            raise ValueError('Test systems must share messages, groups, evidence and references')
        paired = pairs; inputs[name] = rows
    return state, inputs


def bootstrap(inputs, scores, repetitions=2000):
    import numpy as np
    names = list(run.CONDITIONS)
    rows = inputs[names[0]]
    groups = sorted({r['group_id'] for r in rows}); labels = sorted({r['gold_intent'] for r in rows})
    gi = {g:i for i,g in enumerate(groups)}; li = {label:i for i,label in enumerate(labels)}
    counts = np.zeros((len(groups),len(labels)))
    sums = {name:np.zeros_like(counts) for name in names}
    for index,row in enumerate(rows):
        g,l = gi[row['group_id']],li[row['gold_intent']]
        counts[g,l] += 1
        for name in names:
            sums[name][g,l] += scores[name][index]['bertscore_f1']
    pairs = [(names[1],names[0]),(names[2],names[0]),(names[2],names[1])]
    samples = {pair:[] for pair in pairs}; rng = np.random.default_rng(42)
    for _ in range(repetitions):
        draw = rng.integers(0,len(groups),len(groups))
        c = counts[draw].sum(axis=0)
        if (c == 0).any():
            raise ValueError('A bootstrap sample lacks an intent; review the frozen interval method')
        estimates = {name:(sums[name][draw].sum()/c.sum(), float((sums[name][draw].sum(axis=0)/c).mean())) for name in names}
        for a,b in pairs:
            samples[(a,b)].append([estimates[a][0]-estimates[b][0], estimates[a][1]-estimates[b][1]])
    result = []
    for (a,b),values in samples.items():
        av,bv = metric.aggregate(scores[a]),metric.aggregate(scores[b])
        interval = np.percentile(values,[2.5,97.5],axis=0)
        result.append({'system_a':a,'system_b':b,'mean_f1_difference':av['mean_f1']-bv['mean_f1'],
            'mean_f1_ci_low':float(interval[0,0]),'mean_f1_ci_high':float(interval[1,0]),
            'intent_macro_f1_difference':av['intent_macro_f1']-bv['intent_macro_f1'],
            'intent_macro_f1_ci_low':float(interval[0,1]),'intent_macro_f1_ci_high':float(interval[1,1])})
    return result


def main():
    lock = run.verify_lock()
    run.verify_runtime(lock)
    output = ROOT / run.OUTPUT
    with (output / '.suite.lock').open('a') as gpu_lock:
        try:
            fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Test generation or scoring is still running') from None
        state, inputs = load_inputs(output)
        if state['lock_sha256'] != sha256(ROOT / run.LOCK):
            raise ValueError('Test generation used a different experiment lock')
        if state['test_responses_sha256'] != sha256(ROOT / run.DATA / 'test.jsonl'):
            raise ValueError('Test reference artifact changed')
        cfg = lock['metric_config']
        packages = {p:version(p) for p in ['bert-score','torch','transformers','tokenizers','numpy','pandas','matplotlib','huggingface-hub','safetensors']}
        if packages['bert-score'] != cfg['package_version']:
            raise ValueError('Use the existing pinned BERTScore environment')
        folder = output / 'metrics/bertscore-v1'
        folder.mkdir(parents=True,exist_ok=True)
        identity = {'lock_sha256':sha256(ROOT / run.LOCK),'generation_fingerprint':state['fingerprint'],
            'predictions_sha256':{name:s['predictions_sha256'] for name,s in state['conditions'].items()},
            'packages':packages,'metric_configuration':cfg,'bootstrap_repetitions':2000,'bootstrap_seed':42}
        fingerprint = digest(json.dumps(identity,sort_keys=True))
        previous = json.loads((folder / 'run.json').read_text()) if (folder / 'run.json').exists() else {}
        if previous and previous['fingerprint'] != fingerprint:
            raise ValueError('Final scoring configuration changed; do not silently replace test results')
        if previous.get('status') == 'complete':
            for name,h in previous['outputs_sha256'].items():
                if sha256(folder / name) != h:raise ValueError('Saved test metrics changed')
            print((folder / 'comparison.md').read_text(),flush=True)
            return
        meta = {**previous, **identity,'fingerprint':fingerprint,'status':'running','scope':'held-out test',
                'test_accessed':True,'sessions':previous.get('sessions',[])}
        write_json(folder / 'run.json',meta)
        started = time.perf_counter()
        try:
            import torch
            from bert_score import BERTScorer
            from huggingface_hub import snapshot_download
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError('Expose one NVIDIA GPU for final scoring')
            torch.set_num_threads(4); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
            torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
            snapshot = snapshot_download(repo_id=cfg['model_id'],revision=cfg['model_revision'],cache_dir=ROOT / 'models/metric-hf',
                allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json','added_tokens.json'])
            scorer = BERTScorer(model_type=snapshot,num_layers=cfg['num_layers'],batch_size=cfg['batch_size'],nthreads=4,
                lang=cfg['language'],idf=cfg['idf'],rescale_with_baseline=cfg['rescale_with_baseline'],
                use_fast_tokenizer=cfg['use_fast_tokenizer'],device='cuda:0')
            scorer._model.float(); scorer._tokenizer.model_max_length=cfg['max_scorer_tokens']
            from pathlib import Path
            meta['scorer_files_sha256']={p.name:metric.file_hash(p) for p in Path(snapshot).iterdir() if p.is_file()}
            meta['bert_score_hash']=scorer.hash
            _,_,check=scorer.score(['The order is processing.'],['The order is processing.'],batch_size=cfg['batch_size'])
            if not math.isfinite(float(check[0])) or abs(float(check[0])-1)>1e-4:
                raise ValueError('BERTScore identical-sentence check failed')
            summaries={}; scored={}; per_intent=[]; per_group=[]
            for name in run.CONDITIONS:
                rows=inputs[name]; dest=folder/name; old=dest/'summary.json'
                if old.exists():
                    saved=json.loads(old.read_text())
                    if saved['fingerprint']!=fingerprint or sha256(dest/'scores.jsonl')!=saved['scores_sha256']:
                        raise ValueError('Saved final scores have changed')
                    values=read_jsonl(dest/'scores.jsonl')
                else:
                    lengths=metric.audit_lengths(scorer._tokenizer,rows,cfg['max_scorer_tokens'])
                    run.icl.emit('test_scoring_condition',condition=name,examples=len(rows))
                    p,r,f=scorer.score([x['raw_response'] for x in rows],[x['reference_response'] for x in rows],batch_size=cfg['batch_size'],verbose=True)
                    values=metric.attach_scores(rows,p.tolist(),r.tolist(),f.tolist(),lengths)
                    write_jsonl(dest/'scores.jsonl',values)
                metric.verify_score_alignment(values,rows)
                scored[name]=values; summaries[name]=metric.aggregate(values)
                write_json(dest/'summary.json',{'fingerprint':fingerprint,'scores_sha256':sha256(dest/'scores.jsonl'),**summaries[name]})
                per_intent += [{'system':name,'intent':label,**v} for label,v in summaries[name]['by_intent'].items()]
                for group in run.adapters.GROUPS:
                    selected=[v for v,row in zip(values,rows) if row['gold_specialist']==group]
                    per_group.append({'system':name,'group':group,'examples':len(selected),
                        'mean_f1':sum(v['bertscore_f1'] for v in selected)/len(selected)})
                run.icl.emit('test_condition_scored',condition=name,**{k:v for k,v in summaries[name].items() if k!='by_intent'})
            ranked=metric.ranking(summaries)
            intervals=bootstrap(inputs,scored)
            write_csv(folder/'comparison.csv',ranked,list(ranked[0]))
            write_csv(folder/'by_intent.csv',per_intent,list(per_intent[0]))
            write_csv(folder/'by_group.csv',per_group,list(per_group[0]))
            write_csv(folder/'paired_differences.csv',intervals,list(intervals[0]))
            write_json(folder/'comparison.json',{'scope':'held-out test','systems':summaries,'paired_differences':intervals,
                'interval_method':'2,000 paired percentile-bootstrap resamples of original duplicate groups; seed 42; 95% intervals',
                'routing_results':state['routing_results'],'test_accessed':True,'human_review':'pending'})
            lines=['# Held-out test BERTScore comparison','','| System | Messages | Mean precision | Mean recall | Mean F1 | Mean per-intent F1 |',
                '|---|---:|---:|---:|---:|---:|']
            for row in ranked:
                lines.append(f"| {row['condition']} | {row['examples']} | {row['mean_precision']:.6f} | {row['mean_recall']:.6f} | {row['mean_f1']:.6f} | {row['intent_macro_f1']:.6f} |")
            lines += ['','All systems use the same 1,020 held-out test messages. F1 is reference similarity, not factual accuracy.',
                'Paired 95% intervals are saved in paired_differences.csv. Human review remains pending.']
            (folder/'comparison.md').write_text('\n'.join(lines)+'\n')
            meta.update(status='complete',bertscore_computed=True,
                peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(),peak_reserved_gpu_bytes=torch.cuda.max_memory_reserved(),
                outputs_sha256={str(p.relative_to(folder)):sha256(p) for p in folder.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.csv','.md'] and p.name!='run.json'})
            print('\n'.join(lines),flush=True)
            run.icl.emit('final_test_scoring_complete',output_dir=str(folder),systems=3,examples_per_system=1020)
        except BaseException as exc:
            meta.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc)); raise
        finally:
            meta['sessions'].append({'status':meta['status'],'wall_seconds':time.perf_counter()-started})
            write_json(folder/'run.json',meta)


if __name__=='__main__':
    main()
