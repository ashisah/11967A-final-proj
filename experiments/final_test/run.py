"""Materialize and evaluate held-out test data after the experiment lock."""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from experiments.response_icl import run as icl
from experiments.response_validation import run as adapters
from src.common import ROOT, digest, read_jsonl, sha256, write_json, write_jsonl
from src.responses.data import load_response_split
from src.responses.grounding import INTENT_GROUP, REFERENCE_VERSION, author_reference, simulate_context
from src.responses.prepare import reference_quality_errors

LOCK = 'experiments/final_test/lock.v1.json'
OUTPUT = 'results/responses/test_gpu/v1'
DATA = 'data/responses/harborlight-grounded-v4-final-test'
CONDITIONS = ('qwen15b/guided_shots1', *adapters.CONDITIONS)


def verify_lock():
    lock = json.loads((ROOT / LOCK).read_text())
    manifest = json.loads((ROOT / 'FINAL_TEST_BUNDLE_MANIFEST.json').read_text())
    for name, expected in {**manifest['files_sha256'], **lock['required_files_sha256']}.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'Final test source/input checksum mismatch: {name}')
    return lock


def verify_runtime(lock):
    changed = {p:(expected,version(p)) for p,expected in lock['expected_gpu_packages'].items() if version(p)!=expected}
    if changed:
        raise ValueError(f'GPU environment differs from the locked training environment: {changed}')


def make_record(row, cfg, policy):
    """Same context/reference authoring as development; no original reply needed."""
    context = simulate_context(row['instruction'], row['group_id'], 'test', cfg, policy)
    variant = int(digest(row['example_id'] + ':reference')[:8], 16) % 3
    response, workflow = author_reference(row['label'], context, policy, variant)
    errors = reference_quality_errors(response, context)
    if errors:
        raise ValueError(f"Test reference checks failed for {row['example_id']}: {errors}")
    return {'example_id':row['example_id'], 'group_id':row['group_id'], 'split':'test',
        'instruction':row['instruction'], 'gold_intent':row['label'], 'gold_specialist':INTENT_GROUP[row['label']],
        'allowed_context':context, 'reference_response':response, 'expected_workflow':workflow,
        'flags':row['flags'], 'flag_codes':row['flag_codes'], 'source_example_ids':row['source_example_ids'],
        'reference_provenance':{'method':'deterministic_human_readable_templates', 'version':REFERENCE_VERSION,
            'variant':variant, 'human_review':'pending'}}


def material(lock):
    path = ROOT / lock['test_source']['package_path']
    if sha256(path) != lock['test_source']['sha256']:
        raise ValueError('Frozen test split changed')
    original = read_jsonl(path)
    if len(original) != 1020 or len({r['example_id'] for r in original}) != 1020:
        raise ValueError('Expected the frozen 1,020 distinct test messages')
    if len({r['group_id'] for r in original}) != lock['test_source']['groups']:
        raise ValueError('Frozen test duplicate-group count changed')
    train, _ = load_response_split('train')
    validation, _ = load_response_split('validation')
    dev_groups = {r['group_id'] for r in train + validation}
    dev_ids = {r['example_id'] for r in train + validation}
    if any(r['group_id'] in dev_groups or r['example_id'] in dev_ids for r in original):
        raise ValueError('Test data overlaps development data')
    policy = json.loads((ROOT / lock['data_config']['policy_file']).read_text())
    rows = sorted([make_record(r, lock['data_config'], policy) for r in original], key=lambda r:r['example_id'])
    lookup = {r['example_id']:r for r in train}
    demos = [lookup[eid] for eid in lock['demonstration_ids']]
    if len(demos) != 12 or len({r['gold_intent'] for r in demos}) != 12:
        raise ValueError('Expected the locked twelve training demonstrations')
    write_jsonl(ROOT / DATA / 'test.jsonl', rows, frozen=True)
    write_json(ROOT / DATA / 'manifest.json', {'lock_sha256':sha256(ROOT / LOCK),
        'test_source_sha256':sha256(path), 'test_responses_sha256':sha256(ROOT / DATA / 'test.jsonl'),
        'rows':len(rows), 'duplicate_groups':len({r['group_id'] for r in rows}),
        'reference_human_review':'pending', 'test_accessed':True}, frozen=True)
    review=[]
    for label in sorted(INTENT_GROUP):
        selected=sorted((r for r in rows if r['gold_intent']==label),key=lambda r:digest('42:human-test:'+r['example_id']))
        review.extend(selected[:3])
    write_jsonl(ROOT / DATA / 'review_samples.jsonl',review,frozen=True)
    return rows, demos, policy


def specs_for(lock):
    cfg = lock['training_config']
    specs = {}
    for group, expected in lock['adapters'].items():
        actual = adapters.adapter_spec(ROOT / expected['run_dir'], group, cfg)
        for field in ('adapter_sha256','adapter_config_sha256','training_run_sha256','base_weights_sha256'):
            if actual[field] != expected[field]:
                raise ValueError(f'Locked adapter changed: {group} {field}')
        specs[group] = actual
    return specs


def prompt_for(row, policy, demos, condition):
    return icl.render_prompt(row, policy, demos, 'guided') if condition == CONDITIONS[0] else adapters.prompt_for(row, policy)


def read_saved(path, row, fingerprint, condition, group, route, prompt):
    saved = json.loads(path.read_text())
    if (saved['fingerprint'] != fingerprint or saved['split'] != 'test'
        or saved['condition'] != condition or saved['adapter_group'] != group or saved['routing'] != route
        or saved['exact_prompt'] != prompt):
        raise ValueError('Saved test reply has incompatible settings')
    if any(saved[k] != row[k] for k in ('example_id','group_id','instruction','allowed_context','reference_response','gold_intent')):
        raise ValueError('Saved test reply differs from its frozen example')
    return saved


def evaluate(lock, specs, rows, demos, policy, routes, output, fingerprint, state):
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expose one bfloat16-capable NVIDIA GPU')
    cfg = lock['training_config']
    gen_cfg = lock['generation_config']
    torch.set_num_threads(4)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    weights = hf_hub_download(cfg['model_id'], 'model.safetensors', revision=cfg['model_revision'], cache_dir=ROOT / 'models/hf')
    if icl.file_hash(weights) != lock['base_weights_sha256']:
        raise ValueError('Locked original model weights changed')
    tokenizer = icl.primary_tokenizer(gen_cfg)
    stages = [(CONDITIONS[0], None, rows), (CONDITIONS[1], 'generalist', rows)]
    stages += [(CONDITIONS[2], g, selected) for g, selected in adapters.tasks(rows, routes) if g != 'generalist']
    for condition, group, selected in stages:
        pending = []
        for row in selected:
            path = output / condition / 'predictions' / (row['example_id'] + '.json')
            route = routes[row['example_id']] if condition == CONDITIONS[2] else None
            prompt = prompt_for(row, policy, demos, condition)
            if path.exists():
                read_saved(path, row, fingerprint, condition, group, route, prompt)
            else:
                pending.append(row)
        icl.emit('test_stage_start', condition=condition, adapter=group, pending=len(pending), total=len(selected))
        if not pending:
            continue
        started = time.perf_counter()
        base = AutoModelForCausalLM.from_pretrained(cfg['model_id'], revision=cfg['model_revision'], cache_dir=ROOT / 'models/hf',
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', use_safetensors=True, trust_remote_code=False)
        model = PeftModel.from_pretrained(base, specs[group]['adapter_dir'], is_trainable=False) if group else base
        if group is None and getattr(model, 'peft_config', None):
            raise ValueError('ICL must use the original model without an adapter')
        model = model.to('cuda:0').eval()
        model.requires_grad_(False); model.config.use_cache = True
        state.setdefault('model_load_seconds', {})[group or 'icl'] = time.perf_counter() - started
        try:
            for number, row in enumerate(pending, 1):
                prompt = prompt_for(row, policy, demos, condition)
                result = icl.generate_one(model, tokenizer, prompt, row, gen_cfg, 'cuda:0')
                record = {**row, **result, 'fingerprint':fingerprint, 'condition':condition,
                    'exact_prompt':prompt, 'demonstration_ids':lock['demonstration_ids'] if group is None else [],
                    'adapter_group':group, 'adapter_sha256':specs[group]['adapter_sha256'] if group else None,
                    'routing':routes[row['example_id']] if condition == CONDITIONS[2] else None,
                    'model_id':cfg['model_id'], 'model_revision':cfg['model_revision'], 'precision':'bfloat16'}
                write_json(output / condition / 'predictions' / (row['example_id'] + '.json'), record)
                icl.emit('test_response_saved', condition=condition, adapter=group, newly_completed=number,
                         pending_at_start=len(pending), example_id=row['example_id'])
        finally:
            del model, base
            torch.cuda.empty_cache()
    for condition in CONDITIONS:
        records = [json.loads((output / condition / 'predictions' / (r['example_id'] + '.json')).read_text()) for r in rows]
        write_jsonl(output / condition / 'predictions.jsonl', records)
        summary = {'status':'complete', **icl.summarize(records),
            'predictions_sha256':sha256(output / condition / 'predictions.jsonl')}
        write_json(output / condition / 'summary.json', summary)
        state.setdefault('conditions', {})[condition] = summary
    state.update(hardware={'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda},
        peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(), peak_reserved_gpu_bytes=torch.cuda.max_memory_reserved())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--router-dir', type=Path, default=Path.home() / 'harborlight-tfidf-router')
    args = parser.parse_args()
    lock = verify_lock()
    verify_runtime(lock)
    specs = specs_for(lock)
    if sha256(args.router_dir / 'router_manifest.json') != lock['router_manifest_sha256']:
        raise ValueError('Test router differs from the selected validation router')
    output = ROOT / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Serialize against both generation and metric jobs on this single GPU.
        for folder in [ROOT / 'results/responses/icl_gpu/full-validation-v1', ROOT / 'results/responses/validation_gpu/v1', output]:
            handle = stack.enter_context((folder / '.suite.lock').open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another evaluation job is active; finish it before the test run') from None
        for folder in ['results/responses/icl_gpu/full-validation-v1','results/responses/validation_gpu/v1']:
            state = json.loads((ROOT / folder / 'suite.json').read_text())
            if state['status'] != 'complete':
                raise ValueError('Finish selected validation generation before test evaluation')
        rows, demos, policy = material(lock)
        tokenizer = icl.primary_tokenizer(lock['generation_config'])
        maximum = 0
        for variant, shots in [('guided',1),('plain',0)]:
            config = {**lock['generation_config'],'variants':[variant],'shots_per_intent':[shots]}
            maximum = max(maximum, icl.preflight(config, rows, {shots:demos if shots else []}, policy, tokenizer))
        icl.emit('final_test_audit', systems=3, examples_per_system=len(rows), total_replies=3*len(rows),
            demonstrations=len(demos), max_prompt_tokens=maximum, lock_sha256=sha256(ROOT / LOCK),
            frozen_settings=True, test_accessed=True, generation_performed=False)
        if args.audit_only:
            return
        stack.enter_context(icl.wait_for_specialists(ROOT / 'results/responses/specialists/sequential-v1'))
        identity = {'lock_sha256':sha256(ROOT / LOCK), 'test_responses_sha256':sha256(ROOT / DATA / 'test.jsonl'),
            'query_ids':[r['example_id'] for r in rows], 'packages':{p:version(p) for p in ('torch','numpy','transformers','peft','tokenizers')}}
        fingerprint = digest(json.dumps(identity,sort_keys=True))
        previous = json.loads((output / 'suite.json').read_text()) if (output / 'suite.json').exists() else {}
        if previous and previous['fingerprint'] != fingerprint:
            raise ValueError('Locked test source/settings/software changed; do not silently rerun')
        if previous.get('status') == 'complete':
            icl.verify_completed(output, previous)
            icl.emit('already_complete', run_dir=str(output)); return
        started = time.perf_counter()
        if previous and (output / 'routes.json').exists():
            if sha256(output / 'routes.json') != previous['routes_sha256']:
                raise ValueError('Saved test routes changed')
            routes = json.loads((output / 'routes.json').read_text())
        else:
            routes = adapters.live_routes(rows, args.router_dir)
            write_json(output / 'routes.json', routes)
        state = {**previous, **identity, 'fingerprint':fingerprint, 'status':'running', 'scope':'held-out test',
            'test_accessed':True, 'bertscore_computed':False, 'routes_sha256':sha256(output / 'routes.json'),
            'sessions':previous.get('sessions',[]),
            'timing_scope':'Offline grouped generation, model loading and reference scoring; not production serving latency'}
        write_json(output / 'suite.json', state)
        try:
            evaluate(lock, specs, rows, demos, policy, routes, output, fingerprint, state)
            state['routing_results'] = {'examples':len(rows),
                'wrong_intents':sum(routes[r['example_id']]['predicted_intent'] != r['gold_intent'] for r in rows),
                'wrong_specialists':sum(routes[r['example_id']]['selected_specialist'] != r['gold_specialist'] for r in rows)}
            state['status'] = 'complete'
        except BaseException as exc:
            state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
            raise
        finally:
            state['sessions'].append({'status':state['status'],'wall_seconds':time.perf_counter()-started,
                'ended_at_utc':datetime.now(timezone.utc).isoformat()})
            write_json(output / 'suite.json', state)
    icl.emit('final_test_generation_complete', run_dir=str(output), systems=3, examples_per_system=1020)


if __name__ == '__main__':
    main()
