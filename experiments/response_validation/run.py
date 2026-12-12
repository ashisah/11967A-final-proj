"""Generate full validation replies sequentially; never train or access test data."""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from experiments.response_icl import run as icl
from src.common import ROOT, digest, sha256, write_json, write_jsonl
from src.responses.data import load_response_split, read_config
from src.responses.prompting import messages_for

GROUPS = ('orders', 'delivery', 'refunds', 'escalation')
CONDITIONS = ('qwen15b/generalist', 'qwen15b/tfidf_specialists')


def verify_package():
    path = ROOT / 'RESPONSE_VALIDATION_BUNDLE_MANIFEST.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        for name, expected in {**manifest['files_sha256'], **manifest['required_files_sha256']}.items():
            if sha256(ROOT / name) != expected:
                raise ValueError(f'Validation package checksum mismatch: {name}')


def adapter_spec(path, group, expected):
    meta = json.loads((path / 'run.json').read_text())
    cfg = meta['configuration']
    if meta['status'] != 'complete' or cfg['partition'] != group:
        raise ValueError(f'Training is not complete for {group}: {path}')
    for key in ('model_id', 'model_revision', 'tokenizer_revision'):
        if cfg[key] != expected[key]:
            raise ValueError(f'Backbone/tokenizer mismatch for {group}')
    weights = 'best_adapter/adapter_model.safetensors'
    if sha256(path / weights) != meta['outputs_sha256'][weights]:
        raise ValueError(f'Best adapter checksum mismatch for {group}')
    config = json.loads((path / 'best_adapter/adapter_config.json').read_text())
    if config['base_model_name_or_path'] != cfg['model_id']:
        raise ValueError('Adapter targets a different base model')
    return {'run_dir': str(path), 'adapter_dir': str(path / 'best_adapter'),
            'adapter_sha256': sha256(path / weights), 'adapter_config_sha256': sha256(path / 'best_adapter/adapter_config.json'),
            'training_run_sha256': sha256(path / 'run.json'), 'base_weights_sha256': meta['base_weights_sha256']}


def live_routes(rows, directory):
    python = directory / '.venv/bin/python'
    script = directory / 'router.py'
    check = subprocess.run([str(python), str(script), '--self-check'], capture_output=True, text=True, check=True)
    icl.emit('router_self_check', **json.loads(check.stdout))
    routes = {}
    process = subprocess.Popen([str(python), str(script), '--serve'], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, bufsize=1)
    try:
        for row in rows:
            # Gold labels, policy, evidence and reference are deliberately excluded.
            process.stdin.write(json.dumps({'example_id': row['example_id'], 'instruction': row['instruction']}) + '\n')
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError('Router process exited before returning all routes')
            route = json.loads(line)
            if 'error' in route or route.get('example_id') != row['example_id'] or route.get('selected_specialist') not in GROUPS:
                raise ValueError(f'Invalid router result: {route}')
            routes[row['example_id']] = route
        process.stdin.close()
        if process.wait(timeout=30) != 0:
            raise RuntimeError('Router process failed')
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=30)
        process.stdout.close()
    return routes


def prompt_for(row, policy):
    return ''.join(f"<|im_start|>{r['role']}\n{r['content']}<|im_end|>\n" for r in messages_for(row, policy)) + '<|im_start|>assistant\n'


def tasks(rows, routes):
    # Grouping avoids reloading an adapter per message. Retain wrong routes exactly as predicted.
    return [('generalist', rows)] + [(g, [r for r in rows if routes[r['example_id']]['selected_specialist'] == g]) for g in GROUPS]


def verify_saved(record, row, fingerprint, group, route):
    if record['fingerprint'] != fingerprint or record['adapter_group'] != group:
        raise ValueError('Saved reply has incompatible settings/adapter')
    for field in ('example_id', 'instruction', 'allowed_context', 'reference_response'):
        if record[field] != row[field]:
            raise ValueError('Saved reply does not match this validation example')
    if record.get('routing') != route:
        raise ValueError('Saved reply used a different route')


def generate(rows, routes, specs, cfg, policy, output, fingerprint, state):
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expose one bfloat16-capable NVIDIA GPU')
    torch.set_num_threads(4)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    weight_path = hf_hub_download(cfg['model_id'], 'model.safetensors', revision=cfg['model_revision'], cache_dir=ROOT / 'models/hf')
    base_hash = icl.file_hash(weight_path)
    if any(spec['base_weights_sha256'] != base_hash for spec in specs.values()):
        raise ValueError('Original backbone hash differs from training')
    tokenizer = icl.primary_tokenizer(state['generation_config'])
    for group, selected in tasks(rows, routes):
        condition = CONDITIONS[0] if group == 'generalist' else CONDITIONS[1]
        folder = output / condition
        pending = []
        for row in selected:
            path = folder / 'predictions' / (row['example_id'] + '.json')
            route = None if group == 'generalist' else routes[row['example_id']]
            if path.exists():
                verify_saved(json.loads(path.read_text()), row, fingerprint, group, route)
            else:
                pending.append(row)
        icl.emit('adapter_validation_start', adapter=group, pending=len(pending), total=len(selected))
        if not pending:
            continue
        started = time.perf_counter()
        base = AutoModelForCausalLM.from_pretrained(cfg['model_id'], revision=cfg['model_revision'],
            cache_dir=ROOT / 'models/hf', torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            trust_remote_code=False, use_safetensors=True)
        model = PeftModel.from_pretrained(base, specs[group]['adapter_dir'], is_trainable=False).to('cuda:0').eval()
        model.requires_grad_(False)
        model.config.use_cache = True
        state.setdefault('adapter_load_seconds', {})[group] = time.perf_counter() - started
        try:
            for number, row in enumerate(pending, 1):
                prompt = prompt_for(row, policy)
                result = icl.generate_one(model, tokenizer, prompt, row, state['generation_config'], 'cuda:0')
                record = {**{k: row[k] for k in ('example_id', 'instruction', 'allowed_context', 'reference_response', 'gold_intent', 'gold_specialist')},
                    'split': 'validation', 'fingerprint': fingerprint, 'exact_prompt': prompt,
                    'demonstration_ids': [], 'adapter_group': group, 'adapter_sha256': specs[group]['adapter_sha256'],
                    'model_id': cfg['model_id'], 'model_revision': cfg['model_revision'], 'precision': 'bfloat16',
                    'routing': None if group == 'generalist' else routes[row['example_id']], **result}
                write_json(folder / 'predictions' / (row['example_id'] + '.json'), record)
                icl.emit('response_saved', condition=condition, adapter=group, newly_completed=number,
                         pending_at_start=len(pending), example_id=row['example_id'])
        finally:
            del model, base
            torch.cuda.empty_cache()
    for condition in CONDITIONS:
        records = [json.loads((output / condition / 'predictions' / (r['example_id'] + '.json')).read_text()) for r in rows]
        write_jsonl(output / condition / 'predictions.jsonl', records)
        summary = {'status': 'complete', **icl.summarize(records),
                   'predictions_sha256': sha256(output / condition / 'predictions.jsonl')}
        write_json(output / condition / 'summary.json', summary)
        state.setdefault('conditions', {})[condition] = summary
    state['hardware'] = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'cuda': torch.version.cuda}
    state['peak_allocated_gpu_bytes'] = torch.cuda.max_memory_allocated()
    state['peak_reserved_gpu_bytes'] = torch.cuda.max_memory_reserved()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--router-dir', type=Path, default=Path.home() / 'harborlight-tfidf-router')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/responses/validation_gpu/v1')
    args = parser.parse_args()
    verify_package()
    cfg = read_config('configs/responses/generalist_lora.v1.json')
    data_cfg = read_config()
    rows, _ = load_response_split('validation', data_cfg)
    rows = sorted(rows, key=lambda r: r['example_id'])
    if len(rows) != 1019:
        raise ValueError('Expected all 1,019 validation messages')
    policy = json.loads((ROOT / data_cfg['policy_file']).read_text())
    specs = {'generalist': adapter_spec(ROOT / 'results/responses/generalist/20261209T033945611809Z', 'generalist', cfg)}
    specs.update({g: adapter_spec(ROOT / 'results/responses/specialists/sequential-v1' / g, g, cfg) for g in GROUPS})
    router = args.router_dir.resolve()
    output = args.run_dir.resolve()
    icl_path = ROOT / 'results/responses/icl_gpu/full-validation-v1'
    with (icl_path / '.suite.lock').open('a') as gpu_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('ICL is still running; finish it before adapter validation') from None
        icl_state = json.loads((icl_path / 'suite.json').read_text())
        if icl_state['status'] != 'complete' or icl_state['query_ids'] != [r['example_id'] for r in rows]:
            raise ValueError('Finish ICL on the same 1,019 validation IDs first')
        icl.verify_completed(icl_path, icl_state)
        generation_cfg = {**icl_state['config'], 'variants': ['plain'], 'shots_per_intent': [0]}
        maximum = icl.preflight(generation_cfg, rows, {0: []}, policy, icl.primary_tokenizer(generation_cfg))
        if args.audit_only:
            routes = live_routes(rows, router)
            icl.emit('adapter_validation_audit', systems=2, examples_per_system=len(rows), total_replies=2*len(rows),
                route_counts={g: sum(r['selected_specialist'] == g for r in routes.values()) for g in GROUPS},
                wrong_specialist_routes=sum(routes[r['example_id']]['selected_specialist'] != r['gold_specialist'] for r in rows),
                max_prompt_tokens=maximum, test_accessed=False)
            return
        output.mkdir(parents=True, exist_ok=True)
        with (output / '.suite.lock').open('a') as lock, icl.wait_for_specialists(ROOT / 'results/responses/specialists/sequential-v1'):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Adapter validation already running') from None
            identity = {'adapters': specs, 'generation_config': generation_cfg,
                'query_ids': [r['example_id'] for r in rows], 'source_icl_fingerprint': icl_state['fingerprint'],
                'dataset_manifest_sha256': sha256(ROOT / data_cfg['output_dir'] / 'manifest.json'),
                'router_manifest_sha256': sha256(router / 'router_manifest.json'),
                'source_sha256': {str(Path(__file__).relative_to(ROOT)): sha256(Path(__file__)),
                                  **{p: sha256(ROOT / p) for p in icl_state['source_sha256']}},
                'packages': {p: version(p) for p in ('torch', 'numpy', 'transformers', 'peft', 'tokenizers')}}
            fingerprint = digest(json.dumps(identity, sort_keys=True))
            previous = json.loads((output / 'suite.json').read_text()) if (output / 'suite.json').exists() else {}
            if previous and previous['fingerprint'] != fingerprint:
                raise ValueError('Changed source/data/adapters/software; use a new --run-dir')
            if previous.get('status') == 'complete':
                icl.verify_completed(output, previous)
                icl.emit('already_complete', run_dir=str(output)); return
            if previous and (output / 'routes.json').exists():
                if sha256(output / 'routes.json') != previous['routes_sha256']:
                    raise ValueError('Saved routes changed')
                routes = json.loads((output / 'routes.json').read_text())
            else:
                routes = live_routes(rows, router)
                write_json(output / 'routes.json', routes)
            state = {**previous, **identity, 'fingerprint': fingerprint, 'status': 'running', 'test_accessed': False,
                'routes_sha256': sha256(output / 'routes.json'), 'bertscore_computed': False,
                'timing_scope': 'Offline evaluation grouped by predicted adapter; not per-request switching/serving latency',
                'sessions': previous.get('sessions', [])}
            write_json(output / 'suite.json', state)
            started = time.perf_counter()
            try:
                generate(rows, routes, specs, cfg, policy, output, fingerprint, state)
                state['status'] = 'complete'
            except BaseException as exc:
                state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
                raise
            finally:
                state['sessions'].append({'wall_seconds': time.perf_counter() - started,
                    'ended_at_utc': datetime.now(timezone.utc).isoformat(), 'status': state['status']})
                write_json(output / 'suite.json', state)
    icl.emit('adapter_validation_complete', run_dir=str(output), systems=2, examples_per_system=len(rows))


if __name__ == '__main__':
    main()
