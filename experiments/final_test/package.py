"""Freeze selected systems before copying held-out test bytes into an EC2 package."""
import io
import json
import tarfile
from datetime import datetime, timezone

from experiments.response_validation import run as validation
from src.common import ROOT, sha256, write_json


def main():
    source=json.loads((ROOT/'results/responses/icl_gpu/full-validation-v1/suite.json').read_text())
    train_cfg=json.loads((ROOT/'configs/responses/generalist_lora.v1.json').read_text())
    data_cfg=json.loads((ROOT/'configs/responses/data.v1.json').read_text())
    split=json.loads((ROOT/'data/splits/manifest.json').read_text())
    if source['status']!='complete':raise ValueError('Full validation ICL must be complete')
    specs={}
    for group in ['generalist',*validation.GROUPS]:
        directory=ROOT/('results/responses/generalist/20261209T033945611809Z' if group=='generalist' else 'results/responses/specialists/sequential-v1/'+group)
        item=validation.adapter_spec(directory,group,train_cfg)
        specs[group]={k:v for k,v in item.items() if k!='adapter_dir'}
        specs[group]['run_dir']=str(directory.relative_to(ROOT))
    with tarfile.open(ROOT/'artifacts/harborlight-tfidf-router-v1.tar.gz') as archive:
        name=next(n for n in archive.getnames() if n.endswith('/router_manifest.json'))
        router_bytes=archive.extractfile(name).read()
    import hashlib
    package_files=sorted(str(p.relative_to(ROOT)) for p in (ROOT/'experiments/final_test').glob('*.py'))
    package_files+=['scripts/run_final_test.sh','tests/test_final_test.py']
    required=set(source['source_sha256']) | set(package_files) | {
        'experiments/response_validation/run.py','experiments/bertscore/run.py',
        'src/responses/prepare.py','configs/responses/data.v1.json',data_cfg['policy_file'],data_cfg['contract_file'],
        'data/splits/manifest.json',data_cfg['output_dir']+'/manifest.json',
        'experiments/bertscore/config.v1.json','models/tokenizers/qwen25-15b-989aa798/provenance.json'}
    required.update('configs/responses/'+g+'_lora.v1.json' for g in ['generalist',*validation.GROUPS])
    required.update('models/tokenizers/qwen25-15b-989aa798/'+name for name in json.loads((ROOT/'models/tokenizers/qwen25-15b-989aa798/provenance.json').read_text())['sha256'])
    spec={**split['files']['test'],'package_path':'data/final_test/harborlight-v1/classification_test.jsonl'}
    base=json.loads((ROOT/specs['generalist']['run_dir']/'run.json').read_text())
    lock={'version':'harborlight-final-test-v1','frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'selection_basis':'User selected original 1.5B/guided/12-example ICL, generalist best adapter, and TF-IDF-routed best specialists after validation.',
        'systems':['qwen15b/guided_shots1','qwen15b/generalist','qwen15b/tfidf_specialists'],
        'generation_config':{**source['config'],'test_access':True},'training_config':train_cfg,'data_config':data_cfg,
        'demonstration_ids':source['demonstration_ids']['1'],'adapters':specs,
        'base_weights_sha256':base['base_weights_sha256'],'expected_gpu_packages':base['packages'],
        'router_manifest_sha256':hashlib.sha256(router_bytes).hexdigest(),'test_source':spec,
        'metric_config':json.loads((ROOT/'experiments/bertscore/config.v1.json').read_text()),
        'bootstrap':{'sampling_unit':'original duplicate group','paired':True,'repetitions':2000,'seed':42,'interval':95},
        'human_review':{'status':'pending','checks':['supported facts','policy compliance','appropriate next step','no invented completed action'],
            'proposed_sample':'3 messages per intent, ordered by SHA256(42:human-test:example_id); same messages for all systems; model names hidden'},
        'timing_scope':'Offline grouped generation plus reference scoring; not a production-serving latency benchmark',
        'known_limitations':['one training seed','synthetic policy and template references','human ratings pending','no oracle-specialist condition in this requested final run'],
        'required_files_sha256':{p:sha256(ROOT/p) for p in sorted(required)}}
    lock_path=ROOT/'experiments/final_test/lock.v1.json'
    if lock_path.exists():
        old=json.loads(lock_path.read_text())
        lock['frozen_at_utc']=old['frozen_at_utc']
        if old!=lock:raise ValueError('Final lock already exists with different settings/source; review before changing it')
    write_json(lock_path,lock,frozen=True)
    report='''# Final experiment configuration

Selected after validation and frozen before the final test evaluation.

- ICL: original Qwen/Qwen2.5-1.5B-Instruct; guided prompt; the same twelve fixed training demonstrations.
- Fine-tuning: the saved best generalist and four independent best specialist LoRA adapters. No retraining.
- Routing: unchanged TF-IDF/logistic-regression classifier; original message only; retain wrong routes; no threshold or fallback tuning.
- Inputs: identical full fictional policy and simulated context per test message. Context assignment and reference authoring use the same frozen functions as development. Gold intent is used to author/evaluate targets, never as ordinary generation/router input.
- Decoding: greedy, batch 1, bfloat16/SDPA, 160 new tokens, 8,192-token context, seed 42. ICL alone receives training demonstrations; trained models receive their common training prompt.
- Test: all 1,020 frozen IDs, 691 duplicate groups. Final-only records/output directories; training/validation loaders remain restricted.
- Metrics: the same pinned RoBERTa-large BERTScore configuration; mean and intent-macro F1, precision/recall; reference NLL/PPL; routing errors. Paired 95% differences use 2,000 bootstrap resamples of original duplicate groups, seed 42.
- Human review: still pending; proposed balanced sample of three messages per intent, identical across systems, names hidden. Review supported facts, policy compliance, appropriate next step, and false action claims. No human ratings are claimed.
- Compute: existing single A10G in us-east-1, sequential evaluation. Record active time and GPU memory. Offline grouping by specialist is not a production serving benchmark. Instance price remains unverified; no dollar estimate is invented.
- Scope/limits: the three requested final conditions; no additional oracle run, new training seeds, or model sweep. Synthetic references and one policy limit generalization claims.

The machine-readable lock is `experiments/final_test/lock.v1.json`, SHA256: LOCKHASH.
Do not choose new prompts, adapters, references, or scoring rules from test outcomes.
Run `bash scripts/run_final_test.sh --audit-only`, then `bash scripts/run_final_test.sh` on EC2.
Outputs: `results/responses/test_gpu/v1/`; final scores: `metrics/bertscore-v1/` within it.
'''.replace('LOCKHASH',sha256(lock_path))
    (ROOT/'FINAL_CONFIG.md').write_text(report)
    # The lock is now on disk. Copy held-out bytes without inspecting message contents locally.
    original=ROOT/spec['path']
    if sha256(original)!=spec['sha256']:raise ValueError('Held-out split transfer checksum mismatch')
    files={p:sha256(ROOT/p) for p in package_files+['experiments/final_test/lock.v1.json','FINAL_CONFIG.md']}
    files[spec['package_path']]=spec['sha256']
    manifest={'version':'harborlight-final-test-v1','files_sha256':files,'lock_sha256':sha256(lock_path),
        'test_data_included':True,'model_weights_included':False,'test_rows_inspected_locally':False}
    output=ROOT/'artifacts/harborlight-final-test-v1.tar.gz'
    with tarfile.open(output,'w:gz') as archive:
        for name in files:
            archive.add(original if name==spec['package_path'] else ROOT/name,arcname=name,recursive=False)
        contents=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
        info=tarfile.TarInfo('FINAL_TEST_BUNDLE_MANIFEST.json');info.size=len(contents)
        archive.addfile(info,io.BytesIO(contents))
    result={'path':str(output),'sha256':sha256(output),'bytes':output.stat().st_size,
        'lock_sha256':sha256(lock_path),'systems':3,'examples_per_system':1020,'total_replies':3060,
        'test_rows_inspected_locally':False,'remote_gpu_job_started':False}
    write_json(output.with_suffix(output.suffix+'.json'),result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
