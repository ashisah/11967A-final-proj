"""Score the three chosen systems on the same full-validation examples."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiments.bertscore import run
from src.common import ROOT, sha256, write_csv, write_json

SUITES = ('results/responses/icl_gpu/full-validation-v1', 'results/responses/validation_gpu/v1')
EXPECTED = {'qwen15b/guided_shots1', 'qwen15b/generalist', 'qwen15b/tfidf_specialists'}


def audit(suites, expected_count=1019):
    all_inputs = {}
    identities = None
    for suite in suites:
        _, inputs, _ = run.load_inputs(suite)
        if set(all_inputs) & set(inputs):
            raise ValueError('Duplicate system in comparison')
        for name, rows in inputs.items():
            current = [(r['example_id'], r['instruction'], r['gold_intent'], r['allowed_context'], r['reference_response']) for r in rows]
            if len(current) != expected_count:
                raise ValueError(f'{name} must have {expected_count} validation replies')
            if identities is not None and current != identities:
                raise ValueError('Systems must use identical validation messages, evidence, references and order')
            identities = current
            all_inputs[name] = rows
    if set(all_inputs) != EXPECTED:
        raise ValueError(f'Expected exactly these three systems: {sorted(EXPECTED)}')
    return all_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    run.verify_package()
    suites = [ROOT / p for p in SUITES]
    inputs = audit(suites)
    print(json.dumps({'event':'full_validation_scoring_audit', 'systems':len(inputs),
        'examples_per_system':1019, 'total_replies':3057, 'matching_ids_evidence_and_references':True,
        'generation_rerun':False, 'test_accessed':False}), flush=True)
    if args.audit_only:
        return
    for suite in suites:
        subprocess.run([sys.executable, '-u', '-m', 'experiments.bertscore.run', '--suite', str(suite)], cwd=ROOT, check=True)
    summaries = {}
    scorer_identity = None
    provenance = {}
    per_intent = []
    for suite in suites:
        metric_dir = suite / 'metrics/bertscore-v1'
        meta = json.loads((metric_dir / 'run.json').read_text())
        if meta['status'] != 'complete':
            raise ValueError('A scoring run is incomplete')
        identity = (meta['config'], meta['packages'], meta['scorer_files_sha256'])
        if scorer_identity is not None and identity != scorer_identity:
            raise ValueError('All systems must use identical BERTScore settings, software and model files')
        scorer_identity = identity
        for name, expected in meta['outputs_sha256'].items():
            if sha256(metric_dir / name) != expected:
                raise ValueError('Scoring output checksum mismatch')
        state, source_inputs, _ = run.load_inputs(suite)
        provenance[str(suite.relative_to(ROOT))] = {'generation_fingerprint':state['fingerprint'],
            'scoring_fingerprint':meta['fingerprint'], 'scoring_metadata_sha256':sha256(metric_dir / 'run.json')}
        for name, rows in source_inputs.items():
            scores = [json.loads(line) for line in (metric_dir / name / 'scores.jsonl').read_text().splitlines()]
            run.verify_score_alignment(scores, rows)
            summaries[name] = run.aggregate(scores)
            per_intent += [{'system':name, 'intent':label, **values} for label, values in summaries[name]['by_intent'].items()]
    ranked = run.ranking(summaries)
    output = ROOT / 'results/responses/validation_comparison/v1'
    write_json(output / 'comparison.json', {'scope':'full validation', 'examples_per_system':1019,
        'systems':summaries, 'metric_configuration':scorer_identity[0], 'provenance':provenance,
        'test_accessed':False, 'interpretation':'Reference similarity; factual/workflow and human review remain separate'})
    write_csv(output / 'comparison.csv', ranked, list(ranked[0]))
    write_csv(output / 'by_intent.csv', per_intent, list(per_intent[0]))
    lines = ['# Full-validation BERTScore comparison', '',
        '| System | Messages | Mean precision | Mean recall | Mean F1 | Mean per-intent F1 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in ranked:
        lines.append(f"| {row['condition']} | {row['examples']} | {row['mean_precision']:.6f} | {row['mean_recall']:.6f} | {row['mean_f1']:.6f} | {row['intent_macro_f1']:.6f} |")
    lines += ['', 'All three systems use the same 1,019 validation messages and references.',
        'Mean per-intent F1 weights the twelve intents equally. F1 is not factual accuracy.']
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    print(json.dumps({'event':'validation_scoring_complete', 'output_dir':str(output), 'systems':3,
                      'examples_per_system':1019, 'total_replies':3057}), flush=True)


if __name__ == '__main__':
    main()
