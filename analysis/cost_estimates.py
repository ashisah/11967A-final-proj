"""Report-only cost scenarios from recorded timings; never changes experiment settings."""
import json
from src.common import ROOT, sha256, write_json


def main():
    rate = 1.212
    training_path = ROOT / 'reports/examples/problem3_training_summary.json'
    runs = json.loads(training_path.read_text())['runs']
    training = {r['group']: {'seconds': r['seconds'], 'hours': r['seconds']/3600,
                             'estimated_usd': r['seconds']/3600*rate} for r in runs}
    specialist_seconds = sum(v['seconds'] for k,v in training.items() if k != 'generalist')
    training['all_specialists'] = {'seconds': specialist_seconds, 'hours': specialist_seconds/3600,
                                  'estimated_usd': specialist_seconds/3600*rate}
    generation = {}
    sources = {str(training_path.relative_to(ROOT)): sha256(training_path)}
    for condition in ['guided_shots1', 'generalist', 'tfidf_specialists']:
        path = ROOT/f'results/responses/test_gpu/v1/qwen15b/{condition}/summary.json'
        summary = json.loads(path.read_text())
        seconds = summary['generation_seconds']
        generation[condition] = {'examples': summary['examples'], 'seconds': seconds,
            'seconds_per_reply': seconds/summary['examples'],
            'estimated_usd_for_test_generation': seconds/3600*rate,
            'estimated_usd_per_1000_replies': seconds/summary['examples']*1000/3600*rate}
        sources[str(path.relative_to(ROOT))] = sha256(path)
    write_json(ROOT/'reports/examples/cost_estimates.json', {
        'instance': 'g5.2xlarge', 'region': 'us-east-1', 'currency': 'USD',
        'assumed_hourly_rate': rate,
        'price_status': 'Illustrative published AWS On-Demand rate; not a verified current/account-specific quote.',
        'price_source': 'https://aws.amazon.com/blogs/containers/delivering-video-content-with-fractional-gpus-in-containers-on-amazon-eks/',
        'formula': 'recorded seconds / 3600 * hourly rate',
        'training': training, 'generation': generation,
        'storage': {'provisioned_gib': 100, 'monthly_formula': '100 * regional gp3 USD per GiB-month',
                    'note': 'Provisioned EBS storage is billed while the instance is stopped; shared cost counted once.'},
        'exclusions': ['Idle instance time', 'Unrecorded setup, pilot and diagnostic work',
                       'EBS, snapshots, public IPv4, transfer, taxes and discounts',
                       'Generation-only estimates exclude loading, router, adapter switching and reference scoring'],
        'smaller_host': 'g5.xlarge has the same A10G/24 GB GPU; smaller-host performance and shared-base serving were not benchmarked.',
        'sources_sha256': sources})
    print(json.dumps({'training': training, 'generation': generation}, indent=2))


if __name__ == '__main__':
    main()
