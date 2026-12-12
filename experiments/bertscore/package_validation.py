"""Package the same metric for full validation and its three-system comparison."""
import io
import json
import tarfile
from src.common import ROOT, sha256, write_json


def main():
    paths = sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'experiments/bertscore').glob('*.py'))
    paths += ['experiments/bertscore/config.v1.json', 'experiments/bertscore/requirements.txt',
              'scripts/setup_bertscore.sh', 'scripts/run_bertscore.sh', 'scripts/score_full_validation.sh',
              'tests/test_bertscore.py', 'tests/test_full_validation_scores.py', 'reports/bertscore.md']
    manifest = {'version':'harborlight-validation-scoring-v1',
        'files_sha256':{p:sha256(ROOT / p) for p in paths},
        'required_files_sha256':{p:sha256(ROOT / p) for p in ['src/common.py','requirements-responses.txt']},
        'test_data_included':False, 'model_weights_included':False}
    output = ROOT / 'artifacts/harborlight-validation-scoring-v1.tar.gz'
    with tarfile.open(output,'w:gz') as archive:
        for name in paths:
            archive.add(ROOT / name, arcname=name, recursive=False)
        contents = (json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
        info = tarfile.TarInfo('BERTSCORE_BUNDLE_MANIFEST.json'); info.size = len(contents)
        archive.addfile(info,io.BytesIO(contents))
    summary = {'path':str(output),'sha256':sha256(output),'bytes':output.stat().st_size,'test_data_included':False}
    write_json(output.with_suffix(output.suffix+'.json'),summary)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
