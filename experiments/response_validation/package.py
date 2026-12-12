"""Bundle the validation runner and the unchanged, already-fitted TF-IDF router."""
import io
import json
import tarfile

from src.common import ROOT, sha256, write_json


def main():
    paths = sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'experiments/response_validation').glob('*.py'))
    paths += ['scripts/run_response_validation.sh', 'scripts/setup_validation_router.sh',
              'tests/test_response_validation.py', 'artifacts/harborlight-tfidf-router-v1.tar.gz']
    source = json.loads((ROOT / 'results/responses/icl_gpu/screen-v1/suite.json').read_text())
    required = {name: sha256(ROOT / name) for name in source['source_sha256']}
    manifest = {'version': 'harborlight-response-validation-v1',
                'files_sha256': {name: sha256(ROOT / name) for name in paths},
                'required_files_sha256': required, 'test_data_included': False, 'model_weights_included': False}
    output = ROOT / 'artifacts/harborlight-response-validation-v1.tar.gz'
    with tarfile.open(output, 'w:gz') as archive:
        for name in paths:
            archive.add(ROOT / name, arcname=name, recursive=False)
        contents = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
        info = tarfile.TarInfo('RESPONSE_VALIDATION_BUNDLE_MANIFEST.json')
        info.size = len(contents)
        archive.addfile(info, io.BytesIO(contents))
    result = {'path': str(output), 'sha256': sha256(output), 'bytes': output.stat().st_size,
              'test_data_included': False, 'model_weights_included': False}
    write_json(output.with_suffix(output.suffix + '.json'), result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
