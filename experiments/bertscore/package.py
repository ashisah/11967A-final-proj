"""Prepare the scoring update; excludes model weights and response data."""
import io
import json
import tarfile

from src.common import ROOT,sha256,write_json


def main():
    paths=sorted((ROOT/'experiments/bertscore').glob('*.py'))
    paths += [ROOT/name for name in ['experiments/bertscore/config.v1.json','experiments/bertscore/requirements.txt',
              'scripts/setup_bertscore.sh','scripts/run_bertscore.sh','tests/test_bertscore.py','reports/bertscore.md']]
    manifest={'version':'harborlight-bertscore-v1',
              'files_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in paths},
              'required_files_sha256':{name:sha256(ROOT/name) for name in ['src/common.py','requirements-responses.txt']},
              'test_included':False,'model_weights_included':False,'saved_responses_included':False}
    output=ROOT/'artifacts/harborlight-bertscore-v1.tar.gz'
    output.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(output,'w:gz') as archive:
        for path in paths:archive.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
        contents=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
        info=tarfile.TarInfo('BERTSCORE_BUNDLE_MANIFEST.json');info.size=len(contents)
        archive.addfile(info,io.BytesIO(contents))
    summary={'path':str(output),'sha256':sha256(output),'bytes':output.stat().st_size,'files':len(paths),'test_included':False}
    write_json(output.with_suffix(output.suffix+'.json'),summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
