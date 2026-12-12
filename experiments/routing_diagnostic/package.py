"""Package a separate post-test diagnostic without changing the final test lock."""
import io
import json
import tarfile
from src.common import ROOT,sha256,write_json


def main():
    paths=sorted(str(p.relative_to(ROOT)) for p in (ROOT/'experiments/routing_diagnostic').glob('*.py'))
    paths+=['scripts/run_routing_diagnostic.sh','tests/test_routing_diagnostic.py']
    lock=json.loads((ROOT/'experiments/final_test/lock.v1.json').read_text())
    required={**lock['required_files_sha256'],'experiments/final_test/lock.v1.json':sha256(ROOT/'experiments/final_test/lock.v1.json')}
    for name,h in required.items():
        if sha256(ROOT/name)!=h:raise ValueError(f'Frozen dependency changed: {name}')
    if set(paths)&set(required):raise ValueError('Diagnostic must not replace frozen files')
    manifest={'version':'harborlight-routing-diagnostic-v1','files_sha256':{p:sha256(ROOT/p) for p in paths},
        'required_files_sha256':required,'original_results_modified':False,'test_data_included':False,'model_weights_included':False}
    output=ROOT/'artifacts/harborlight-routing-diagnostic-v1.tar.gz'
    with tarfile.open(output,'w:gz') as archive:
        for name in paths:archive.add(ROOT/name,arcname=name,recursive=False)
        contents=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
        info=tarfile.TarInfo('ROUTING_DIAGNOSTIC_BUNDLE_MANIFEST.json');info.size=len(contents)
        archive.addfile(info,io.BytesIO(contents))
    summary={'path':str(output),'sha256':sha256(output),'bytes':output.stat().st_size,'original_results_modified':False}
    write_json(output.with_suffix(output.suffix+'.json'),summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
