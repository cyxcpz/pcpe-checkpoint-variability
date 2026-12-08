import json,hashlib,time
from pathlib import Path
r=Path(__file__).resolve().parent.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((r/'validation/C2_CHECKS.json').read_text())['passed']
assert json.loads((r/'validation/resume.json').read_text())['passed']
files=list((r/'scripts').glob('*.py'))+list((r/'code').rglob('*.py'))+[r/'split.json',r/'input-manifest.json',r/'PROTOCOL.txt',r/'code/datasets/linemod/dataset_config/models_info.yml']
frozen={str(p.relative_to(r)):sha(p) for p in files if p.is_file()}
assert not (r/'source-manifest.json').exists()
(r/'source-manifest.json').write_text(json.dumps(frozen,indent=2))
old=r.with_name('pcpe_sensors_autonomous_20261023')
prov=dict(at=time.strftime('%F %T'),batch='C2',source_manifest_sha256=sha(r/'source-manifest.json'),source_file_count=len(frozen),predecessor='C1',predecessor_manifest_sha256=sha(old/'source-manifest.json'),failure_checkpoint_sha256=sha(old/'diagnostics/diagnostic_off_s3/failure.pth'),failure_report_sha256=sha(old/'diagnostics/diagnostic_off_s3/failure.json'),validation={str(p.relative_to(r)):sha(p) for p in (r/'validation').glob('*.json')},all_ten_models_from_scratch=True,old_successes_not_pooled=True)
(r/'C2_PROVENANCE.json').write_text(json.dumps(prov,indent=2));print(json.dumps(prov))
