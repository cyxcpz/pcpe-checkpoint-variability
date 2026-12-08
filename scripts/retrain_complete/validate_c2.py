import json,hashlib,sys,py_compile
from pathlib import Path
r=Path(__file__).resolve().parent.parent;old=r.with_name('pcpe_sensors_autonomous_20261023')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
changed=[]
for name,h in json.loads((old/'source-manifest.json').read_text()).items():
 assert sha(old/name)==h,('C1 source changed',name)
 if sha(r/name)!=h:changed.append(name)
assert set(changed)=={'scripts/train.py','scripts/experiment_queue.py','scripts/analyze.py','code/lib/pspnet.py'},changed
for name in ('split.json','input-manifest.json'):assert sha(r/name)==sha(old/name)
assert (r/'code/datasets/linemod/Linemod_preprocessed').resolve()==(old/'code/datasets/linemod/Linemod_preprocessed').resolve()
for p in (r/'scripts').glob('*.py'):py_compile.compile(str(p),doraise=True)
sys.path.insert(0,str(r/'scripts'))
from experiment_queue import matrix
jobs=matrix();ids={x['id'] for x in jobs};assert len(jobs)==len(ids)==580
assert sum(j['kind']=='train' for j in jobs)==10
assert all(set(j['deps'])<=ids for j in jobs)
for j in jobs:assert 'C1_' not in j['id'] and str(r) in j['cmd']
for name in ('pilot_off_s3','pilot_on_s3'):
 p=r/'runs'/name;done=json.loads((p/'TRAIN_DONE.json').read_text());assert done['epochs']==2
 h=[json.loads(x) for x in (p/'history.jsonl').read_text().splitlines()];assert [x['epoch'] for x in h]==[0,1]
 assert all(x['projection_max_change']>0 and x['updates']>0 and x['updates']+x['skipped_updates']==1008 for x in h)
 assert (r/(name+'.exit')).read_text().strip()=='0'
assert all(not x['first_nonfinite'] and not x['nonfinite_gradients'] for x in json.loads((r/'validation/failure_replay.json').read_text()))
report=dict(passed=True,changed_source=changed,split_sha256=sha(r/'split.json'),input_manifest_sha256=sha(r/'input-manifest.json'),queue_count=580,training_count=10,evaluation_count=570,original_failure_repaired=True,pilot_epochs={'off':2,'on':2},old_failures_preserved=True)
(r/'validation/C2_CHECKS.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
