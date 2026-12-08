import json,hashlib,concurrent.futures,time
from pathlib import Path
R=Path(__file__).resolve().parent.parent;D=R/'code/datasets/linemod/Linemod_preprocessed'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
assert json.loads((R/'PREFLIGHT.json').read_text())['passed']
assert json.loads((R/'runs/smoke_resume/SMOKE_DONE.json').read_text())['resume_completed']
split=json.loads((R/'split.json').read_text());paths=set()
for rows in split.values():
 for obj,frame in rows:
  for kind in ('rgb','depth','mask'):paths.add(D/f'data/{obj:02d}/{kind}/{frame:04d}.png')
for obj in (1,2,4,5,6,8,9,10,11,12,13,14,15):
 for f in ('gt.yml','train.txt','test.txt'):paths.add(D/f'data/{obj:02d}/{f}')
 paths.add(D/f'models/obj_{obj:02d}.ply')
paths.add(D/'models/models_info.yml')
def entry(p):return str(p.relative_to(D)),dict(bytes=p.stat().st_size,sha256=sha(p))
with concurrent.futures.ThreadPoolExecutor(4) as ex:manifest=dict(ex.map(entry,sorted(paths)))
(R/'input-manifest.json').write_text(json.dumps(manifest,indent=1));print('input assets frozen',len(manifest),flush=True)
files=list((R/'scripts').glob('*.py'))+list((R/'code').rglob('*.py'))+[R/'split.json',R/'input-manifest.json',R/'code/datasets/linemod/dataset_config/models_info.yml']
frozen={str(p.relative_to(R)):sha(p) for p in files if p.is_file()}
(R/'source-manifest.json').write_text(json.dumps(frozen,indent=2));print('source files frozen',len(frozen),flush=True)
