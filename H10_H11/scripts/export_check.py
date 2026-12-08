from pathlib import Path
import numpy as np,json,hashlib,torch,yaml
P=Path.home()/'pcpe_h10_h11_20261125';O=P/'review_export';O.mkdir(exist_ok=True)
meta=yaml.safe_load((P/'code/datasets/linemod/Linemod_preprocessed/models/models_info.yml').read_text());records=[];invariants=[]
head=('conv1_c.','conv2_c.','conv3_c.','conv4_c.')
for i in range(1,6):
 source=torch.load(P/f'runs/H10_on_s{i}/best.pth',map_location='cpu',weights_only=False)
 for arm in ['control','loww']:
  run=f'H11_{arm}_s{i}';model=torch.load(P/f'runs/{run}/best.pth',map_location='cpu',weights_only=False)
  fixed=all(torch.equal(v,model[k]) for k,v in source.items() if not k.startswith(head));assert fixed
  invariants.append(dict(run=run,frozen_tensors_exactly_equal=fixed))
  for cond in ['clean','gauss16']:
   f=P/f'mechanism/{run}/{cond}/mech.npz';a=np.load(f);N=len(a['obj']);assert N==13407 and a['conf'].dtype==np.float32
   error=a['perr'][np.arange(N),a['sel']];assert np.max(abs(error-a['sel_err']))<2e-5
   threshold=np.array([meta[int(o)]['diameter']/10000 for o in a['obj']])
   out=O/run/cond;out.mkdir(parents=True,exist_ok=True)
   np.savez_compressed(out/'compact.npz',error_m=error,obj=a['obj'],frame=a['frame'],sel=a['sel'],choose_hash=a['choose_hash'],oracle_error=a['perr'].min(1),random_success=(a['perr']<threshold[:,None]).mean(1),sat_fraction=(a['conf']>=.99).mean(1))
   records.append(dict(run=run,condition=cond,source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),candidate_error_array_sha256=hashlib.sha256(a['perr'].tobytes()).hexdigest(),success_pct=float(100*np.mean(error<threshold)),sat_fraction=float((a['conf']>=.99).mean())))
for i in range(1,6):
 for c in ['clean','gauss16']:
  rows=[r for r in records if r['run'] in [f'H11_control_s{i}',f'H11_loww_s{i}'] and r['condition']==c];assert rows[0]['candidate_error_array_sha256']==rows[1]['candidate_error_array_sha256']
frozen=json.load(open(P/'frozen_manifest.json'));assert all(hashlib.sha256((P/k).read_bytes()).hexdigest()==v for k,v in frozen['sha256'].items())
(O/'checks.json').write_text(json.dumps(dict(records=records,invariants=invariants,frozen_manifest_matches=True),indent=2))
print('20 candidate exports; 10 fixed-weight checks passed')
