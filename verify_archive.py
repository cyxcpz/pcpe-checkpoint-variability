"""CPU-only integrity and success-rate audit; no model execution."""
from pathlib import Path
import json,hashlib,csv,argparse
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
A=Path(__file__).resolve().parent;h=json.loads((A/'results/h4.json').read_text());D=dict(zip(h['objects'],h['diameter_mm']));seen={};records=[];issues=[]
for group,expected in [('perframe_C3',570),('perframe_H7_H9',630),('perframe_LMO',50)]:
 files=sorted((A/group).rglob('perframe.npz'));seen[group]=len(files)
 if len(files)!=expected:issues.append(f'{group}: expected {expected}, got {len(files)}')
 for f in files:
  z=np.load(f);e=z['error_m'];o=z['obj'];threshold=np.array([D[int(i)]/10000 for i in o]);rate=float((e<threshold).mean()*100)
  if not np.isfinite(e).all() or (e<0).any():issues.append(str(f)+' invalid errors')
  sm=json.loads((f.parent/'summary.json').read_text());target=sm.get('success_pct');delta=None if target is None else rate-target
  if delta is not None and abs(delta)>1e-8:issues.append(str(f)+' success mismatch '+str(delta))
  records.append({'group':group,'run':f.parent.parent.name,'tag':f.parent.name,'frames':len(e),'success_pct':rate,'summary_difference':delta})
# Match per-model aggregated H7/H9 values to the original analysis JSON.
R={(r['run'],r['tag']):r['success_pct'] for r in records}
h7=json.loads((A/'results/h7_results.json').read_text());h9=json.loads((A/'results/h9_results.json').read_text());max_diff=0
for key,value in h7['S'].items():
 run,c=key.split('|'); keys=[(run,c+'_n'+str(n)) for n in (1,2,3)]
 if all(k in R for k in keys):max_diff=max(max_diff,abs(np.mean([R[k] for k in keys])-value))
 else:issues.append('missing aggregate '+key)
for arm,runs in h9['S'].items():
 prefix={'co':'H9_co','on':'H7_on','off':'H7_off','con':'H9c_on','coff':'H9c_off'}[arm]
 for i,row in enumerate(runs,1):
  for c,value in row.items():
   keys=[(f'{prefix}_s{i}',c+'_n'+str(n)) for n in (1,2,3)]
   if all(k in R for k in keys):max_diff=max(max_diff,abs(np.mean([R[k] for k in keys])-value))
   else:issues.append('missing aggregate '+str(keys[0]))
if max_diff>1e-8:issues.append('H7/H9 per-model aggregate mismatch')
args.output.mkdir(parents=True,exist_ok=True)
result={'files':seen,'frame_records':sum(r['frames'] for r in records),'max_H7_H9_aggregate_difference_pp':float(max_diff),'issues':issues,'scope':'Reaggregates saved error_m, not raw pose geometry or fresh inference.'}
(args.output/'verification.json').write_text(json.dumps(result,indent=2))
with (args.output/'success_rates.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print(json.dumps(result,indent=2));raise SystemExit(bool(issues))
