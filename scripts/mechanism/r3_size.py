"""Round-3 review control (post hoc, 2026-11-24): object-size analysis without the diameter-scaled success threshold.
Per object x level: excess change of (a) median error in mm, (b) success at a fixed 10 mm threshold; ON vs OFF, 5 seeds, repeats n1-3 averaged.
Pooled Spearman with sigma/D_o and sigma (65 points), leave-one-object-out range, per-level rho with D_o."""
import numpy as np,json,yaml,glob
from pathlib import Path
from scipy import stats
S=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
info=yaml.safe_load(open(glob.glob(str(S)+'/**/models_info.yml',recursive=True)[0]))
LV={'gauss16':16.0,'gaussclip_kinect':18.798127793391185,'gaussrms_zed2':22.2778125,'gaussrms_phoxi':35.86133333333333,'gaussrms_kinect':68.96144876325089}
probe=np.load(S/'evals/C3_on_s1/clean_n1/perframe.npz');ek=[x for x in probe.keys() if 'err' in x.lower()][0];ok=[x for x in probe.keys() if 'obj' in x.lower()][0]
objs=sorted(set(int(x) for x in probe[ok]))
cache={}
def get(r,t):
  if (r,t) not in cache: z=np.load(S/'evals'/r/t/'perframe.npz');cache[r,t]=(z[ek]*1000,z[ok].astype(int))
  return cache[r,t]
def stat(r,t,o):
  e,ob=get(r,t);x=e[ob==o];return np.median(x),(x<10).mean()*100
rows=[]
for lv,sg in LV.items():
  for o in objs:
    dmed={'on':[],'off':[]};dabs={'on':[],'off':[]}
    for v in ('on','off'):
      for s in range(1,6):
        r=f'C3_{v}_s{s}';a=[stat(r,f'clean_n{n}',o) for n in (1,2,3)];b=[stat(r,f'{lv}_n{n}',o) for n in (1,2,3)]
        dmed[v].append(np.mean([x[0] for x in b])-np.mean([x[0] for x in a]));dabs[v].append(np.mean([x[1] for x in b])-np.mean([x[1] for x in a]))
    Do=info[o]['diameter']
    rows.append(dict(level=lv,sigma=sg,obj=o,D=Do,ratio=sg/Do,E_med_mm=float(np.mean(dmed['on'])-np.mean(dmed['off'])),E_abs10_pp=float(np.mean(dabs['off'])-np.mean(dabs['on'])),
      E_med_sd_on=float(np.std(dmed['on'],ddof=1)),E_med_sd_off=float(np.std(dmed['off'],ddof=1))))
out={'rows':rows,'pooled':{},'loo':{},'per_level':{}}
for k in ('E_med_mm','E_abs10_pp'):
  y=np.array([r[k] for r in rows]);rr=np.array([r['ratio'] for r in rows]);sg=np.array([r['sigma'] for r in rows]);ob=np.array([r['obj'] for r in rows])
  out['pooled'][k]=dict(rho_ratio=float(stats.spearmanr(rr,y).correlation),rho_sigma=float(stats.spearmanr(sg,y).correlation))
  loo=[(stats.spearmanr(rr[ob!=o],y[ob!=o]).correlation,stats.spearmanr(sg[ob!=o],y[ob!=o]).correlation) for o in objs]
  out['loo'][k]=dict(rho_ratio_min=float(min(a for a,b in loo)),rho_ratio_max=float(max(a for a,b in loo)),rho_sigma_min=float(min(b for a,b in loo)),rho_sigma_max=float(max(b for a,b in loo)),ratio_gt_sigma_in=int(sum(a>b for a,b in loo)))
  for lv in LV:
    m=np.array([r['level']==lv for r in rows]);Dv=np.array([r['D'] for r in rows])[m]
    out['per_level'].setdefault(k,{})[lv]=float(stats.spearmanr(Dv,y[m]).correlation)
  bins=[(0,.15),(.15,.2),(.2,.3),(.3,.5)];out.setdefault('bins',{})[k]={f'{a}-{b}':dict(n=int(((rr>=a)&(rr<b)).sum()),mean=float(y[(rr>=a)&(rr<b)].mean())) for a,b in bins}
json.dump(out,open('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122/analysis/r3_size.json','w'),indent=1)
print(json.dumps({k:out[k] for k in ('pooled','loo','per_level','bins')},indent=1))
