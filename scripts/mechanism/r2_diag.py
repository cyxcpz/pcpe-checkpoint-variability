"""Round-2 review controls analysis (post hoc, 2026-11-24)."""
import numpy as np,json,yaml,glob,math
from pathlib import Path
from scipy import stats
M=Path('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122');S=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
info=yaml.safe_load(open(glob.glob(str(S)+'/**/models_info.yml',recursive=True)[0]));D=lambda o:np.array([info[int(k)]['diameter']/1000 for k in o])
runs=[f'C3_{v}_s{s}' for v in ('on','off') for s in range(1,6)];C=['clean_s901','gauss16_s901','gaussrms_phoxi_s901']
def welch(a,b):
  a,b=np.asarray(a),np.asarray(b);va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b);se=math.sqrt(va+vb);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));d=a.mean()-b.mean();q=stats.t.ppf(.975,df)
  return dict(diff=float(d),lo=float(d-q*se),hi=float(d+q*se),p=float(2*stats.t.sf(abs(d/se),df)))
out={'per':{}};Z={}
for r in runs:
  for c in C: Z[r,c]=np.load(M/'out_r2'/r/c/'r2.npz')
for r in runs:
  x={}
  for c in C:
    z=Z[r,c];thr=0.1*D(z['obj'])
    x[c]=dict(S_sel=float((z['e_sel']<thr).mean()*100),S_full=float((z['fe_sel']<thr).mean()*100),S_logit=float((z['e_lsel']<thr).mean()*100),S_logit_full=float((z['fe_lsel']<thr).mean()*100),S_tierand=float((z['e_tsel']<thr).mean()*100),
      agree_full_sampled=float(((z['fe_sel']<thr)==(z['e_sel']<thr)).mean()*100),med_abs_full_minus_sampled_mm=float(np.median(np.abs(z['fe_sel']-z['e_sel']))*1000),
      logit_eq_sel=float((z['lsel']==z['sel']).mean()*100),frac_logit_tie=float((z['lgap']==0).mean()*100),median_logit_max=float(np.median(z['lmax'])),median_ntie=float(np.median(z['ntie'])))
  out['per'][r]=x
# full-model excess loss (seed 901)
ex={}
for c in C[1:]:
  for key in ('S_sel','S_full'):
    dS=lambda v:[out['per'][f'C3_{v}_s{s}'][c][key]-out['per'][f'C3_{v}_s{s}']['clean_s901'][key] for s in range(1,6)]
    ex[f'{c}|{key}']=welch(dS('off'),dS('on'))
out['excess_seed901']=ex
# radius manipulation (model independent; use C3_off_s1 inputs)
z0=Z['C3_off_s1','clean_s901'];rad={}
for c in C[1:]:
  z=Z['C3_off_s1',c];rad[c]=dict(max_ratio_median=float(np.median(z['rmax']/z0['rmax'])),med_ratio_median=float(np.median(z['rmed']/z0['rmed'])),max_ratio_p90=float(np.quantile(z['rmax']/z0['rmax'],.9)),med_ratio_p90=float(np.quantile(z['rmed']/z0['rmed'],.9)),
    centroid_shift_mm_median=float(np.median(np.linalg.norm(z['cent']-z0['cent'],axis=1))*1000))
out['radius']=rad
# candidate set (5-seed mech dumps exist for seed 901 under out/)
cand={}
for r in runs:
  a=np.load(M/'out'/r/'clean_s901/mech.npz');b=np.load(M/'out'/r/'gauss16_s901/mech.npz');thr=0.1*D(a['obj'])
  cand[r]=dict(random_clean=float((a['perr']<thr[:,None]).mean()*100),random_noisy=float((b['perr']<thr[:,None]).mean()*100),
    median_hyp_err_clean_mm=float(np.median(a['perr'])*1000),median_hyp_err_noisy_mm=float(np.median(b['perr'])*1000),
    p10_hyp_err_clean_mm=float(np.median(np.quantile(a['perr'],.1,axis=1))*1000),p10_hyp_err_noisy_mm=float(np.median(np.quantile(b['perr'],.1,axis=1))*1000))
out['candidates']=cand
json.dump(out,open(M/'analysis/r2_diag.json','w'),indent=1)
for r in runs:
  print(r,{c[:8]:{k:round(v,2) for k,v in out['per'][r][c].items()} for c in C[:1]})
for k,v in ex.items(): print('E',k,{a:round(b,2) for a,b in v.items()})
print('radius',rad);
for r,v in cand.items(): print(r,{a:round(b,1) for a,b in v.items()})
