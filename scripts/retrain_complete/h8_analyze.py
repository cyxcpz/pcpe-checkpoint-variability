"""H8 replication analysis on ws7000 (frozen predictions P8a-P8d in H8_PROTOCOL). Output: h8/h8_results.json"""
import json,glob,itertools
from pathlib import Path
import numpy as np
from scipy import stats
R=Path.home()/'pcpe_retrain';out={}
import yaml
_inf=yaml.safe_load(open(next(R.glob('**/models_info.yml'))))
DIA=lambda o:np.array([_inf[int(k)]['diameter']/1000 for k in o])
runs=sorted(p.name for p in (R/'h8').glob('H7_*'))
for run in runs:
  A=np.load(R/f'h8/{run}/clean_s901/mech.npz');B=np.load(R/f'h8/{run}/gauss16_s901/mech.npz')
  sa=json.load(open(R/f'h8/{run}/clean_s901/summary.json'));sb=json.load(open(R/f'h8/{run}/gauss16_s901/summary.json'))
  pe0=A['perr'].astype(float);pe1=B['perr'].astype(float);k0=A['sel'].astype(int);k1=B['sel'].astype(int);i=np.arange(len(k0))
  e0=A['sel_err'];e1=B['sel_err']
  drift=pe1[i,k0]-pe0[i,k0];sw=pe1[i,k1]-pe1[i,k0]
  cf=A['conf'].astype(float);p=cf/np.clip(cf.sum(1,keepdims=True),1e-12,None);H=-(p*np.log(np.clip(p,1e-12,None))).sum(1)/np.log(cf.shape[1])
  rank=(pe0<pe0[i,k0][:,None]).mean(1)*100
  out[run]=dict(variant=run.split('_')[1],clean_S=sa['success_pct'],dS=sb['success_pct']-sa['success_pct'],dmean_mm=float((e1-e0).mean()*1000),
    drift_mm=float(drift.mean()*1000),switch_mm=float(sw.mean()*1000),switch_rate=float((k0!=k1).mean()*100),
    H_median=float(np.median(H)),saturated=bool(np.median(H)>=0.999),sel_rank_median=float(np.median(rank)),
    hyp_iqr_mm=float(np.median(np.percentile(pe0,75,1)-np.percentile(pe0,25,1))*1000))
  # post-hoc descriptors added after pre-submission review round 0 (2026-11-23); NOT part of P8a-P8d
  thr=0.1*DIA(A['obj']);s1=pe1<thr[:,None]
  out[run]['posthoc']=dict(conf_median=float(np.median(cf)),frac_conf_ge_0p99=float((cf>=0.99).mean()),
    frac_hyp_lt_w=float((pe0<0.015).mean()),S_noisy_argmax=float(s1[i,k1].mean()*100),S_noisy_retained_clean_index=float(s1[i,k0].mean()*100),
    S_noisy_random=float(s1.mean()*100),S_noisy_oracle=float(s1.any(1).mean()*100))
def perm_spearman(x,y,alt='less',n=20000,seed=0):
  r=stats.spearmanr(x,y).correlation;g=np.random.default_rng(seed);y=np.asarray(y)
  null=np.array([stats.spearmanr(x,g.permutation(y)).correlation for _ in range(n)])
  return float(r),float(((null<=r).sum()+1)/(n+1)) if alt=='less' else float(((np.abs(null)>=abs(r)).sum()+1)/(n+1))
res={'per_run':out}
for name,sel in (('P8a_primary_on_off',lambda v:v in('on','off')),('P8a_all20',lambda v:True)):
  rr=[r for r in out.values() if sel(r['variant'])];r,pp=perm_spearman([x['clean_S'] for x in rr],[x['dS'] for x in rr])
  res[name]=dict(n=len(rr),rho=r,p_one_sided=pp)
sat=[r['dS'] for r in out.values() if r['saturated']];uns=[r['dS'] for r in out.values() if not r['saturated']]
res['P8b']=dict(n_sat=len(sat),n_unsat=len(uns),testable=len(uns)>=2,
  p_one_sided=float(stats.mannwhitneyu(uns,sat,alternative='greater').pvalue) if len(uns)>=2 and sat else None,
  dS_unsat=uns,dS_sat=sat)
hi=[r for r in out.values() if r['switch_rate']>30];lo=[r for r in out.values() if r['switch_rate']<10]
res['P8c']=dict(n_high=len(hi),high_all_switch_negative=all(r['switch_mm']<0 for r in hi) if hi else None,
  n_low=len(lo),low_all_small_switch_pos_drift=all(abs(r['switch_mm'])<0.1 and r['drift_mm']>0 for r in lo) if lo else None)
res['P8d']=dict(sat_ranks=[r['sel_rank_median'] for r in out.values() if r['saturated']],unsat_ranks=[r['sel_rank_median'] for r in out.values() if not r['saturated']],
  sat_all_40_60=all(40<=r['sel_rank_median']<=60 for r in out.values() if r['saturated']),unsat_all_lt5=all(r['sel_rank_median']<5 for r in out.values() if not r['saturated']))
(R/'h8/h8_results.json').write_text(json.dumps(res,indent=1))
for k,v in out.items(): print(k,{a:(round(b,2) if isinstance(b,float) else b) for a,b in v.items()})
print({k:v for k,v in res.items() if k!='per_run'})
