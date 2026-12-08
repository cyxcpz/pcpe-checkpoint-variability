"""Variance decomposition, power/MDE, and single-run comparison reliability from stored C3 per-frame errors.
Pre-specified (2026-11-22): statistical unit for component effects = training run (5 per variant).
Primary metric: frame-weighted ADD(-S) success (<0.1 d) and mean error (mm); robustness = condition minus clean, paired by inference seed (n1..n3)."""
import json,glob,yaml,itertools
from pathlib import Path
import numpy as np
from scipy import stats
SRC=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025');OUT=Path('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122/analysis');OUT.mkdir(exist_ok=True)
info=yaml.safe_load((SRC/'code/datasets/linemod/Linemod_preprocessed/models/models_info.yml').read_text())
runs=[f'C3_{v}_s{s}' for v in ('on','off') for s in range(1,6)]
conds=sorted({p.name.rsplit('_n',1)[0] for p in (SRC/'evals/C3_on_s1').iterdir() if p.is_dir()})
E={};obj=None
for r in runs:
  for c in conds:
    for n in (1,2,3):
      d=np.load(SRC/f'evals/{r}/{c}_n{n}/perframe.npz');E[r,c,n]=d['error_m']*1000
      if obj is None: obj=d['obj'];thr=np.array([info[int(k)]['diameter']/10 for k in obj])
      assert np.array_equal(d['obj'],obj)
F=len(obj);objs=np.unique(obj)
S={k:(v<thr) for k,v in E.items()}
def summ(k,metric,weight='frame'):
  x=S[k] if metric=='succ' else E[k]
  if weight=='frame': return x.mean()*(100 if metric=='succ' else 1)
  return np.mean([x[obj==o].mean() for o in objs])*(100 if metric=='succ' else 1)
res={'conditions':conds,'n_frames':int(F),'note':'Training runs are the independent unit; repeats n1-n3 are inference seeds (point sampling+noise draw), frames are shared.'}
# ---------- A. variance components ----------
def components(metric,weight):
  rows=[]
  for c in conds:
    # Y[v,s,n]: absolute for clean; delta (cond-clean, paired on n) otherwise
    Y=np.zeros((2,5,3))
    for vi,v in enumerate(('on','off')):
      for s in range(5):
        for n in range(3):
          a=summ((f'C3_{v}_s{s+1}',c,n+1),metric,weight)
          Y[vi,s,n]=a if c=='clean' else a-summ((f'C3_{v}_s{s+1}','clean',n+1),metric,weight)
    # nested random effects within variant: seed (b) and repeat (e)
    msw=np.mean([Y[v,s].var(ddof=1) for v in range(2) for s in range(5)])          # within-run (repeat) MS
    ms_seed=np.mean([Y[v].mean(1).var(ddof=1) for v in range(2)])*3                    # between-seed MS (per-run means x n)
    sig_e=msw;sig_b=max((ms_seed-msw)/3,0.)
    eff=Y[0].mean()-Y[1].mean()
    m_on,m_off=Y[0].mean(1),Y[1].mean(1);t=stats.ttest_ind(m_on,m_off,equal_var=False)
    rows.append(dict(condition=c,on_minus_off=float(eff),sd_seed=float(np.sqrt(sig_b)),sd_repeat=float(np.sqrt(sig_e)),
      seed_share=float(sig_b/(sig_b+sig_e)) if sig_b+sig_e>0 else None,effect_over_sd_seed=float(abs(eff)/np.sqrt(sig_b)) if sig_b>0 else None,
      p_welch=float(t.pvalue),run_means_on=m_on.tolist(),run_means_off=m_off.tolist()))
  return rows
for metric in ('succ','err'):
  for w in ('frame','object'):
    res[f'components_{metric}_{w}']=components(metric,w)
# ---------- B. power / minimum detectable effect ----------
def n_needed(delta,sd,alpha=0.05,power=0.8):
  for n in range(2,2001):
    df=2*n-2;nc=delta/(sd*np.sqrt(2/n));tc=stats.t.ppf(1-alpha/2,df)
    pw=1-stats.nct.cdf(tc,df,nc)+stats.nct.cdf(-tc,df,nc)
    if pw>=power:return n
  return None
def mde(n,sd,alpha=0.05,power=0.8):
  lo,hi=0,50*sd
  for _ in range(60):
    mid=(lo+hi)/2
    df=2*n-2;nc=mid/(sd*np.sqrt(2/n));tc=stats.t.ppf(1-alpha/2,df)
    pw=1-stats.nct.cdf(tc,df,nc)+stats.nct.cdf(-tc,df,nc)
    lo,hi=(mid,hi) if pw<power else (lo,mid)
  return hi
pw=[]
for c_row in res['components_succ_frame']:
  # SD of per-run means (seed + repeat/3), pooled across variants; CI from chi-square with df=8
  c=c_row['condition'];sd_run=float(np.sqrt((np.var(c_row['run_means_on'],ddof=1)+np.var(c_row['run_means_off'],ddof=1))/2))
  lo,hi=[sd_run*np.sqrt(8/stats.chi2.ppf(q,8)) for q in (0.975,0.025)]
  rec=dict(condition=c,sd_run_pp=sd_run,sd_run_ci95=[float(lo),float(hi)],mde_pp_at_n={n:float(mde(n,sd_run)) for n in (1+1,3,5,10,20)},
    n_needed={str(dl):{'point':n_needed(dl,sd_run),'sd_upper':n_needed(dl,hi),'sd_lower':n_needed(dl,lo)} for dl in (1,2,5,10)},
    n_needed_holm19={str(dl):n_needed(dl,sd_run,alpha=0.05/19) for dl in (1,2,5,10)})
  pw.append(rec)
res['power_success_frame']=pw
# ---------- C. single-run comparison reliability (25 ON x OFF pairs) ----------
single=[]
for c in conds:
  if c=='clean':continue
  for i,j in itertools.product(range(1,6),range(1,6)):
    a,b=f'C3_on_s{i}',f'C3_off_s{j}'
    # robustness delta per frame (repeat-averaged success), difference-in-differences across frames
    da=np.mean([S[a,c,n].astype(float)-S[a,'clean',n] for n in (1,2,3)],0)
    db=np.mean([S[b,c,n].astype(float)-S[b,'clean',n] for n in (1,2,3)],0)
    dd=da-db;m=dd.mean()*100;se=dd.std(ddof=1)/np.sqrt(F)*100;p=2*stats.norm.sf(abs(m/se)) if se>0 else 1.
    single.append(dict(condition=c,on=i,off=j,did_pp=float(m),frame_level_p=float(p)))
agg={}
for c in conds:
  if c=='clean':continue
  rs=[x for x in single if x['condition']==c];sig=[x for x in rs if x['frame_level_p']<0.05]
  agg[c]=dict(pairs=len(rs),on_better=sum(x['did_pp']>0 for x in rs),off_better=sum(x['did_pp']<0 for x in rs),
    frame_sig=len(sig),frame_sig_on_better=sum(x['did_pp']>0 for x in sig),frame_sig_off_better=sum(x['did_pp']<0 for x in sig),
    seed_level_p=next(r['p_welch'] for r in res['components_succ_frame'] if r['condition']==c))
res['single_run_pairs_summary']=agg
(OUT/'single_run_pairs.json').write_text(json.dumps(single))
# ---------- D. frame flip sources ----------
fl={}
for c in ('gauss16',):
  within=[];across=[]
  for r in runs:
    st=np.stack([S[r,c,n] for n in (1,2,3)]);within.append(((st.min(0)!=st.max(0))).mean()*100)
  st=np.stack([S[r,c,1] for r in runs]);across=float((st.min(0)!=st.max(0)).mean()*100)
  fl[c]=dict(frames_flip_across_inference_seeds_within_run_pct=[float(x) for x in within],frames_flip_across_10_runs_seed901_pct=across)
res['flip']=fl
(OUT/'variance_power.json').write_text(json.dumps(res,indent=1))
print('ok')
