"""H9 analysis (PROTOCOL_H9.md, frozen 2026-11-24 19:15). Output: h9_results.json"""
import json,math
from pathlib import Path
import numpy as np
from scipy import stats
R=Path.home()/'pcpe_retrain';C=('clean','gauss16','gaussclip_kinect','gaussrms_zed2','gaussrms_phoxi','gaussrms_kinect')
def load(run):
  out={}
  for c in C:
    xs=[json.load(open(R/f'evals/{run}/{c}_n{n}/summary.json')) for n in (1,2,3)];out[c]=float(np.mean([x['success_pct'] for x in xs]))
  return out
def welch(a,b):
  a,b=np.asarray(a,float),np.asarray(b,float);va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b);se=math.sqrt(va+vb);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
  d=a.mean()-b.mean();q=stats.t.ppf(.975,df);return dict(diff=float(d),lo=float(d-q*se),hi=float(d+q*se),p=float(2*stats.t.sf(abs(d/se),df)))
def paired(a,b):
  x=np.asarray(a,float)-np.asarray(b,float);se=x.std(ddof=1)/math.sqrt(len(x));q=stats.t.ppf(.975,len(x)-1)
  return dict(diff=float(x.mean()),lo=float(x.mean()-q*se),hi=float(x.mean()+q*se),p=float(stats.ttest_1samp(x,0).pvalue))
runs={'co':[f'H9_co_s{s}' for s in range(1,6)],'on':[f'H7_on_s{s}' for s in range(1,6)],'off':[f'H7_off_s{s}' for s in range(1,6)],
      'con':[f'H9c_on_s{s}' for s in range(1,6)],'coff':[f'H9c_off_s{s}' for s in range(1,6)]}
S={k:[load(r) for r in v] for k,v in runs.items()}
dS=lambda k,c:[x[c]-x['clean'] for x in S[k]]
res={'S':{k:[{c:x[c] for c in C} for x in v] for k,v in S.items()},'variant':{}}
for k in S:
  for c in C: v=[x[c] for x in S[k]];res['variant'][f'{k}|{c}']=dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)))
P='gaussrms_phoxi'
res['Q9a_primary']=welch(dS('co',P),dS('on',P));res['Q9a_paired_sensitivity']=paired(dS('co',P),dS('on',P))
res['E_co']={c:welch(dS('off',c),dS('co',c)) for c in C[1:]}
res['co_clean_vs_on']=welch([x['clean'] for x in S['co']],[x['clean'] for x in S['on']]);res['co_clean_vs_off']=welch([x['clean'] for x in S['co']],[x['clean'] for x in S['off']])
res['Q9b_primary']=welch(dS('coff',P),dS('con',P));res['E_cont']={c:welch(dS('coff',c),dS('con',c)) for c in C[1:]}
res['E_h7_same_models']={c:welch(dS('off',c),dS('on',c)) for c in C[1:]}
res['cont_clean_change']={f'{v}_s{s+1}':dict(before=S[v][s]['clean'],after=S['c'+v][s]['clean']) for v in ('on','off') for s in range(5)}
res['weak_count']={k:int(sum(x['clean']<85 for x in S[k])) for k in S}
res['clean_sd']={k:float(np.std([x['clean'] for x in S[k]],ddof=1)) for k in S}
# best epoch of continuation (validation-only)
be={}
for r in runs['con']+runs['coff']:
  b=json.load(open(R/f'runs/{r}/best.json'));be[r]=dict(best_epoch=b['epoch'],val_mean_mm=b['validation']['mean_mm'])
res['cont_best_epoch']=be
# saturation (H8 mech eval, seed 901)
sat={}
for r in runs['co']+runs['con']+runs['coff']:
  f=R/f'h8/{r}/clean_s901/summary.json'
  if f.exists(): sat[r]=json.load(open(f))
res['h8_summaries']=sat
(R/'h9_results.json').write_text(json.dumps(res,indent=1))
print('Q9a',json.dumps(res['Q9a_primary']),'paired',json.dumps(res['Q9a_paired_sensitivity']))
print('Q9b',json.dumps(res['Q9b_primary']),'H7 same',json.dumps(res['E_h7_same_models'][P]))
for k in S: print(k,'clean',round(res['variant'][f'{k}|clean']['mean'],1),round(res['clean_sd'][k],1),'weak',res['weak_count'][k],' '.join(f"{c}:{res['variant'][f'{k}|{c}']['mean']:.1f}" for c in C[1:]))
print('E_co',{c:round(v['diff'],1) for c,v in res['E_co'].items()});print('E_cont',{c:round(v['diff'],1) for c,v in res['E_cont'].items()})
print(json.dumps(res['cont_clean_change']));print(json.dumps(be))
