"""H7 primary tests (frozen in H7_PROTOCOL): run on ws7000. Output: h7_results.json"""
import json,math
from pathlib import Path
import numpy as np
from scipy import stats
R=Path.home()/'pcpe_retrain';V=('on','off','rr','lb');C=('clean','gauss16','gaussclip_kinect','gaussrms_zed2','gaussrms_phoxi','gaussrms_kinect')
S={};M={}
for v in V:
  for s in range(1,6):
    run=f'H7_{v}_s{s}'
    for c in C:
      xs=[json.load(open(R/f'evals/{run}/{c}_n{n}/summary.json')) for n in (1,2,3)]
      S[run,c]=float(np.mean([x['success_pct'] for x in xs]));M[run,c]=float(np.mean([x['mean_mm'] for x in xs]))
def welch(a,b):
  a,b=np.asarray(a),np.asarray(b);va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b);se=math.sqrt(va+vb);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
  d=a.mean()-b.mean();q=stats.t.ppf(.975,df);t=d/se;return dict(diff=float(d),lo=float(d-q*se),hi=float(d+q*se),p=float(2*stats.t.sf(abs(t),df)),df=float(df))
dS=lambda v,c:[S[f'H7_{v}_s{s}',c]-S[f'H7_{v}_s{s}','clean'] for s in range(1,6)]
res={'S':{f'{k[0]}|{k[1]}':v for k,v in S.items()},'mean_mm':{f'{k[0]}|{k[1]}':v for k,v in M.items()},'variant':{},'excess':{},'vs_on':{}}
for v in V:
  for c in C: res['variant'][f'{v}|{c}']=dict(mean=float(np.mean([S[f'H7_{v}_s{s}',c] for s in range(1,6)])),sd=float(np.std([S[f'H7_{v}_s{s}',c] for s in range(1,6)],ddof=1)))
for c in C[1:]:
  for v in ('on','rr','lb'): res['excess'][f'{v}|{c}']=welch(dS('off',c),dS(v,c))   # E = dS_OFF - dS_X
  for v in ('rr','lb'): res['vs_on'][f'{v}|{c}']=welch(dS(v,c),dS('on',c))          # positive: variant loses less than ON
res['clean_vs_on']={v:welch([S[f'H7_{v}_s{s}','clean'] for s in range(1,6)],[S[f'H7_on_s{s}','clean'] for s in range(1,6)]) for v in ('off','rr','lb')}
P=[res['vs_on']['lb|gaussrms_phoxi']['p'],res['vs_on']['rr|gaussrms_phoxi']['p']];o=np.argsort(P);adj=[0,0];m=1
for r,i in enumerate(o): m=max(m if r else 0,min(1,(2-r)*P[i]));adj[i]=m
res['primary']=dict(P1_lb_vs_on={**res['vs_on']['lb|gaussrms_phoxi'],'p_holm':adj[0]},P2_rr_vs_on={**res['vs_on']['rr|gaussrms_phoxi'],'p_holm':adj[1]})
(R/'h7_results.json').write_text(json.dumps(res,indent=1))
for v in V: print(v,' '.join(f"{c}:{res['variant'][f'{v}|{c}']['mean']:.1f}±{res['variant'][f'{v}|{c}']['sd']:.1f}" for c in C))
for k,x in res['excess'].items(): print('E',k,round(x['diff'],1),[round(x['lo'],1),round(x['hi'],1)],round(x['p'],3))
print('primary',json.dumps(res['primary']))
