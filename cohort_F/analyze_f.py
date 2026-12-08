"""Cohort F (LeakyReLU conv3_t, post hoc optimization control) analysis per PROTOCOL_F.md (F1-F4). Descriptive; all models retained."""
import json,glob,itertools,os,numpy as np
from scipy import stats
D=os.path.dirname(os.path.abspath(__file__))  # archive layout: cohort_F/evals, cohort_F/probe
C={'clean':'clean','g16':'gauss16','g35':'gaussrms_phoxi','g69':'gaussrms_kinect'}
S={}
for v in ('on','off'):
  for s in range(1,6):
    run=f'F_{v}_s{s}';S[run]={}
    for k,c in C.items():
      vals=[json.load(open(f'{D}/evals/{run}/{c}_n{n}/summary.json'))['success_pct'] for n in (1,2,3)]
      S[run][k]=float(np.mean(vals)); S[run][k+'_reps']=vals
probe={}
pf=glob.glob(f'{D}/probe/*.json')
for f in pf:
  j=json.load(open(f))
  probe.update(j if isinstance(j,dict) else {})
def perm(a,b):
  a=np.asarray(a);b=np.asarray(b);x=np.r_[a,b];obs=a.mean()-b.mean();cnt=tot=0
  for idx in itertools.combinations(range(10),5):
    m=np.zeros(10,bool);m[list(idx)]=True;tot+=1;cnt+=abs(x[m].mean()-x[~m].mean())>=abs(obs)-1e-12
  return float(obs),cnt/tot
def welch(a,b):
  a=np.asarray(a);b=np.asarray(b);d=a.mean()-b.mean();va=a.var(ddof=1)/len(a);vb=b.var(ddof=1)/len(b);se=np.sqrt(va+vb)
  df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));t=stats.t.ppf(.975,df);p=2*stats.t.sf(abs(d/se),df)
  return dict(d=float(d),lo=float(d-t*se),hi=float(d+t*se),p=float(p))
def nseeds(sd,delta=5,alpha=.05,power=.8):
  for n in range(2,5000):
    df=2*n-2;nc=delta/(sd*np.sqrt(2/n));tc=stats.t.ppf(1-alpha/2,df)
    if 1-stats.nct.cdf(tc,df,nc)+stats.nct.cdf(-tc,df,nc)>=power:return n
g=lambda v,k:np.array([S[f'F_{v}_s{s}'][k] for s in range(1,6)])
out=dict(per_model=S,probe=probe)
out['F1']=dict(clean_below85={v:int((g(v,'clean')<85).sum()) for v in ('on','off')})
out['F2']=dict(A0=welch(g('on','clean'),g('off','clean')),on_range=[float(g('on','clean').min()),float(g('on','clean').max())],off_range=[float(g('off','clean').min()),float(g('off','clean').max())])
F3={}
for k in ('g16','g35','g69'):
  eon=g('on','clean')-g('on',k);eoff=g('off','clean')-g('off',k)
  F3[k]=dict(E=welch(eon,eoff),E_perm_p=perm(eon,eoff)[1],A=welch(g('on',k),g('off',k)),A_perm_p=perm(g('on',k),g('off',k))[1],
    on_median=float(np.median(g('on',k))),off_median=float(np.median(g('off',k))),on_range=[float(g('on',k).min()),float(g('on',k).max())],off_range=[float(g('off',k).min()),float(g('off',k).max())],
    dS_on_mean=float(-eon.mean()),dS_off_mean=float(-eoff.mean()))
out['F3']=F3
sd={v:dict(clean=float(g(v,'clean').std(ddof=1)),s35=float(g(v,'g35').std(ddof=1))) for v in ('on','off')}
sdp=float(np.sqrt((sd['on']['clean']**2+sd['off']['clean']**2)/2))
out['F4']=dict(sd=sd,pooled_clean_sd=sdp,n5=nseeds(sdp))
json.dump(out,open(D+'/analysis_f.recomputed.json','w'),indent=1)
for r in S: print(r,{k:round(S[r][k],2) for k in C})
print('F1',out['F1']);print('F2',json.dumps(out['F2']));print('F3',json.dumps(F3,indent=0));print('F4',out['F4'])
