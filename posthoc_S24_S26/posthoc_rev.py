"""Post-hoc analyses requested in external review (2026-12-06). Exploratory; all models retained.
Inputs: R8 internal cohort_comparison.json (clean & 35.9 mm per model, 3 repeats averaged) and probe_merged.json (conv3_t active channels)."""
import json,itertools,numpy as np
from scipy import stats
import os; B=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','R8_diagnostics')  # archive-relative (was a local machine path)
cc=json.load(open(B+'/data/cohort_comparison.json'))['cohorts']
pr={x[0]:x for x in json.load(open(B+'/results/probe_merged.json'))}
NM={'C3':'A','H7':'B','H10':'D'}
rows=[]
for c,v in cc.items():
  for arm in ('on','off'):
    for i,(s0,s35) in enumerate(zip(v['arms'][arm]['clean']['per_model_pct'],v['arms'][arm]['gaussrms_phoxi']['per_model_pct'])):
      run=f'{c}_{arm}_s{i+1}';p=pr[run];assert abs(p[2]-s0)<0.05,(run,p[2],s0)
      rows.append(dict(cohort=NM[c],arm=arm,run=run,s0=s0,s35=s35,ch=p[5],collapsed=p[5]==0))
out={'rows':rows}
def perm(a,b,f):
  a=np.asarray(a);b=np.asarray(b);x=np.r_[a,b];obs=f(a,b);n=len(a);cnt=0;tot=0
  for idx in itertools.combinations(range(len(x)),n):
    m=np.zeros(len(x),bool);m[list(idx)]=True;tot+=1;cnt+=abs(f(x[m],x[~m]))>=abs(obs)-1e-12
  return obs,cnt/tot
def boot(a,b,f,B=20000,rng=np.random.default_rng(20261206)):
  a=np.asarray(a);b=np.asarray(b);v=[f(rng.choice(a,len(a)),rng.choice(b,len(b))) for _ in range(B)]
  return list(np.percentile(v,[2.5,97.5]))
md=lambda a,b:a.mean()-b.mean()
res={}
for c in 'ABD':
  R=[r for r in rows if r['cohort']==c];on=[r for r in R if r['arm']=='on'];off=[r for r in R if r['arm']=='off']
  g=lambda L,k:np.array([r[k] for r in L])
  d={}
  for arm,L in (('on',on),('off',off)):
    d[arm]=dict(collapsed=int(sum(r['collapsed'] for r in L)),clean_median=float(np.median(g(L,'s0'))),clean_range=[float(g(L,'s0').min()),float(g(L,'s0').max())],
      s35_median=float(np.median(g(L,'s35'))),s35_range=[float(g(L,'s35').min()),float(g(L,'s35').max())],
      active_clean=[round(r['s0'],2) for r in L if not r['collapsed']],active_s35=[round(r['s35'],2) for r in L if not r['collapsed']],
      active_clean_sd=float(np.std([r['s0'] for r in L if not r['collapsed']],ddof=1)) if sum(not r['collapsed'] for r in L)>1 else None)
  for name,(fa,fb) in {'A0':(g(on,'s0'),g(off,'s0')),'A35':(g(on,'s35'),g(off,'s35')),'E35':(g(on,'s0')-g(on,'s35'),g(off,'s0')-g(off,'s35'))}.items():
    obs,p=perm(fa,fb,md);d[name]=dict(d=float(obs),perm_p=float(p),boot95=[float(x) for x in boot(fa,fb,md)],
      median_diff=float(np.median(fa)-np.median(fb)))
  # active-head subset
  aon=[r for r in on if not r['collapsed']];aoff=[r for r in off if not r['collapsed']]
  d['active']=dict(n_on=len(aon),n_off=len(aoff),A0=float(np.mean(g(aon,'s0'))-np.mean(g(aoff,'s0'))),A35=float(np.mean(g(aon,'s35'))-np.mean(g(aoff,'s35'))),
     max_on_s35=float(g(aon,'s35').max()),min_off_s35=float(g(aoff,'s35').min()))
  res[c]=d
out['per_cohort']=res
# pooled active-head clean SD (A only, for Table-1 style power) and required seeds for 5 pp
def nseeds(sd,delta=5,alpha=.05,power=.8):
  for n in range(2,2000):
    df=2*n-2;nc=delta/(sd*np.sqrt(2/n));tc=stats.t.ppf(1-alpha/2,df)
    if 1-stats.nct.cdf(tc,df,nc)+stats.nct.cdf(-tc,df,nc)>=power:return n
A=res['A'];sdon=A['on']['active_clean_sd'];sdoff=A['off']['active_clean_sd'];non=len(A['on']['active_clean']);noff=len(A['off']['active_clean'])
sdp=float(np.sqrt(((non-1)*sdon**2+(noff-1)*sdoff**2)/(non+noff-2)))
out['A_active_power']=dict(sd_on=sdon,sd_off=sdoff,sd_pooled=sdp,n5=nseeds(sdp))
# all-model pooled within-arm clean SD across A,B,D active heads
pool=[];dfs=0
for c in 'ABD':
  for arm in ('on','off'):
    v=[r['s0'] for r in rows if r['cohort']==c and r['arm']==arm and not r['collapsed']]
    if len(v)>1: pool.append((len(v)-1)*np.var(v,ddof=1));dfs+=len(v)-1
sda=float(np.sqrt(sum(pool)/dfs));out['ABD_active_pooled_clean_sd']=dict(sd=sda,df=dfs,n5=nseeds(sda))
# effective-robustness style regression: logit S35 ~ logit S0 + ON + cohort block
lg=lambda p:np.log((p/100)/(1-p/100))
def ols(sub,label):
  X=[];y=[]
  for r in sub: X.append([1,lg(r['s0']),r['arm']=='on',r['cohort']=='B',r['cohort']=='D']);y.append(lg(r['s35']))
  X=np.array(X,float);y=np.array(y);bt,res_,rk,_=np.linalg.lstsq(X,y,rcond=None);n,k=X.shape;s2=((y-X@bt)**2).sum()/(n-k)
  cov=s2*np.linalg.inv(X.T@X);se=np.sqrt(np.diag(cov));t=stats.t.ppf(.975,n-k)
  # ON effect in pp at the OFF-arm mean clean logit, cohort-average
  x0=np.mean([lg(r['s0']) for r in sub]);base=bt[0]+bt[1]*x0+np.mean([bt[3]*(r['cohort']=='B')+bt[4]*(r['cohort']=='D') for r in sub])
  inv=lambda z:100/(1+np.exp(-z))
  pp=inv(base+bt[2])-inv(base);pplo=inv(base+bt[2]-t*se[2])-inv(base);pphi=inv(base+bt[2]+t*se[2])-inv(base)
  return dict(label=label,n=n,slope=float(bt[1]),slope_ci=[float(bt[1]-t*se[1]),float(bt[1]+t*se[1])],on_logit=float(bt[2]),on_ci=[float(bt[2]-t*se[2]),float(bt[2]+t*se[2])],
    p=float(2*stats.t.sf(abs(bt[2]/se[2]),n-k)),on_pp_at_mean_clean=float(pp),on_pp_ci=[float(pplo),float(pphi)],x0_pct=float(100/(1+np.exp(-x0))))
out['effrob']=[ols(rows,'all 30 ON/OFF models, A,B,D'),ols([r for r in rows if not r['collapsed']],'active-head models only')]
# collapse prevalence by arm, all ON/OFF models
out['collapse_by_arm']={a:f"{sum(r['collapsed'] for r in rows if r['arm']==a)}/{sum(r['arm']==a for r in rows)}" for a in ('on','off')}
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'posthoc_rev.recomputed.json'),'w'),indent=1)
for c in 'ABD':
  d=res[c];print(c,'collapsed on/off',d['on']['collapsed'],d['off']['collapsed'])
  for k in ('A0','A35','E35'):print('  ',k,{x:(np.round(y,2) if not isinstance(y,list) else [round(z,2) for z in y]) for x,y in d[k].items()})
  print('   on med/range clean',round(d['on']['clean_median'],1),[round(x,1) for x in d['on']['clean_range']],'s35',round(d['on']['s35_median'],1),[round(x,1) for x in d['on']['s35_range']])
  print('   off med/range clean',round(d['off']['clean_median'],1),[round(x,1) for x in d['off']['clean_range']],'s35',round(d['off']['s35_median'],1),[round(x,1) for x in d['off']['s35_range']])
  print('   active',d['active'],d['on']['active_clean_sd'],d['off']['active_clean_sd'])
print(out['A_active_power'],out['ABD_active_pooled_clean_sd'])
for e in out['effrob']:print(e)
print(out['collapse_by_arm'])
