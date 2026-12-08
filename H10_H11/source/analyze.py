from pathlib import Path
import json,numpy as np,yaml
from scipy import stats
P=Path(__file__).resolve().parent
D=yaml.safe_load((P/'code/datasets/linemod/Linemod_preprocessed/models/models_info.yml').read_text())
def welch(a,b):
 a=np.array(a);b=np.array(b);va=a.var(ddof=1)/len(a);vb=b.var(ddof=1)/len(b);se=np.sqrt(va+vb);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));q=stats.t.ppf(.975,df)*se;d=a.mean()-b.mean();return dict(effect=float(d),ci95=[float(d-q),float(d+q)],p=float(stats.ttest_ind(a,b,equal_var=False).pvalue))
def rate(r,c):
 ss=[]
 for n in [1,2,3]:
  z=np.load(P/f'evals/{r}/{c}_n{n}/perframe.npz');assert len(z['obj'])==13407
  th=np.array([D[int(i)]['diameter']/10000 for i in z['obj']]);ss.append(100*np.mean(z['error_m']<th))
 return np.mean(ss)
h10={}
for v in ['on','off']:
 h10[v]=[dict(clean=float(rate(f'H10_{v}_s{i}','clean')),delta35=float(rate(f'H10_{v}_s{i}','gaussrms_phoxi')-rate(f'H10_{v}_s{i}','clean'))) for i in range(1,6)]
primary=welch([x['delta35'] for x in h10['off']],[x['delta35'] for x in h10['on']]);rows=[];checks=[]
for i in range(1,6):
 a={}
 for v in ['control','loww']:
  for c in ['clean','gauss16']:a[v,c]=np.load(P/f'mechanism/H11_{v}_s{i}/{c}/mech.npz')
 for c in ['clean','gauss16']:
  left,right=a['control',c],a['loww',c]
  assert np.array_equal(left['choose_hash'],right['choose_hash'])
  assert np.array_equal(left['obj'],right['obj']) and np.array_equal(left['frame'],right['frame'])
  diff=float(np.max(np.abs(left['perr']-right['perr'])));assert diff<=1e-6,('candidate error changed',i,c,diff)
  checks.append(dict(seed=i,condition=c,max_candidate_error_difference_m=diff))
 row={'source_seed':16300+i}
 for v in ['control','loww']:
  values={}
  for c in ['clean','gauss16']:
   z=a[v,c];assert z['conf'].dtype==np.float32
   th=np.array([D[int(o)]['diameter']/10000 for o in z['obj']]);sel=z['sel'];pred=z['perr'][np.arange(len(sel)),sel]
   values[c]=dict(S=float(100*np.mean(pred<th)),saturated_fraction=float(np.mean(z['conf']>=.99)),oracle_S=float(100*np.mean(z['perr'].min(1)<th)),random_S=float(100*np.mean((z['perr']<th[:,None]).mean(1))))
  values['delta16']=values['gauss16']['S']-values['clean']['S'];values['switch_pct']=float(100*np.mean(a[v,'clean']['sel']!=a[v,'gauss16']['sel']));row[v]=values
 rows.append(row)
d=np.array([r['loww']['delta16']-r['control']['delta16'] for r in rows]);q=stats.t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(5)
out=dict(H10_primary_E35=primary,H10_per_model=h10,H11_primary_paired_delta_change=dict(effect=float(d.mean()),ci95=[float(d.mean()-q),float(d.mean()+q)],p=float(stats.ttest_1samp(d,0).pvalue)),H11_per_model=rows,manipulation_checks=checks,limitations=['n=5 per arm/source; no equivalence inference','H11 one inference repeat','H11 changes confidence learning with candidate generators fixed, not a unique causal effect of saturation'])
(P/'results/final.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
