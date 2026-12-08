from pathlib import Path
import json,csv,itertools,numpy as np
from scipy import stats
P=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--evidence',type=Path,default=P/'evidence');parser.add_argument('--manuscript',type=Path,default=P/'manuscript');args=parser.parse_args();E=args.evidence;M=args.manuscript
h=json.load(open(E/'object_diameters_mm.json'));D=dict(zip(h['objects'],h['diameter_mm']))
def cmp(a,b,paired=False):
 a=np.array(a);b=np.array(b);d=a-b if paired else None
 if paired:
  se=d.std(ddof=1)/np.sqrt(len(d));df=len(d)-1;diff=d.mean();p=stats.ttest_rel(a,b).pvalue
 else:
  va=a.var(ddof=1)/len(a);vb=b.var(ddof=1)/len(b);se=np.sqrt(va+vb);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));diff=a.mean()-b.mean();p=stats.ttest_ind(a,b,equal_var=False).pvalue
 q=stats.t.ppf(.975,df)*se
 return {'effect':float(diff),'ci95':[float(diff-q),float(diff+q)],'p':float(p)}
def success(z):return float(100*np.mean(z['error_m']<np.array([D[int(o)]/10000 for o in z['obj']])))
S={};raw=[]
for f in sorted((E/'evals').rglob('perframe.npz')):
 z=np.load(f);assert len(z['error_m'])==13407 and np.isfinite(z['error_m']).all();r=f.parent.parent.name;t=f.parent.name;s=success(z);sm=json.load(open(f.parent/'summary.json'));assert abs(s-sm['success_pct'])<1e-8;S[r,t]=s;raw.append({'run':r,'condition_repeat':t,'S':s})
conds=['clean','gauss16','gaussclip_kinect','gaussrms_zed2','gaussrms_phoxi','gaussrms_kinect'];h10={}
for v in ['on','off']:
 h10[v]={c:[float(np.mean([S[f'H10_{v}_s{i}',f'{c}_n{n}'] for n in [1,2,3]])) for i in range(1,6)] for c in conds}
contrasts={}
for c in conds:
 a=np.array(h10['on'][c]);b=np.array(h10['off'][c]);x={'absolute_ON_minus_OFF':cmp(a,b)}
 if c!='clean':x['E']=cmp(b-np.array(h10['off']['clean']),a-np.array(h10['on']['clean']))
 contrasts[c]=x
checks=json.load(open(E/'review_export/checks.json'));assert checks['frozen_manifest_matches'] and all(r['frozen_tensors_exactly_equal'] for r in checks['invariants'])
H={};sat={};H11rows=[]
for i in range(1,6):
 for v in ['control','loww']:
  run=f'H11_{v}_s{i}'
  for c in ['clean','gauss16']:
   z=np.load(E/f'review_export/{run}/{c}/compact.npz');H[v,i,c]=success(z);sat[v,i,c]=float(z['sat_fraction'].mean());S[run,c+'_n1']=H[v,i,c]
for i in range(1,6):
 for c in ['clean','gauss16']:
  left=np.load(E/f'review_export/H11_control_s{i}/{c}/compact.npz');right=np.load(E/f'review_export/H11_loww_s{i}/{c}/compact.npz')
  for k in ['obj','frame','choose_hash','oracle_error','random_success']:assert np.array_equal(left[k],right[k]),(i,c,k)
primary=cmp([H['loww',i,'gauss16']-H['loww',i,'clean'] for i in range(1,6)],[H['control',i,'gauss16']-H['control',i,'clean'] for i in range(1,6)],True)
differences=np.array([H['loww',i,'gauss16']-H['loww',i,'clean']-H['control',i,'gauss16']+H['control',i,'clean'] for i in range(1,6)])
primary['posthoc_signflip_p']=float(np.mean([abs(np.mean(differences*np.array(sign)))>=abs(differences.mean())-1e-12 for sign in itertools.product([-1,1],repeat=5)]))
old=json.load(open(E/'original_analyses/final.json'))
assert abs(primary['effect']-old['H11_primary_paired_delta_change']['effect'])<1e-9
assert abs(contrasts['gaussrms_phoxi']['E']['effect']-old['H10_primary_E35']['effect'])<1e-9
followup={}
if all((f'H11_{v}_s{i}',f'{c}_n{n}') in S for v in ['control','loww'] for i in range(1,6) for c in ['clean','gauss16','gaussrms_phoxi'] for n in [1,2,3]):
 F={v:{c:np.array([np.mean([S[f'H11_{v}_s{i}',f'{c}_n{n}'] for n in [1,2,3]]) for i in range(1,6)]) for c in ['clean','gauss16','gaussrms_phoxi']} for v in ['control','loww']}
 for c in ['clean','gauss16','gaussrms_phoxi']:
  followup[c]={'control_mean':float(F['control'][c].mean()),'loww_mean':float(F['loww'][c].mean()),'absolute':cmp(F['loww'][c],F['control'][c],True)}
  if c!='clean':followup[c]['delta_contrast']=cmp(F['loww'][c]-F['loww']['clean'],F['control'][c]-F['control']['clean'],True)
result={'H10_per_model':h10,'H10_contrasts':contrasts,'H11_primary':primary,'H11_saturation_clean':{v:float(np.mean([sat[v,i,'clean'] for i in range(1,6)])) for v in ['control','loww']},'H11_followup':followup,'full_error_files_checked':len(raw)}
(E/'recomputed.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='H10_per_model'},indent=2))
# Deterministic LaTeX numeric macros and tables.
V={}
def put(k,x,d=2):V[k]=f'{x:.{d}f}'
for v in ['on','off']:
 for c in ['clean','gauss16','gaussrms_phoxi']:
  put(f'h10.{v}.{c}',np.mean(h10[v][c]));put(f'h10.sd.{v}.{c}',np.std(h10[v][c],ddof=1))
for prefix,x in [('h10.clean',contrasts['clean']['absolute_ON_minus_OFF']),('h10.abs35',contrasts['gaussrms_phoxi']['absolute_ON_minus_OFF']),('h10.E35',contrasts['gaussrms_phoxi']['E']),('h11.primary',primary)]:
 put(prefix+'.d',x['effect']);put(prefix+'.lo',x['ci95'][0],3 if prefix=='h11.primary' else 2);put(prefix+'.hi',x['ci95'][1],3 if prefix=='h11.primary' else 2);put(prefix+'.p',x['p'],4)
for v in ['control','loww']:put('h11.sat.'+v,result['H11_saturation_clean'][v]*100,1)
for c,x in followup.items():
 for metric in ['absolute','delta_contrast']:
  if metric in x:
   for key,val in [('d',x[metric]['effect']),('lo',x[metric]['ci95'][0]),('hi',x[metric]['ci95'][1]),('p',x[metric]['p'])]:put(f'follow.{c}.{metric}.{key}',val,4 if key=='p' else 3)
(T:=M/'tables').mkdir(exist_ok=True)
(T/'new_values.tex').write_text('\\newcommand{\\NV}[1]{\\csname nv@#1\\endcsname}\n'+'\n'.join('\\expandafter\\def\\csname nv@'+k+'\\endcsname{'+v.replace('-','$-$')+'}' for k,v in sorted(V.items()))+'\n')
rows=[]
for c,lab in [('clean','Clean'),('gauss16','16 mm'),('gaussrms_phoxi','35.9 mm')]:
 x=contrasts[c]['absolute_ON_minus_OFF'];e=contrasts[c].get('E');nums=[lab]+[f'{np.mean(h10[v][c]):.2f} ({np.std(h10[v][c],ddof=1):.2f})' for v in ['on','off']]+[f"{x['effect']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]"]+[('--' if not e else f"{e['effect']:.2f} [{e['ci95'][0]:.2f}, {e['ci95'][1]:.2f}]")];rows.append(' & '.join(nums)+r'\\')
(T/'new_h10.tex').write_text(r'\begin{tabular}{lcccc}\toprule Condition & ON $S$ (SD) & OFF $S$ (SD) & ON$-$OFF $S$ [95\% CI] & $E$ [95\% CI]\\\midrule'+'\n'+'\n'.join(rows)+r'\bottomrule\end{tabular}'+'\n')
rows=[]
for i in range(1,6):
 vals=[str(16300+i)]+[f'{H[v,i,c]:.3f}' for v in ['control','loww'] for c in ['clean','gauss16']]+[f'{100*sat[v,i,"clean"]:.2f}' for v in ['control','loww']]
 rows.append(' & '.join(vals)+r'\\')
(T/'new_h11.tex').write_text(r'\begin{tabular}{lrrrrrr}\toprule Source seed & Control clean & Control 16 mm & Low-$w$ clean & Low-$w$ 16 mm & Control sat. & Low-$w$ sat.\\\midrule'+'\n'+'\n'.join(rows)+r'\bottomrule\end{tabular}'+'\n')
rows=[]
for c,lab in [('clean','Clean'),('gauss16','16 mm'),('gaussrms_phoxi','35.9 mm')]:
 if c not in followup:continue
 x=followup[c];e=x.get('delta_contrast');rows.append(' & '.join([lab,f"{x['control_mean']:.3f}",f"{x['loww_mean']:.3f}",'--' if not e else f"{e['effect']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]",'--' if not e else f"{e['p']:.4f}"])+r'\\')
(T/'new_followup.tex').write_text(r'\begin{tabular}{lrrrr}\toprule Condition & Control $S$ & Low-$w$ $S$ & Change of $\Delta S$ [95\% CI] & $p$\\\midrule'+'\n'+'\n'.join(rows)+r'\bottomrule\end{tabular}'+'\n')
