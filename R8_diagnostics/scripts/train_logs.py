"""R8 task 2: training-log / per-object comparison of weak vs strong checkpoints (no inference, no training)."""
import json,glob,os,numpy as np
from scipy import stats
B='/tmp/claude-1000/r8work/internal/data'
H=B+'/histories';E=B+'/evals'
cohorts={'C3':('C3',['C3_on_s%d'%i for i in range(1,6)]+['C3_off_s%d'%i for i in range(1,6)]),
 'H7':('R',[f'H7_{v}_s{i}' for v in ('on','off','lb','rr') for i in range(1,6)]),
 'H9co':('R',[f'H9_co_s{i}' for i in range(1,6)]),
 'H10':('H10',[f'H10_{v}_s{i}' for v in ('on','off') for i in range(1,6)])}
SYM={'10','11'};DIAM={}
import yaml
rows=[]
for c,(ed,runs) in cohorts.items():
 for r in runs:
  hist=[json.loads(l) for l in open(f'{H}/{r}/history.jsonl')]
  hist=[h for h in hist if h['epoch']<120]  # H7/H10 ON/OFF continued in H9c dirs separately
  tr=np.array([h['train_mean_mm'] for h in hist])
  val=[(h['epoch'],h['validation']['mean_mm'],h['validation']['success_pct'],h['validation']['per_object']) for h in hist if h.get('validation')]
  best=json.load(open(f'{H}/{r}/best.json'))
  cl=[json.load(open(f)) for f in sorted(glob.glob(f'{E}/{ed}/{r}/clean_n*/summary.json'))]
  if not cl: continue
  S=np.mean([x['success_pct'] for x in cl]);po={o:np.mean([x['per_object'][o]['success_pct'] for x in cl]) for o in cl[0]['per_object']}
  g16=[json.load(open(f))['success_pct'] for f in sorted(glob.glob(f'{E}/{ed}/{r}/gauss16_n*/summary.json'))]
  d1=np.diff(tr)
  vs=[v[2] for v in val];vm=[v[1] for v in val]
  rows.append(dict(cohort=c,run=r,variant=r.split('_')[1],clean=S,weak=S<85,g16=np.mean(g16) if g16 else None,best_epoch=best['epoch']+1,
   tr5=tr[4],tr10=tr[9],tr20=tr[19],tr40=tr[39],tr_final=tr[-10:].mean(),
   tr_osc_late=float(np.std(d1[-40:])),tr_osc_early=float(np.std(d1[10:40])),
   tr_nonmono_late=float((d1[-40:]>0).mean()),
   val_ep=[v[0]+1 for v in val],val_succ=vs,val_mm=vm,val_best_mm=min(vm),val_final_mm=vm[-1],val_range4=(max(vm[-4:])-min(vm[-4:]))/np.mean(vm[-4:])*100,
   val_succ_at_25=vs[4],val_succ_at_50=vs[9],
   gen_gap=vm[-1]-tr[-1],per_object=po,proj_change=hist[-1].get('projection_max_change')))
json.dump(rows,open('/tmp/claude-1000/r8work/internal/results/train_logs_rows.json','w'),indent=1,default=float)
W=[r for r in rows if r['weak']];St=[r for r in rows if not r['weak']]
print('n weak',len(W),'strong',len(St))
for r in rows:
 print(f"{r['cohort']:5s} {r['run']:12s} clean={r['clean']:6.2f} {'WEAK' if r['weak'] else '    '} best_ep={r['best_epoch']:3d} tr5={r['tr5']:.1f} tr20={r['tr20']:.1f} trF={r['tr_final']:.2f} oscL={r['tr_osc_late']:.3f} valF={r['val_final_mm']:.2f} gap={r['gen_gap']:.2f} v25={r['val_succ_at_25']:.1f} v50={r['val_succ_at_50']:.1f} vfin={r['val_succ'][-1]:.1f}")
def cmp(k):
 a=[r[k] for r in W];b=[r[k] for r in St];u=stats.mannwhitneyu(a,b);return k,round(np.median(a),3),round(np.median(b),3),round(u.pvalue,4)
for k in ['tr5','tr10','tr20','tr40','tr_final','tr_osc_early','tr_osc_late','tr_nonmono_late','val_final_mm','gen_gap','val_range4','val_succ_at_25','val_succ_at_50','best_epoch']:print(cmp(k))
# correlations with clean success
cl=np.array([r['clean'] for r in rows])
for k in ['tr_final','tr_osc_late','gen_gap','tr20','val_succ_at_25']:
 x=np.array([r[k] for r in rows]);print('spearman clean vs',k,stats.spearmanr(cl,x))
# per-object deficit weak vs strong (within cohort-variant strong reference)
objs=sorted(rows[0]['per_object'],key=int)
print('object deficit (median strong - median weak, pp):')
for o in objs:
 a=np.median([r['per_object'][o] for r in W]);b=np.median([r['per_object'][o] for r in St]);print(o,'sym' if o in SYM else '',round(b-a,1),round(a,1),round(b,1))
# early separability: rank of val success at epoch 25 for weak
# --- additions: diameter relation, divergence epoch, within-cohort/variant summary
diam={1:102.1,2:247.5,4:172.5,5:201.4,6:154.5,8:261.5,9:109.0,10:164.6,11:175.9,12:145.5,13:278.1,14:282.6,15:212.4}
nons=[o for o in objs if o not in SYM]
defi=[np.median([r['per_object'][o] for r in St])-np.median([r['per_object'][o] for r in W]) for o in nons]
print('Spearman deficit vs diameter (11 non-sym objects):',stats.spearmanr([diam[int(o)] for o in nons],defi))
# per-model: number of objects with <80% clean in weak vs strong
for grp,name in ((W,'weak'),(St,'strong')):
 print(name,'median #objects <80%:',np.median([sum(v<80 for v in r['per_object'].values()) for r in grp]),'sym objs min:',min(min(r['per_object']['10'],r['per_object']['11']) for r in grp))
# divergence epoch of median training curves
trW=np.median([[json.loads(l)['train_mean_mm'] for l in open(f"{H}/{r['run']}/history.jsonl")][:120] for r in W],0)
trS=np.median([[json.loads(l)['train_mean_mm'] for l in open(f"{H}/{r['run']}/history.jsonl")][:120] for r in St],0)
for e in (1,3,5,8,10,12,15,20,30,60,119):print('epoch',e+1,'median train mm weak/strong',round(trW[e],2),round(trS[e],2))
print('first epoch weak-strong >2mm:',int(np.argmax(trW-trS>2))+1)
print('weak final train range',min(r['tr_final'] for r in W),max(r['tr_final'] for r in W),'strong',min(r['tr_final'] for r in St),max(r['tr_final'] for r in St))
print('weak gap range',min(r['gen_gap'] for r in W),max(r['gen_gap'] for r in W),'strong',np.median([r['gen_gap'] for r in St]))
print('weak count by cohort:',{c:sum(1 for r in W if r['cohort']==c) for c in cohorts},'of',{c:sum(1 for r in rows if r['cohort']==c) for c in cohorts})
print('weak by variant:',{v:(sum(1 for r in W if r['variant']==v),sum(1 for r in rows if r['variant']==v)) for v in ('on','off','lb','rr','co')})
