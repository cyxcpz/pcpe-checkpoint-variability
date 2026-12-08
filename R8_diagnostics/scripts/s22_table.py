"""Build supplement S22 tables from train_logs_rows.json (R8 task 2)."""
import json,numpy as np
from scipy import stats
R=json.load(open('/tmp/claude-1000/r8work/internal/results/train_logs_rows.json'))
W=[r for r in R if r['weak']];S=[r for r in R if not r['weak']]
name={'C3':'A','H7':'B','H9co':'C','H10':'D'}
rows=[('Training error, epoch 5 (mm)','tr5'),('Training error, epoch 10 (mm)','tr10'),('Training error, epoch 20 (mm)','tr20'),('Training error, epoch 40 (mm)','tr40'),('Training error, last 10 epochs (mm)','tr_final'),
('Validation error, epoch 120 (mm)','val_final_mm'),('Validation $-$ training error, epoch 120 (mm)','gen_gap'),('Validation success, epoch 25 (\\%)','val_succ_at_25'),('Validation success, epoch 50 (\\%)','val_succ_at_50'),
('SD of epoch-to-epoch change, epochs 11--40 (mm)','tr_osc_early'),('SD of epoch-to-epoch change, epochs 81--120 (mm)','tr_osc_late'),('Selected epoch','best_epoch')]
L=[r'\begin{tabular}{lccc}\toprule Quantity & Weak ($n=15$) & Other ($n=30$) & Mann--Whitney $p$\\\midrule']
for lab,k in rows:
 a=[r[k] for r in W];b=[r[k] for r in S];p=stats.mannwhitneyu(a,b).pvalue
 f=(lambda x:f'{x:.0f}') if k=='best_epoch' else (lambda x:f'{x:.2f}' if abs(x)<1 else f'{x:.1f}')
 L.append(f'{lab} & {f(np.median(a))} [{f(min(a))}, {f(max(a))}] & {f(np.median(b))} [{f(min(b))}, {f(max(b))}] & {p:.3g}\\\\')
L.append(r'\bottomrule\end{tabular}')
open('/tmp/claude-1000/r8work/src/tables/r8_weak_logs.tex','w').write('\n'.join(L).replace('-','$-$').replace('$$-$$','$-$').replace('Mann$-$Whitney','Mann--Whitney').replace('11$-$$-$40','11--40').replace('81$-$$-$120','81--120'))
objs=sorted(R[0]['per_object'],key=int);names={'1':'ape','2':'benchvise','4':'camera','5':'can','6':'cat','8':'driller','9':'duck','10':'eggbox$^*$','11':'glue$^*$','12':'holepuncher','13':'iron','14':'lamp','15':'phone'}
diam={1:102,2:248,4:172,5:201,6:155,8:261,9:109,10:165,11:176,12:146,13:278,14:283,15:212}
L=[r'\begin{tabular}{l'+'c'*len(objs)+r'}\toprule Object & '+' & '.join(names[o] for o in objs)+r'\\',r'$D_o$ (mm) & '+' & '.join(str(diam[int(o)]) for o in objs)+r'\\\midrule']
L.append('Weak (median) & '+' & '.join(f"{np.median([r['per_object'][o] for r in W]):.1f}" for o in objs)+r'\\')
L.append('Other (median) & '+' & '.join(f"{np.median([r['per_object'][o] for r in S]):.1f}" for o in objs)+r'\\\bottomrule\end{tabular}')
open('/tmp/claude-1000/r8work/src/tables/r8_weak_obj.tex','w').write('\n'.join(L))
L=[r'\begin{tabular}{llcccc}\toprule Cohort & Model (seed) & Clean $S$ (\%) & Training error, last 10 epochs (mm) & Selected epoch & Validation success, epoch 25 (\%)\\\midrule']
seed={'C3':{'on':6300,'off':7300},'H7':{'on':6300,'off':7300,'lb':6300,'rr':6300},'H9co':{'co':6300},'H10':{'on':16300,'off':17300}}
for r in R:
 if r['weak']:
  v=r['variant'];s=int(r['run'][-1]);vn={'on':'ON','off':'OFF','lb':'$K{=}2$','rr':'robust $r$','co':'coord.-only'}[v]
  L.append(f"{name[r['cohort']]} & {vn} ({seed[r['cohort']][v]+s}) & {r['clean']:.1f} & {r['tr_final']:.1f} & {r['best_epoch']} & {r['val_succ_at_25']:.1f}\\\\")
L.append(r'\bottomrule\end{tabular}')
open('/tmp/claude-1000/r8work/src/tables/r8_weak_list.tex','w').write('\n'.join(L))
