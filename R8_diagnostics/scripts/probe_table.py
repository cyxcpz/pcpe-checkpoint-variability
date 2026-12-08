"""Merge head-probe results (head_probe.py) with clean success (train_logs_rows.json); R8 task 2."""
import json,glob,numpy as np
from scipy import stats
B='/tmp/claude-1000/r8work/internal/results'
P={};[P.update(json.load(open(f))) for f in glob.glob(B+'/probe/probe_*.json')]
R={r['run']:r for r in json.load(open(B+'/train_logs_rows.json'))}
rows=[]
for n,r in R.items():
 p=P[n];rows.append((n,r['cohort'],r['clean'],r['weak'],p['conv3_t'],round(p['conv3_t']*128),p['offset_within_frame_sd_mm_median'],r['tr_final'],r['tr_osc_late']))
dead=[x for x in rows if x[5]==0];print('dead heads',len(dead),'weak among dead',sum(x[3] for x in dead),'weak total',sum(x[3] for x in rows))
print('weak not dead',[x[:3] for x in rows if x[3] and x[5]>0])
print('near-dead (1-5 ch)',[(x[0],round(x[2],1),x[5],round(x[8],3)) for x in rows if 0<x[5]<=5])
alive=[x for x in rows if x[5]>5];print('active channels range among others',min(x[5] for x in alive),max(x[5] for x in alive))
print('clean dead',min(x[2] for x in dead),max(x[2] for x in dead),'clean others',min(x[2] for x in rows if x[5]>0))
print('spearman active channels vs clean',stats.spearmanr([x[5] for x in rows],[x[2] for x in rows]))
json.dump(rows,open(B+'/probe_merged.json','w'),indent=0)
name={'C3':'A','H7':'B','H9co':'C','H10':'D'}
L=[r'\begin{tabular}{llccc}\toprule Cohort & Model (seed) & Clean $S$ (\%) & Active \texttt{conv3\_t} channels (of 128) & Within-frame SD of offsets (mm)\\\midrule']
for x in sorted(rows,key=lambda x:x[2]):
 if x[2]<90:
  v=x[0].split('_')[-2];sd=int(x[0][-1]);vn={'on':'ON','off':'OFF','lb':'$K{=}2$','rr':'robust $r$','co':'coord.-only'}[v]
  base={'C3':{'on':6300,'off':7300},'H7':{'on':6300,'off':7300,'lb':6300,'rr':6300},'H9co':{'co':6300},'H10':{'on':16300,'off':17300}}[x[1]][v]
  L.append(f"{name[x[1]]} & {vn} ({base+sd}) & {x[2]:.1f} & {x[5]} & {x[6]:.1f}\\\\")
L.append(r'\bottomrule\end{tabular}')
open('/tmp/claude-1000/r8work/src/tables/r8_probe.tex','w').write('\n'.join(L))
print('n other models >=90:',sum(x[2]>=90 for x in rows),'their active channels',min(x[5] for x in rows if x[2]>=90),max(x[5] for x in rows if x[2]>=90),'offset sd',min(x[6] for x in rows if x[2]>=90))
