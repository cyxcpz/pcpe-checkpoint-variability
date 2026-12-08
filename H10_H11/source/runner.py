from pathlib import Path
import os,sys,json,time,subprocess,concurrent.futures,hashlib
P=Path(__file__).resolve().parent;PY=Path.home()/'miniconda3/envs/ml/bin/python';START=time.time()
(P/'logs').mkdir(exist_ok=True);(P/'results').mkdir(exist_ok=True)
BASE=os.environ.copy();BASE.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONUNBUFFERED='1')
def write(name,x):
 q=P/name;t=q.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(q)
def job(j):
 name,argv,env,done=j
 if (P/done).exists():return {'job':name,'state':'already_done'}
 e=BASE.copy();e.update(env)
 with (P/'logs'/f'{name}.log').open('a') as log:
  ret=subprocess.run([str(PY)]+argv,cwd=P,env=e,stdout=log,stderr=subprocess.STDOUT).returncode
 if ret or not (P/done).exists():raise RuntimeError(f'{name}: exit={ret}, completion marker={done}')
 return {'job':name,'state':'completed'}
def phase(name,jobs):
 write('status.json',{'state':'running','phase':name,'started_at':START,'updated_at':time.time(),'jobs':len(jobs),'parallel':2})
 # At most 2 jobs dispatched at once; never start next batch after an error.
 for i in range(0,len(jobs),2):
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
   results=list(ex.map(job,jobs[i:i+2]))
  with (P/'events.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'phase':name,'results':results})+'\n')
  write('status.json',{'state':'running','phase':name,'completed':min(i+2,len(jobs)),'total':len(jobs),'started_at':START,'updated_at':time.time()})
try:
 J=[]
 for i in range(1,6):
  for v,base in [('on',16300),('off',17300)]:
   r=f'H10_{v}_s{i}';J.append((r,['scripts/run_train.py','--run',r,'--seed',str(base+i),'--on',str(int(v=='on')),'--epochs','120'],{'H7_VARIANT':v},f'runs/{r}/TRAIN_DONE.json'))
 phase('H10_new_seed_training',J)
 J=[]
 for i in range(1,6):
  for v in ['on','off']:
   r=f'H10_{v}_s{i}'
   for n in [1,2,3]:
    for c,s in [('clean',None),('gauss16',16),('gaussclip_kinect',18.798127793391185),('gaussrms_zed2',22.2778125),('gaussrms_phoxi',35.86133333333333),('gaussrms_kinect',68.96144876325089)]:
     tag=f'{c}_n{n}';e={'H7_VARIANT':v,'PCPE_EVAL_SEED':str(900+n)}
     if s is not None:e.update(PCPE_NOISE='gauss',PCPE_SIGMA=str(s))
     J.append((r+'_'+tag,['scripts/run_eval.py','--run',r,'--on',str(int(v=='on')),'--tag',tag],e,f'evals/{r}/{tag}/summary.json'))
 phase('H10_full_test_evaluation',J)
 J=[]
 for i in range(1,6):
  for v,w in [('control',.015),('loww',.003)]:
   r=f'H11_{v}_s{i}';J.append((r,['scripts/run_head.py','--run',r,'--seed',str(26300+i),'--on','1','--epochs','10'],{'H7_VARIANT':'on','H11_SOURCE':str(P/f'runs/H10_on_s{i}/best.pth'),'H11_WEIGHT':str(w)},f'runs/{r}/TRAIN_DONE.json'))
 phase('H11_frozen_candidates_head_training',J)
 J=[]
 for i in range(1,6):
  for v in ['control','loww']:
   r=f'H11_{v}_s{i}'
   for c,s in [('clean',None),('gauss16',16)]:
    e={'H7_VARIANT':'on','PCPE_EVAL_SEED':'901'}
    if s is not None:e.update(PCPE_NOISE='gauss',PCPE_SIGMA=str(s))
    J.append((r+'_'+c,['scripts/mech_eval_h8.py','--run',r,'--tag',c,'--out',str(P/'mechanism')],e,f'mechanism/{r}/{c}/summary.json'))
 phase('H11_full_candidate_evaluation',J)
 ret=subprocess.run([str(PY),'analyze.py'],cwd=P,env=BASE,stdout=(P/'logs/analysis.log').open('w'),stderr=subprocess.STDOUT).returncode
 if ret:raise RuntimeError('analysis failed; see logs/analysis.log')
 write('status.json',{'state':'complete','updated_at':time.time(),'started_at':START,'results':'results/final.json'})
except Exception as e:
 write('status.json',{'state':'failed','error':repr(e),'updated_at':time.time(),'started_at':START});raise
