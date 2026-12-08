from pathlib import Path
import subprocess,os,json,time,concurrent.futures
P=Path(__file__).resolve().parent;PY=Path.home()/'miniconda3/envs/ml/bin/python'
def state(x):
 x['updated_at']=time.time();f=P/'followup_status.json';q=f.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(f)
def job(t):
 r,c,n,s=t;tag=f'{c}_n{n}';done=P/f'evals/{r}/{tag}/summary.json'
 if done.exists():return
 env=os.environ.copy();env.update(H7_VARIANT='on',PCPE_EVAL_SEED=str(900+n),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 if s is not None:env.update(PCPE_NOISE='gauss',PCPE_SIGMA=str(s))
 with (P/'logs'/f'followup_{r}_{tag}.log').open('w') as f:
  p=subprocess.run([str(PY),'scripts/run_eval.py','--run',r,'--on','1','--tag',tag],cwd=P,env=env,stdout=f,stderr=subprocess.STDOUT)
 assert p.returncode==0 and done.exists(),(t,p.returncode)
try:
 jobs=[]
 # Main noise level first, then repeated clean/16 sensitivity.
 for c,s in [('gaussrms_phoxi',35.86133333333333),('clean',None),('gauss16',16)]:
  for n in [1,2,3]:
   if c!='gaussrms_phoxi' and n==1:continue
   for i in range(1,6):
    for v in ['control','loww']:jobs.append((f'H11_{v}_s{i}',c,n,s))
 for k in range(0,len(jobs),4):
  state(dict(state='running',completed=k,total=len(jobs),batch=jobs[k:k+4]))
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(job,jobs[k:k+4]))
 state(dict(state='complete',completed=len(jobs),total=len(jobs)))
except Exception as e:
 state(dict(state='failed',error=repr(e)));raise
