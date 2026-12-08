"""Bounded durable queue, invoked by existing NAS Dagu tick. No cloud calls."""
import os,sys,json,time,subprocess,fcntl,hashlib,math,shlex
from pathlib import Path
R=Path(__file__).resolve().parent.parent
ENV='source ~/miniconda3/etc/profile.d/conda.sh && conda activate densefusion18 && export PYTHONUNBUFFERED=1 && '
def put(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def conditions():
 out=[('clean',{}),('gauss16',dict(PCPE_NOISE='gauss',PCPE_SIGMA='16'))]
 for name,med,mean,cap in [('phoxi',.30,3.28,19.9),('zed2',1.28,5.34,24.2),('kinect',2.83,13.97,69.3)]:
  mu=math.log(med);s=math.sqrt(2*math.log(mean/med));z=(math.log(cap)-mu)/s;F=lambda x:(1+math.erf(x/math.sqrt(2)))/2
  rms=mean**2/med;clipped=math.sqrt(math.exp(2*mu+2*s*s)*F(z-2*s)+cap*cap*(1-F(z)))
  het=dict(PCPE_NOISE='hetero',PCPE_LN_MU=str(mu),PCPE_LN_S=str(s))
  out += [('het_'+name,het),('gaussrms_'+name,dict(PCPE_NOISE='gauss',PCPE_SIGMA=str(rms))),('clip_'+name,dict(het,PCPE_LN_CLIP=str(cap))),('gaussclip_'+name,dict(PCPE_NOISE='gauss',PCPE_SIGMA=str(clipped))),('floor_'+name,dict(het,PCPE_DEPTH_FLOOR='1'))]
  if name in ('phoxi','kinect'):out.append(('repeatnoise_'+name,dict(het,PCPE_UNIQUE_PIXEL='0')))
 return out

def matrix():
 jobs=[]
 for s in range(1,6):
  for on in (1,0):
   run=('C3_on_s' if on else 'C3_off_s')+str(s);seed=(6300 if on else 7300)+s
   train='train_'+run
   jobs.append(dict(id=train,kind='train',deps=[],cmd=f'python {R}/scripts/train.py --run {run} --seed {seed} --on {on} --epochs 120',done=str(R/'runs'/run/'TRAIN_DONE.json')))
   for tag,env in conditions():
    for n in range(1,4):
     env=dict(env,PCPE_EVAL_SEED=str(900+n));t=f'{tag}_n{n}';envs=' '.join(f'{k}={shlex.quote(v)}' for k,v in env.items())
     jobs.append(dict(id=f'eval_{run}_{t}',kind='eval',deps=[train],cmd=f'{envs} python {R}/scripts/evaluate.py --run {run} --on {on} --tag {t}',done=str(R/'evals'/run/t/'summary.json')))
 return jobs

def validate(j):
 try:
  v=json.loads(Path(j['done']).read_text())
  if j['kind']=='train':return v['epochs']==120 and all(Path(R/'runs'/v['run']/f).exists() for f in ('best.pth','final.pth'))
  return v['complete_test'] and v['n']==13407 and len(v['geometry_check'])>=50 and hashlib.sha256(Path(j['done']).with_name('perframe.npz').read_bytes()).hexdigest()==v['data_sha256']
 except (OSError,KeyError,ValueError):return False

def alive(j):
 try:
  p=Path('/proc')/str(j['pid']);stat=(p/'stat').read_text().split();return stat[2]!='Z' and stat[21]==j['start_ticks']
 except (OSError,KeyError):return False

def tick():
 (R/'joblogs').mkdir(exist_ok=True);lk=(R/'.queue.lock').open('w');fcntl.flock(lk,fcntl.LOCK_EX)
 state=R/'jobs.json';jobs=json.loads(state.read_text()) if state.exists() else [dict(j,status='pending',attempts=0) for j in matrix()]
 for j in jobs:
  if j['status']=='running' and not alive(j):
   receipt=R/'joblogs'/(j['id']+f'.attempt{j["attempts"]}.exit')
   success=receipt.exists() and receipt.read_text().strip()=='0' and validate(j)
   j['status']='done' if success else ('pending' if j['attempts']<2 else 'failed')
  if j['status']=='pending' and validate(j):j['status']='done'
 running=sum(j['status']=='running' for j in jobs);byid={j['id']:j for j in jobs}
 if not (R/'STOP').exists() and not any(j['status']=='failed' for j in jobs):
  # Finish training before test evaluation; all outcomes retain fixed IDs.
  for j in sorted(jobs,key=lambda j:(j['kind']!='train',j['id'])):
   if running>=2:break
   if j['status']!='pending' or any(byid[d]['status']!='done' for d in j['deps']):continue
   free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).split()[0])
   if free<4200:break
   j['attempts']+=1;log=R/'joblogs'/(j['id']+f'.attempt{j["attempts"]}.log');receipt=log.with_suffix('.exit')
   cmd=ENV+j['cmd']+'; rc=$?; printf "%s" "$rc" > '+shlex.quote(str(receipt))+'; exit "$rc"'
   p=subprocess.Popen(['bash','-lc',cmd],stdout=log.open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
   j.update(status='running',pid=p.pid,start_ticks=(Path('/proc')/str(p.pid)/'stat').read_text().split()[21],started=time.strftime('%F %T'));running+=1
   put(state,jobs);break # one launch per tick, wait for allocation before next tick
 put(state,jobs)
 counts={s:sum(j['status']==s for j in jobs) for s in ('pending','running','done','failed')}
 status=dict(at=time.strftime('%F %T'),counts=counts,phase='experiment_failed' if counts['failed'] else ('experiments_done' if counts['done']==len(jobs) else 'experiments_running'),active=[j['id'] for j in jobs if j['status']=='running'],failed=[j['id'] for j in jobs if j['status']=='failed'],waiting_real_data=False)
 put(R/'status.json',status);print(json.dumps(status))
if __name__=='__main__':tick()
