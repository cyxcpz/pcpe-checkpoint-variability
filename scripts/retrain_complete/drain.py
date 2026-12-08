import fcntl,subprocess,time,json,sys
from pathlib import Path
R=Path(__file__).resolve().parent.parent
lock=(R/'.drain.lock').open('w')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:sys.exit(0)
while not (R/'STOP').exists():
 p=subprocess.run([sys.executable,str(R/'scripts/experiment_queue.py')]);
 if p.returncode:sys.exit(p.returncode)
 s=json.loads((R/'status.json').read_text())
 if s['phase']=='experiment_failed':sys.exit(2)
 if s['phase']=='experiments_done':
  if not (R/'results/VERIFIED.json').exists():
   attempt_file=R/'analysis_attempts.json'
   attempts=json.loads(attempt_file.read_text())['attempts'] if attempt_file.exists() else 0
   if attempts>=2:sys.exit(3)
   attempt_file.write_text(json.dumps(dict(attempts=attempts+1)))
   p=subprocess.run(['bash','-lc','source ~/miniconda3/etc/profile.d/conda.sh && conda activate densefusion18 && python '+str(R/'scripts/analyze.py')]);sys.exit(p.returncode)
  sys.exit(0)
 time.sleep(20)
