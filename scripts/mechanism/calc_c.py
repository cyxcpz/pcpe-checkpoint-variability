import sys,os,json
from pathlib import Path
SRC=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025');sys.path.insert(0,str(SRC/'code'));sys.path.insert(0,str(SRC/'scripts'))
os.environ['PCPE_EVAL_SEED']='901';os.environ.pop('PCPE_NOISE',None)
import numpy as np,torch
from core import dataset
d=dataset('test');L=torch.utils.data.DataLoader(d,batch_size=1,num_workers=4);rat=[]
for b in L:
  x=b[0][0].numpy();n=np.linalg.norm(x-x.mean(0),axis=1);rat.append(n.max()/np.median(n))
c=float(np.median(rat));Path('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122/analysis/c_radius.json').write_text(json.dumps(dict(c=c,q05=float(np.quantile(rat,.05)),q95=float(np.quantile(rat,.95)),n=len(rat))));print(c)
