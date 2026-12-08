"""R8 (2026-11-30) inference-only BatchNorm diagnostic. No parameter is trained.
Mode 'stored': standard eval (running BN statistics). Mode 'perframe': BN layers use the statistics of the
current frame's crop (as during batch-1 training), dropout off. Mode 'recal': BN running statistics re-estimated
by a forward pass over the 2016 training frames (cumulative average, no gradient), then standard eval.
Clean test frames, every 5th frame (2682 frames), inference seed 901."""
import sys,os,argparse,json,time
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--runs',required=True);ap.add_argument('--run',required=True);ap.add_argument('--out',required=True);ap.add_argument('--variant',default='');a=ap.parse_args()
ROOT=Path(a.root);sys.path.insert(0,str(ROOT/'code'));sys.path.insert(0,str(ROOT/'scripts'))
os.environ['PCPE_EVAL_SEED']='901'
if a.variant: os.environ['H7_VARIANT']=a.variant
from core import *
if a.variant:
 import variant,core as _c;model=_c.model
on=1 if ('_on_' in a.run or '_rr_' in a.run) else 0
seed_all(901)
m=model(on);m.load_state_dict(torch.load(Path(a.runs)/a.run/'best.pth',map_location='cpu'),strict=True)
bns=[x for x in m.modules() if isinstance(x,torch.nn.modules.batchnorm._BatchNorm)]
d=dataset('test');idx=list(range(0,len(d),5));sub=torch.utils.data.Subset(d,idx)
info=__import__('yaml').safe_load(open(DATA/'models/models_info.yml'))
def run_eval(mode):
 m.eval()
 if mode=='perframe':
  for b in bns:b.train();b.momentum=0.0
 errs=[];objs=[]
 with torch.no_grad():
  for k,batch in enumerate(torch.utils.data.DataLoader(sub,batch_size=1,num_workers=4)):
   points,choose,img,target,mesh,ix=[x.cuda() for x in batch];pr,pt,pc,_=m(img,points,choose,ix)
   e,_,_=geometry(pr,pt,pc,points,target,mesh,ix);errs.append(float(e[0]));objs.append(d.list_obj[idx[k]])
 return metrics(errs,objs)
res={'run':a.run,'n_bn_layers':len(bns)}
t0=time.time()
res['stored']=run_eval('stored')
sd={k:v.clone() for k,v in m.state_dict().items()}
res['perframe']=run_eval('perframe')
m.load_state_dict(sd)
# recalibrate running statistics on training frames (forward only)
for b in bns:b.reset_running_stats();b.momentum=None
m.eval()
for b in bns:b.train()
tr=dataset('train')
with torch.no_grad():
 for k,batch in enumerate(torch.utils.data.DataLoader(tr,batch_size=1,num_workers=4,shuffle=False)):
  points,choose,img,target,mesh,ix=[x.cuda() for x in batch];m(img,points,choose,ix)
res['recal']=run_eval('recal')
# divergence of stored vs recalibrated running stats
import numpy as np
dv=[];
for (k,v) in sd.items():
 if k.endswith('running_var'):
  rv=m.state_dict()[k];dv.append(float((torch.log(v.clamp_min(1e-8))-torch.log(rv.clamp_min(1e-8))).abs().mean()))
res['mean_abs_log_var_ratio_stored_vs_recal']=float(np.mean(dv));res['max_layer_abs_log_var_ratio']=float(np.max(dv))
res['elapsed_s']=time.time()-t0
Path(a.out).mkdir(parents=True,exist_ok=True);(Path(a.out)/f'{a.run}.json').write_text(json.dumps(res,indent=1))
print(a.run,{k:round(res[k]['success_pct'],2) for k in ('stored','perframe','recal')},round(res['mean_abs_log_var_ratio_stored_vs_recal'],3),flush=True)
