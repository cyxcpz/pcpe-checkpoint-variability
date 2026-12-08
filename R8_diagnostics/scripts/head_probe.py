"""R8 task 2 (inference only): probe translation/rotation/confidence head activity.
For each model: fraction of channels of conv1_t..conv3_t (and _r, _c) that are ever positive (post-ReLU active) over
200 evenly spaced clean test frames, and the within-frame SD of the predicted translation offsets (mm)."""
import sys,os,argparse,json
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--runs',required=True);ap.add_argument('--out',required=True);ap.add_argument('--variant',default='');ap.add_argument('names',nargs='+');a=ap.parse_args()
ROOT=Path(a.root);sys.path.insert(0,str(ROOT/'code'));sys.path.insert(0,str(ROOT/'scripts'))
os.environ['PCPE_EVAL_SEED']='901'
if a.variant: os.environ['H7_VARIANT']=a.variant
from core import *
if a.variant:
 import variant,core as _c;model=_c.model
import numpy as np
d=dataset('test');idx=np.linspace(0,len(d)-1,200).round().astype(int).tolist();sub=torch.utils.data.Subset(d,idx)
res={}
for name in a.names:
 on=1 if ('_on_' in name or '_rr_' in name) else 0
 if a.variant=='' and ('_lb_' in name or '_co_' in name): raise SystemExit('variant needed')
 seed_all(901);m=model(on);m.load_state_dict(torch.load(Path(a.runs)/name/'best.pth',map_location='cpu'),strict=True);m.eval()
 acts={};hs=[]
 for L in ['conv1_t','conv2_t','conv3_t','conv1_r','conv2_r','conv3_r','conv1_c','conv2_c','conv3_c']:
  mod=getattr(m,L);acts[L]=torch.zeros(mod.out_channels,dtype=torch.bool,device='cuda')
  hs.append(mod.register_forward_hook(lambda mm,i,o,L=L:acts.__setitem__(L,acts[L]|(o[0]>0).any(-1))))
 sds=[];succ=[]
 with torch.no_grad():
  for k,batch in enumerate(torch.utils.data.DataLoader(sub,batch_size=1,num_workers=4)):
   points,choose,img,target,mesh,ix=[x.cuda() for x in batch];pr,pt,pc,_=m(img,points,choose,ix)
   sds.append(float(pt[0].float().std(0).norm())*1000)
 for h in hs:h.remove()
 r={L:float(v.float().mean()) for L,v in acts.items()};r['offset_within_frame_sd_mm_median']=float(np.median(sds));res[name]=r
 print(name,{k:round(v,3) for k,v in r.items()},flush=True)
Path(a.out).mkdir(parents=True,exist_ok=True)
fn=Path(a.out)/('probe_'+a.names[0]+'.json');fn.write_text(json.dumps(res,indent=1))
