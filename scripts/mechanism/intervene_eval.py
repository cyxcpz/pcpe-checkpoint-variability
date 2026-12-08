"""H6 inference-time interventions on ON checkpoints. Patches gcte_lite at runtime; source untouched."""
import sys,os,argparse,time,json,math
from pathlib import Path
SRC=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
sys.path.insert(0,str(SRC/'code'));sys.path.insert(0,str(SRC/'scripts'))
import torch
import lib.fusion.gcte_lite as G
from core import *
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--mode',choices=['robust_radius','band_trunc'],required=True);p.add_argument('--tag',required=True);p.add_argument('--c',type=float,default=0);p.add_argument('--out',required=True);a=p.parse_args()
if a.mode=='robust_radius':
  def norm(pts,eps=1e-6):
    c=pts.mean(dim=1,keepdim=True);pc=pts-c;n=pc.norm(dim=-1)
    r=a.c*n.median(dim=1,keepdim=True).values.unsqueeze(-1)+eps
    return pc/r
  G.normalize_points_unit_sphere=norm
else:
  def fwd(self,xyz_unit):
    B,N,_=xyz_unit.shape;k=torch.arange(self.fourier_dim,device=xyz_unit.device,dtype=xyz_unit.dtype);freqs=(2.0**k)*math.pi
    x=xyz_unit.unsqueeze(-1)*freqs.view(1,1,1,-1);keep=(k<2).to(x.dtype).view(1,1,1,-1)
    sin=(torch.sin(x)*keep).reshape(B,N,-1);cos=(torch.cos(x)*keep).reshape(B,N,-1)
    return self.proj(torch.cat([xyz_unit,sin,cos],dim=-1))
  G.PCPositionalEncoding.forward=fwd
seed_all(int(os.environ.get('PCPE_EVAL_SEED','901')))
m=model(1);ck=SRC/'runs'/a.run/'best.pth';m.load_state_dict(torch.load(ck,map_location='cpu'),strict=True);m.eval()
d=dataset('test');L=torch.utils.data.DataLoader(d,batch_size=1,num_workers=4);out=Path(a.out)/a.run/a.tag;out.mkdir(parents=True,exist_ok=True)
errs=[];obs=[];t0=time.time()
with torch.no_grad():
  for k,b in enumerate(L):
    points,choose,img,target,mesh,idx=[x.cuda() for x in b];pr,pt,pc,_=m(img,points,choose,idx);e,q,t=geometry(pr,pt,pc,points,target,mesh,idx)
    errs.append(float(e));obs.append(d.list_obj[k])
np.savez_compressed(out/'perframe.npz',error_m=np.array(errs),obj=np.array(obs))
s=metrics(errs,obs);s.update(run=a.run,mode=a.mode,c=a.c,tag=a.tag,noise_env={k:v for k,v in os.environ.items() if k.startswith('PCPE_')},elapsed_seconds=time.time()-t0)
dump(out/'summary.json',s);print(a.run,a.tag,round(s['mean_mm'],3),round(s['success_pct'],3),flush=True)
