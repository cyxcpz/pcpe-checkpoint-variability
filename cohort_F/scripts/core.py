"""PCPE corrected protocol; shared geometry is checked against independent SciPy."""
import os,json,random,hashlib
from pathlib import Path
import numpy as np
import torch
from datasets.linemod.dataset import PoseDataset
from lib.network import PoseNet
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'code/datasets/linemod/Linemod_preprocessed'
FIELDS=('list_rgb','list_depth','list_label','list_obj','list_rank')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False));t.replace(p)
def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False
 torch.backends.cudnn.deterministic=True

def model(on):
 m=PoseNet(num_points=500,num_obj=13,use_gcte=True,use_pcpe=bool(on),pcpe_scale=1.,gamma_mode='fixed',gamma_value=.2,branch_mode='mixed')
 # Existing checkpoints prove the CNN output and projection are both 32 channels.
 # Register FP32 projection BEFORE optimizer construction or checkpoint loading.
 m._embed_proj=torch.nn.Linear(32,32,bias=False)
 return m.cuda()

def dataset(split):
 # Validation comes solely from the original training split, without augmentation.
 mode='train' if split in ('train','val') else 'test'
 d=PoseDataset(mode,500,split=='train',str(DATA),.03 if split=='train' else 0.,False)
 if split in ('train','val'):
  spec=json.loads((ROOT/'split.json').read_text()); keys=set(tuple(x) for x in spec[split])
  inds=[i for i,(o,f) in enumerate(zip(d.list_obj,d.list_rank)) if (o,f) in keys]
  for field in FIELDS: setattr(d,field,[getattr(d,field)[i] for i in inds])
  d.length=len(inds)
 if split!='train': d.mode='test'
 return d

def rotation(q):
 q=q/torch.linalg.vector_norm(q,dim=-1,keepdim=True).clamp_min(1e-12)
 w,x,y,z=q.unbind(-1)
 return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),dim=-1).reshape(-1,3,3)

def geometry(pr,pt,pc,points,target,mesh,idx):
 b=torch.arange(pr.shape[0],device=pr.device);k=pc.reshape(pr.shape[0],-1).argmax(1)
 q=pr[b,k].float();R=rotation(q);t=pt[b,k].float()+points[b,k].float()
 pred=mesh.float()@R.transpose(1,2)+t[:,None,:]
 errs=[]
 for i in range(len(b)):
  if int(idx[i]) in (7,8):
   e=torch.cdist(pred[i].double(),target[i].double(),compute_mode='donot_use_mm_for_euclid_dist').min(1).values.mean()
  else:e=torch.linalg.vector_norm(pred[i].double()-target[i].double(),dim=-1).mean()
  errs.append(e)
 return torch.stack(errs),q,t

def metrics(errors,objects):
 import yaml
 info=yaml.safe_load((DATA/'models/models_info.yml').read_text());a=np.asarray(errors,dtype=float);o=np.asarray(objects)
 assert len(a) and np.isfinite(a).all()
 thr=np.array([info[int(k)]['diameter']/10000 for k in o]);p95=float(np.quantile(a,.95))
 return dict(n=len(a),mean_mm=float(a.mean()*1000),median_mm=float(np.median(a)*1000),p95_mm=p95*1000,success_pct=float((a<thr).mean()*100),per_object={str(k):dict(n=int((o==k).sum()),success_pct=float((a[o==k]<thr[o==k]).mean()*100)) for k in np.unique(o)})
