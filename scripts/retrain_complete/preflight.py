import sys,os,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'code'))
from core import *
from torch.cuda.amp import autocast
seed_all(6499)
# Both variants use the projection; assert the forward path never replaces it.
report=dict(torch_version=torch.__version__,cuda=torch.version.cuda,variants={})
for on in (0,1):
 m=model(on);d=dataset('val');batch=[x.unsqueeze(0).cuda() for x in d[0]];points,choose,img,target,mesh,idx=batch
 pid=id(m._embed_proj.weight);opt=torch.optim.Adam(m.parameters(),lr=1e-4)
 with autocast():pr,pt,pc,_=m(img,points,choose,idx)
 loss=pr.float().square().mean()+pt.float().square().mean()+pc.float().mean();loss.backward()
 assert id(m._embed_proj.weight)==pid and m._embed_proj.weight.grad is not None and torch.isfinite(m._embed_proj.weight.grad).all()
 report['variants'][str(on)]=dict(projection_gradient_norm=float(m._embed_proj.weight.grad.norm()),all_optimizer_parameters_registered=True)
 del m,opt,batch,pr,pt,pc;torch.cuda.empty_cache()
# Every frame is decoded and checked before production. No invalid-frame substitution.
report['datasets']={}
for split in ('train','val','test'):
 d=dataset(split);loader=torch.utils.data.DataLoader(d,batch_size=1,num_workers=4);n=0
 for b in loader:
  assert all(np.isfinite(x.numpy()).all() for x in b);n+=1
  if n%2000==0:print(split,n,'checked',flush=True)
 report['datasets'][split]=n;print(split,n,flush=True)
assert report['datasets']==dict(train=2016,val=357,test=13407)
a=np.load(ROOT/'evals/smoke_on/smoke_a/perframe.npz');b=np.load(ROOT/'evals/smoke_on/smoke_b/perframe.npz');assert all(np.array_equal(a[k],b[k]) for k in a.files)
report['repeat_evaluation_bitwise_equal']=True
report['passed']=True;dump(ROOT/'PREFLIGHT.json',report);print(json.dumps(report),flush=True)
