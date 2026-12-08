import sys,json,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'code'))
from core import *
from lib.loss import Loss
from torch.cuda.amp import autocast
c=torch.load(ROOT.parent/'pcpe_sensors_autonomous_20261023/diagnostics/diagnostic_off_s3/failure.pth')
points,choose,img,target,mesh,idx=[x.cuda() for x in c['data']]
crit=Loss(500,[7,8]);reports=[]
for mode in ('fp16','fp32'):
 seed_all(1901);m=model(0);m.load_state_dict(c['model']);m.train();bad=[]
 def hook(name):
  def f(mod,inp,out):
   tensors=[out] if torch.is_tensor(out) else [x for x in out if torch.is_tensor(x)] if isinstance(out,(tuple,list)) else []
   if any(not torch.isfinite(t).all() for t in tensors):
    bad.append(dict(module=name,inputs=[dict(dtype=str(t.dtype),finite=bool(torch.isfinite(t).all()),maxabs=float(t.abs().max())) for t in inp if torch.is_tensor(t)]))
  return f
 for name,mod in m.named_modules():mod.register_forward_hook(hook(name))
 with autocast(enabled=mode!='fp32',dtype=torch.bfloat16 if mode=='bf16' else torch.float16):pr,pt,pc,_=m(img,points,choose,idx)
 loss,dis,_,_=crit(pr.float(),pt.float(),pc.float(),target,mesh,idx,points,.015,False)
 report=dict(mode=mode,loss=float(loss.detach()),first_nonfinite=bad[:6])
 if torch.isfinite(loss):
  loss.backward();report['nonfinite_gradients']=[n for n,p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
 reports.append(report);del m
 torch.cuda.empty_cache()
assert all(not r['first_nonfinite'] and not r['nonfinite_gradients'] for r in reports)
dump(ROOT/'validation/failure_replay.json',reports);print(json.dumps(reports,indent=2))

from lib.pspnet import FP32AdaptiveAvgPool2d
pool_reports=[]
for size in (1,2,3,6):
 x=torch.full((1,2,30,30),565.,device='cuda',dtype=torch.float16,requires_grad=True)
 y=FP32AdaptiveAvgPool2d((size,size))(x)
 ref=torch.nn.functional.adaptive_avg_pool2d(x.double(),(size,size))
 assert torch.isfinite(y).all() and torch.equal(y.double(),ref)
 y.float().sum().backward();assert torch.isfinite(x.grad).all()
 pool_reports.append(dict(size=size,finite=True,reference_exact=True,gradient_finite=True))
dump(ROOT/'validation/pooling_regression.json',pool_reports)
