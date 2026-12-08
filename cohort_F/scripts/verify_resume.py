import sys,json,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'code'))
from core import *
from lib.loss import Loss
from torch.cuda.amp import autocast,GradScaler
p=ROOT/'runs/pilot_off_s3/last.pth';c=torch.load(p)
assert c['epoch']==1 and c['identity']['precision_protocol']=='C2_fp32_adaptive_pool'
m=model(0);m.load_state_dict(c['model'],strict=True)
opt=torch.optim.Adam(m.parameters(),lr=1e-4);opt.load_state_dict(c['optimizer'])
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=2,eta_min=1e-5);sch.load_state_dict(c['scheduler']);scaler=GradScaler();scaler.load_state_dict(c['scaler'])
torch.set_rng_state(c['torch_rng']);np.random.set_state(c['np_rng']);random.setstate(c['py_rng']);torch.cuda.set_rng_state_all(c['cuda_rng'])
# Use the independently captured training failure sample, never test data.
b=torch.load(ROOT.parent/'pcpe_sensors_autonomous_20261023/diagnostics/diagnostic_off_s3/failure.pth')['data']
points,choose,img,target,mesh,idx=[x.cuda() for x in b];m.train();opt.zero_grad();before=m._embed_proj.weight.detach().clone()
with autocast():pr,pt,pc,_=m(img,points,choose,idx)
loss,dis,_,_=Loss(500,[7,8])(pr.float(),pt.float(),pc.float(),target,mesh,idx,points,.015,False)
assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt)
assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);scaler.step(opt);scaler.update()
delta=float((m._embed_proj.weight-before).abs().max());assert delta>0
assert {id(x) for x in m.parameters() if x.requires_grad}=={id(x) for g in opt.param_groups for x in g['params'] if x.requires_grad}
dump(ROOT/'validation/resume.json',dict(passed=True,checkpoint_sha256=sha(p),epoch_restored=c['epoch'],loss=float(loss),projection_update=delta,optimizer_restored=True,scheduler_restored=True,scaler_restored=True,rng_restored=True,production_checkpoint_unchanged=True))
print('RESUME_PASS',delta)
