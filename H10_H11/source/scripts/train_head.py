import sys,os,json,time,argparse,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'code'))
from core import *
from lib.loss import Loss
from torch.cuda.amp import autocast,GradScaler
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--on',type=int,required=True);p.add_argument('--epochs',type=int,default=120);p.add_argument('--smoke',action='store_true');a=p.parse_args()
assert a.run.startswith('smoke_') == a.smoke, 'smoke/production run names must be separate'
out=ROOT/'runs'/a.run;out.mkdir(parents=True,exist_ok=True)
identity=dict(protocol_sha256=sha(ROOT/'PROTOCOL.txt'),run=a.run,seed=a.seed,on=a.on,epochs=a.epochs,smoke=a.smoke,precision_protocol='C3_full_fp32_no_amp',split_sha256=sha(ROOT/'split.json'))
seed_all(a.seed);m=model(a.on)
source=Path(os.environ['H11_SOURCE']);m.load_state_dict(torch.load(source,map_location='cpu',weights_only=False),strict=True)
HEAD=('conv1_c.','conv2_c.','conv3_c.','conv4_c.')
for param in m.parameters():param.requires_grad_(False)
seed_all(a.seed)
for name in ('conv1_c','conv2_c','conv3_c','conv4_c'):
 layer=getattr(m,name);layer.reset_parameters()
 for param in layer.parameters():param.requires_grad_(True)
def frozen_hash():
 digest=hashlib.sha256()
 for name,t in m.state_dict().items():
  if not name.startswith(HEAD):digest.update(name.encode());digest.update(t.detach().cpu().contiguous().numpy().tobytes())
 return digest.hexdigest()
frozen_before=frozen_hash();head_before=m.conv4_c.weight.detach().clone()
identity.update(confidence_weight=float(os.environ['H11_WEIGHT']),source_sha256=sha(source),frozen_sha256=frozen_before)
opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-4);sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda epoch:1.0);scaler=GradScaler(enabled=False)
assert {id(x) for x in m.parameters() if x.requires_grad}=={id(x) for g in opt.param_groups for x in g['params'] if x.requires_grad}
d=dataset('train');v=dataset('val');loader=torch.utils.data.DataLoader(d,batch_size=1,shuffle=True,num_workers=2,pin_memory=True);vl=torch.utils.data.DataLoader(v,batch_size=1,num_workers=2)
crit=Loss(d.get_num_points_mesh(),d.get_sym_list());best=float('inf');start=0
if (out/'last.pth').exists():
 import inspect
 kwargs={'weights_only':False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
 c=torch.load(out/'last.pth',**kwargs);assert c['identity']==identity, 'resume identity mismatch'
 m.load_state_dict(c['model'],strict=True);opt.load_state_dict(c['optimizer']);sch.load_state_dict(c['scheduler']);scaler.load_state_dict(c['scaler']);start=c['epoch']+1;best=c['best'];torch.set_rng_state(c['torch_rng']);np.random.set_state(c['np_rng']);random.setstate(c['py_rng']);torch.cuda.set_rng_state_all(c['cuda_rng'])
# Recover an interrupted append without inventing or duplicating completed epochs.
if (out/'history.jsonl').exists():
 rows=[json.loads(x) for x in (out/'history.jsonl').read_text().splitlines() if x.strip()]
 committed=[x for x in rows if x['epoch']<start]
 if len(committed)!=len(rows):
  (out/('history.recovery.'+str(time.time_ns())+'.jsonl')).write_text((out/'history.jsonl').read_text())
  (out/'history.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in committed))
initial=m._embed_proj.weight.detach().clone();t0=time.time()
for epoch in range(start,a.epochs):
 m.eval();opt.zero_grad();losses=[];updates=0;skipped_updates=0;steps=0
 for rep in range(2):
  for data in loader:
   points,choose,img,target,mesh,idx=[x.cuda(non_blocking=True) for x in data]
   # C3: no autocast; PSP decoder activations reach ~6e4 and overflow FP16.
   pr,pt,pc,emb=m(img,points,choose,idx)
   # FP32 loss: avoid autocast affecting nearest-neighbour matching.
   loss,dis,_,_=crit(pr.float(),pt.float(),pc.float(),target,mesh,idx,points,float(os.environ['H11_WEIGHT']),False)
   if not torch.isfinite(loss):
    torch.save(dict(model=m.state_dict(),data=[x.cpu() for x in data],epoch=epoch,rep=rep,step=steps),out/('failure_'+str(time.time_ns())+'.pth'))
    raise RuntimeError('nonfinite training loss; failure state preserved')
   scaler.scale(loss/4).backward();steps+=1;losses.append(float(dis.detach()))
   if steps%4==0:
    scaler.unscale_(opt);gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    if not torch.isfinite(gn):
     torch.save(dict(model=m.state_dict(),data=[x.cpu() for x in data],epoch=epoch,rep=rep,step=steps),out/('failure_grad_'+str(time.time_ns())+'.pth'));raise RuntimeError('nonfinite gradient; failure state preserved')
    old_scale=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad();skipped=int(scaler.get_scale()<old_scale);skipped_updates+=skipped;updates+=1-skipped
   if a.smoke and steps>=8:break
  if a.smoke:break
 if steps%4:
  scaler.unscale_(opt)
  for param in m.parameters():
   if param.grad is not None:param.grad.mul_(4/(steps%4))
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.);old_scale=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad();skipped=int(scaler.get_scale()<old_scale);skipped_updates+=skipped;updates+=1-skipped
 val=None
 if (epoch+1)%5==0 or epoch==a.epochs-1 or a.smoke:
  m.eval();errors=[];objects=[]
  with torch.no_grad():
   for k,data in enumerate(vl):
    points,choose,img,target,mesh,idx=[x.cuda() for x in data];pr,pt,pc,_=m(img,points,choose,idx);e,_,_=geometry(pr,pt,pc,points,target,mesh,idx);errors.extend(e.cpu().tolist());objects.append(v.list_obj[k])
    if a.smoke and k>=7:break
  val=metrics(errors,objects)
  if val['mean_mm']<best:
   best=val['mean_mm'];torch.save(m.state_dict(),out/'best.tmp');(out/'best.tmp').replace(out/'best.pth');dump(out/'best.json',dict(epoch=epoch,validation=val,selection='minimum validation mean ADD(-S), never test',checkpoint_sha256=sha(out/'best.pth')))
 sch.step()
 row=dict(epoch=epoch,train_mean_mm=float(np.mean(losses)*1000),validation=val,updates=updates,skipped_updates=skipped_updates,elapsed_seconds=time.time()-t0,projection_max_change=float((m._embed_proj.weight-initial).abs().max().detach()))
 with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 state=dict(identity=identity,epoch=epoch,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),scaler=scaler.state_dict(),best=best,torch_rng=torch.get_rng_state(),np_rng=np.random.get_state(),py_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all())
 torch.save(state,out/'last.tmp');(out/'last.tmp').replace(out/'last.pth')
 print(json.dumps(row),flush=True)
 if a.smoke:break
assert frozen_hash()==frozen_before, 'hypothesis generator mutated'
assert float((m.conv4_c.weight-head_before).abs().max())>0 or start==a.epochs, 'confidence head did not train'
if not a.smoke:
 torch.save(m.state_dict(),out/'final.pth');dump(out/'TRAIN_DONE.json',dict(run=a.run,seed=a.seed,on=a.on,epochs=a.epochs,split_sha256=sha(ROOT/'split.json'),best_sha256=sha(out/'best.pth'),final_sha256=sha(out/'final.pth'),test_used_for_selection=False))
else:dump(out/'SMOKE_DONE.json',row if start<a.epochs else dict(resume_completed=True,identity=identity))

# H11 fixed final-epoch selection overrides validation-selected intermediate best.
if not a.smoke:
 import shutil
 shutil.copy2(out/'final.pth',out/'best.pth')
 dump(out/'best.json',dict(epoch=a.epochs-1,selection='fixed final H11 epoch, not validation/test selected',checkpoint_sha256=sha(out/'best.pth')))
 done=json.loads((out/'TRAIN_DONE.json').read_text());done.update(best_sha256=sha(out/'best.pth'),frozen_parameters_unchanged=True,identity=identity);dump(out/'TRAIN_DONE.json',done)
