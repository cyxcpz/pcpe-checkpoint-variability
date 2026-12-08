import sys,os,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'code'))
from core import *
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--on',type=int,required=True);p.add_argument('--tag',required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
seed_all(int(os.environ.get('PCPE_EVAL_SEED','901')))
m=model(a.on);ck=ROOT/'runs'/a.run/'best.pth';m.load_state_dict(torch.load(ck,map_location='cpu'),strict=True);m.eval()
d=dataset('test');loader=torch.utils.data.DataLoader(d,batch_size=1,num_workers=2);out=ROOT/'evals'/a.run/a.tag;out.mkdir(parents=True,exist_ok=True)
errs=[];obs=[];frames=[];audit={};t0=time.time()
with torch.no_grad():
 for k,batch in enumerate(loader):
  points,choose,img,target,mesh,idx=[x.cuda() for x in batch];pr,pt,pc,_=m(img,points,choose,idx);e,q,t=geometry(pr,pt,pc,points,target,mesh,idx)
  errs.append(float(e));obs.append(d.list_obj[k]);frames.append(d.list_rank[k])
  if k%257==0 or (int(idx[0]) in (7,8) and not any(v['obj']==obs[-1] for v in audit.values())):
   audit[str(k)]=dict(obj=obs[-1],frame=frames[-1],q=q[0].cpu().numpy(),t=t[0].cpu().numpy(),mesh=mesh[0].cpu().numpy(),target=target[0].cpu().numpy(),error=errs[-1])
  if k%1000==0:print(a.run,a.tag,k,len(d),flush=True)
  if a.limit and k+1>=a.limit:break
np.savez_compressed(out/'perframe.npz',error_m=np.array(errs),obj=np.array(obs),frame=np.array(frames))
# Independent double-precision SciPy geometry check on frozen systematic samples + symmetry.
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
check=[]
for k,v in audit.items():
 q=v['q'].astype(float);q=q/np.linalg.norm(q);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();pred=v['mesh'].astype(float)@R.T+v['t'].astype(float)
 independent=cKDTree(v['target'].astype(float)).query(pred)[0].mean() if v['obj'] in (10,11) else np.linalg.norm(pred-v['target'],axis=1).mean()
 delta=abs(independent-v['error']);assert delta<2e-6,(k,delta)
 check.append(dict(index=int(k),obj=v['obj'],error_m=v['error'],independent_error_m=float(independent),delta_m=float(delta)))
np.savez_compressed(out/'geometry_audit.npz',**{f'{k}_{field}':v[field] for k,v in audit.items() for field in ('q','t','mesh','target')})
summary=metrics(errs,obs);summary.update(checkpoint_sha256=sha(ck),data_sha256=sha(out/'perframe.npz'),geometry_check=check,split_sha256=sha(ROOT/'split.json'),run=a.run,tag=a.tag,elapsed_seconds=time.time()-t0,noise_env={k:v for k,v in os.environ.items() if k.startswith('PCPE_')},complete_test=not a.limit and len(errs)==len(d))
dump(out/'summary.json',summary);print(json.dumps(summary)[:1000],flush=True)
