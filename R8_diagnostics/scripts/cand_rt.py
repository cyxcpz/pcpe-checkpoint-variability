"""R8 (2026-11-30) forward-inference-only candidate dump for C3 models.
Same checkpoints/code/data/seeds as mech_eval.py; additionally saves every per-point pose hypothesis
(quaternion, absolute translation), ground-truth pose, the 500 sampled model points and FP32 confidences,
so rotation/translation error, spread and bias of the candidate cloud can be analysed. No training."""
import sys,os,argparse,time,json,zlib
from pathlib import Path
SRC=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
sys.path.insert(0,str(SRC/'code'));sys.path.insert(0,str(SRC/'scripts'))
from core import *
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--tag',required=True);p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
on=1 if '_on_' in a.run else 0
seed_all(int(os.environ.get('PCPE_EVAL_SEED','901')))
m=model(on);ck=SRC/'runs'/a.run/'best.pth';m.load_state_dict(torch.load(ck,map_location='cpu'),strict=True);m.eval()
d=dataset('test');loader=torch.utils.data.DataLoader(d,batch_size=1,num_workers=4)
out=Path(a.out)/a.run/a.tag;out.mkdir(parents=True,exist_ok=True)
N=len(d) if not a.limit else a.limit;P=500
Q=np.zeros((N,P,4),np.float32);T=np.zeros((N,P,3),np.float32);conf=np.zeros((N,P),np.float32);perr=np.zeros((N,P),np.float32)
sel=np.zeros(N,np.int16);sel_err=np.zeros(N,np.float64);RG=np.zeros((N,3,3),np.float64);TG=np.zeros((N,3),np.float64)
MP=np.zeros((N,P,3),np.float32);PC=np.zeros((N,P,3),np.float32);obs=np.zeros(N,np.int16);frames=np.zeros(N,np.int32);choose_hash=np.zeros(N,np.int64)
t0=time.time()
with torch.no_grad():
 for k,batch in enumerate(loader):
  if k>=N:break
  points,choose,img,target,mesh,idx=[x.cuda() for x in batch];pr,pt,pc,_=m(img,points,choose,idx)
  e,q,t=geometry(pr,pt,pc,points,target,mesh,idx)
  c=pc.reshape(-1).float();kk=int(c.argmax())
  R=rotation(pr[0].float());Tt=pt[0].float()+points[0].float()
  tg=target[0].float();sym=int(idx[0]) in (7,8);msh=mesh[0].float()
  pred=msh[None]@R.transpose(1,2)+Tt[:,None,:]
  if sym: pe=torch.cat([torch.cdist(pred[s:s+125],tg[None].expand(min(125,P-s),-1,-1)).min(2).values.mean(1) for s in range(0,P,125)])
  else: pe=torch.linalg.vector_norm(pred-tg[None],dim=-1).mean(1)
  pe=pe.cpu().numpy()
  assert abs(float(pe[kk])-float(e[0]))<2e-5,(k,float(pe[kk]),float(e[0]))
  qn=pr[0].float();qn=qn/torch.linalg.vector_norm(qn,dim=-1,keepdim=True)
  Q[k]=qn.cpu().numpy();T[k]=Tt.cpu().numpy();conf[k]=c.cpu().numpy();perr[k]=pe;sel[k]=kk;sel_err[k]=float(e[0])
  mh=msh.double().cpu().numpy();tn=tg.double().cpu().numpy();mu_m=mh.mean(0);mu_t=tn.mean(0)
  U,S_,Vt=np.linalg.svd((mh-mu_m).T@(tn-mu_t));D=np.eye(3);D[2,2]=np.sign(np.linalg.det(Vt.T@U.T));Rg=Vt.T@D@U.T;tgt=mu_t-Rg@mu_m
  RG[k]=Rg;TG[k]=tgt;MP[k]=mh;PC[k]=points[0].cpu().numpy()
  obs[k]=d.list_obj[k];frames[k]=d.list_rank[k];choose_hash[k]=zlib.crc32(choose[0].cpu().numpy().tobytes())
  if k%2000==0:print(a.run,a.tag,k,N,round(time.time()-t0),flush=True)
np.savez(out/'cand.npz',Q=Q,T=T,conf=conf,perr=perr,sel=sel,sel_err=sel_err,RG=RG,TG=TG,MP=MP,PC=PC,obj=obs,frame=frames,choose_hash=choose_hash)
s=metrics(list(sel_err),list(obs));s.update(run=a.run,tag=a.tag,checkpoint_sha256=sha(ck),noise_env={k:v for k,v in os.environ.items() if k.startswith('PCPE_')},elapsed_seconds=time.time()-t0,complete_test=not a.limit)
dump(out/'summary.json',s);print(json.dumps({k:s[k] for k in ('run','tag','mean_mm','success_pct','elapsed_seconds')}),flush=True)
