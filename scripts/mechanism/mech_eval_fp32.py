"""FP32 confidence dump (round-1 review control, 2026-11-24, post hoc). Mechanism dump: per-point confidence and per-point pose-hypothesis error.
Same checkpoints/code/data as C3 (pcpe_sensors_autonomous_20261025); output to separate dir.
Selected-point error must equal stored C3 perframe error for seeds 901-903 (consistency gate)."""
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
N=len(d) if not a.limit else a.limit
P=500
conf=np.zeros((N,P),np.float32);perr=np.zeros((N,P),np.float32);sel=np.zeros(N,np.int16);sel_err=np.zeros(N,np.float64)
rot_deg=np.zeros(N,np.float32);trans_mm=np.zeros(N,np.float32);obs=np.zeros(N,np.int16);frames=np.zeros(N,np.int32);choose_hash=np.zeros(N,np.int64)
t0=time.time()
with torch.no_grad():
 for k,batch in enumerate(loader):
  if k>=N:break
  points,choose,img,target,mesh,idx=[x.cuda() for x in batch];pr,pt,pc,_=m(img,points,choose,idx)
  e,q,t=geometry(pr,pt,pc,points,target,mesh,idx)
  c=pc.reshape(-1).float();kk=int(c.argmax())
  R=rotation(pr[0].float());T=pt[0].float()+points[0].float()           # P hypotheses
  tg=target[0].float();sym=int(idx[0]) in (7,8);msh=mesh[0].float()
  pred=msh[None]@R.transpose(1,2)+T[:,None,:]                              # P x M x 3 (fp32)
  if sym: pe=torch.cat([torch.cdist(pred[s:s+125],tg[None].expand(min(125,P-s),-1,-1)).min(2).values.mean(1) for s in range(0,P,125)])
  else: pe=torch.linalg.vector_norm(pred-tg[None],dim=-1).mean(1)
  pe=pe.cpu().numpy();c_np=c.cpu().numpy()
  assert abs(float(pe[kk])-float(e[0]))<2e-5,(k,float(pe[kk]),float(e[0]))
  conf[k]=c_np;perr[k]=pe;sel[k]=kk;sel_err[k]=float(e[0])
  mh=msh.double().cpu().numpy();tn=tg.double().cpu().numpy();mu_m=mh.mean(0);mu_t=tn.mean(0)
  U,S_,Vt=np.linalg.svd((mh-mu_m).T@(tn-mu_t));D=np.eye(3);D[2,2]=np.sign(np.linalg.det(Vt.T@U.T));Rg=Vt.T@D@U.T;tgt=mu_t-Rg@mu_m
  Rp=R[kk].double().cpu().numpy();rot_deg[k]=float(np.degrees(np.arccos(np.clip((np.trace(Rp@Rg.T)-1)/2,-1,1))));trans_mm[k]=float(np.linalg.norm(T[kk].double().cpu().numpy()-tgt)*1000)
  obs[k]=d.list_obj[k];frames[k]=d.list_rank[k];choose_hash[k]=zlib.crc32(choose[0].cpu().numpy().tobytes())
  if k%2000==0:print(a.run,a.tag,k,N,round(time.time()-t0),flush=True)
conf_dtype_in=str(pc.dtype)
np.savez_compressed(out/'mech.npz',pc_dtype=np.array(conf_dtype_in),conf=conf,perr=perr,sel=sel,sel_err=sel_err,rot_deg=rot_deg,trans_mm=trans_mm,obj=obs,frame=frames,choose_hash=choose_hash)
s=metrics(list(sel_err),list(obs));s.update(run=a.run,tag=a.tag,checkpoint_sha256=sha(ck),noise_env={k:v for k,v in os.environ.items() if k.startswith('PCPE_')},elapsed_seconds=time.time()-t0,complete_test=not a.limit)
dump(out/'summary.json',s);print(json.dumps({k:s[k] for k in ('run','tag','mean_mm','success_pct','elapsed_seconds')}),flush=True)
