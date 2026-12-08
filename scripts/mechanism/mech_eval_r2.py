"""Round-2 review controls (post hoc, 2026-11-24): pre-sigmoid logits, random tie-breaking among tied maxima,
full-model ADD(-S) of the selected and logit-selected hypotheses, cloud radius statistics. Same checkpoints/data as C3."""
import sys,os,argparse,time,json
from pathlib import Path
SRC=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
sys.path.insert(0,str(SRC/'code'));sys.path.insert(0,str(SRC/'scripts'))
from core import *
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--tag',required=True);p.add_argument('--out',required=True);a=p.parse_args()
on=1 if '_on_' in a.run else 0
seed_all(int(os.environ.get('PCPE_EVAL_SEED','901')))
m=model(on);ck=SRC/'runs'/a.run/'best.pth';m.load_state_dict(torch.load(ck,map_location='cpu'),strict=True);m.eval()
H={}
for nm,mod in m.named_modules():
  if nm.endswith('conv4_c'): mod.register_forward_hook(lambda mod,i,o:H.__setitem__('l',o.detach()))
d=dataset('test');loader=torch.utils.data.DataLoader(d,batch_size=1,num_workers=4)
full={k:torch.tensor(v.astype(np.float32)/1000.).cuda() for k,v in d.pt.items()}
out=Path(a.out)/a.run/a.tag;out.mkdir(parents=True,exist_ok=True)
N=len(d);P=500;rng=np.random.default_rng(1234)
f32=lambda:np.zeros(N,np.float32)
sel=np.zeros(N,np.int16);lsel=np.zeros(N,np.int16);tsel=np.zeros(N,np.int16);ntie=np.zeros(N,np.int16)
e_sel,e_lsel,e_tsel,fe_sel,fe_lsel,lmax,lgap,rmax,rmed=[f32() for _ in range(9)];obs=np.zeros(N,np.int16);cent=np.zeros((N,3),np.float32)
def adds(pred,gt,sym):
  if not sym: return float(torch.linalg.vector_norm(pred-gt,dim=-1).mean())
  return float(torch.cat([torch.cdist(pred[s:s+2048],gt).min(1).values for s in range(0,len(pred),2048)]).mean())
t0=time.time()
with torch.no_grad():
 for k,batch in enumerate(loader):
  points,choose,img,target,mesh,idx=[x.cuda() for x in batch];pr,pt,pc,_=m(img,points,choose,idx)
  o=int(idx[0]);lg=H['l'].reshape(1,13,P)[0,o].float();c=pc.reshape(-1).float()
  assert torch.allclose(torch.sigmoid(lg),c,atol=1e-6)
  kk=int(c.argmax());kl=int(lg.argmax());mx=c.max();ties=torch.nonzero(c==mx).flatten().cpu().numpy();kt=int(rng.choice(ties))
  R=rotation(pr[0].float());T=pt[0].float()+points[0].float();tg=target[0].float();sym=o in (7,8);msh=mesh[0].float()
  def pe(j):
    pred=msh@R[j].T+T[j]
    return float(torch.cdist(pred,tg).min(1).values.mean()) if sym else float(torch.linalg.vector_norm(pred-tg,dim=-1).mean())
  mh=msh.double().cpu().numpy();tn=tg.double().cpu().numpy();mu_m=mh.mean(0);mu_t=tn.mean(0)
  U,S_,Vt=np.linalg.svd((mh-mu_m).T@(tn-mu_t));D=np.eye(3);D[2,2]=np.sign(np.linalg.det(Vt.T@U.T));Rg=torch.tensor(Vt.T@D@U.T,dtype=torch.float32).cuda();tgt=torch.tensor(mu_t-(Vt.T@D@U.T)@mu_m,dtype=torch.float32).cuda()
  F=full[d.list_obj[k]];gtF=F@Rg.T+tgt
  sel[k]=kk;lsel[k]=kl;tsel[k]=kt;ntie[k]=len(ties);e_sel[k]=pe(kk);e_lsel[k]=pe(kl);e_tsel[k]=pe(kt)
  fe_sel[k]=adds(F@R[kk].T+T[kk],gtF,sym);fe_lsel[k]=adds(F@R[kl].T+T[kl],gtF,sym)
  ls=torch.sort(lg,descending=True).values;lmax[k]=float(ls[0]);lgap[k]=float(ls[0]-ls[1])
  pts=points[0].float();ce=pts.mean(0);rr=torch.linalg.vector_norm(pts-ce,dim=-1);rmax[k]=float(rr.max());rmed[k]=float(rr.median());cent[k]=ce.cpu().numpy()
  obs[k]=d.list_obj[k]
  if k%2000==0:print(a.run,a.tag,k,N,round(time.time()-t0),flush=True)
np.savez_compressed(out/'r2.npz',sel=sel,lsel=lsel,tsel=tsel,ntie=ntie,e_sel=e_sel,e_lsel=e_lsel,e_tsel=e_tsel,fe_sel=fe_sel,fe_lsel=fe_lsel,lmax=lmax,lgap=lgap,rmax=rmax,rmed=rmed,cent=cent,obj=obs,nfull={str(k):len(v) for k,v in d.pt.items()} and np.array([len(d.pt[k]) for k in sorted(d.pt)]))
print('DONE',a.run,a.tag,round(time.time()-t0))
