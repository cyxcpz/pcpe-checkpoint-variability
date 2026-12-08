"""R8 task 1: candidate-cloud analysis, clean vs 16 mm, C3 models (seed 901). Forward-inference dumps from cand_rt.py.
Rotation/translation error, spread and bias of the 500-hypothesis cloud, and counterfactual recombinations of clean and
noisy hypotheses to locate the source of the oracle (best-candidate) improvement. Non-symmetric objects for rotation-based
quantities and counterfactuals (ADD); symmetric eggbox/glue reported via stored ADD-S only."""
import numpy as np,torch,json,sys,yaml
from pathlib import Path
R=Path('/home/wds/workspace/dfg_pose/pcpe_r8_20261130');info=yaml.safe_load(open('/home/wds/workspace/dfg_pose/Linemod_preprocessed/models/models_info.yml'))
dev='cuda'
import os
OUT=os.environ.get('CAND_OUT','out');AN=os.environ.get('CAND_AN','analysis')
def rotmat(q):
 q=q/q.norm(dim=-1,keepdim=True);w,x,y,z=q.unbind(-1)
 return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)
def add_err(Rh,th,Rg,tg,mp):
 # Rh (P,3,3) th (P,3) Rg (3,3) tg (3) mp (M,3) -> ADD per hypothesis (m)
 pred=mp[None]@Rh.transpose(1,2)+th[:,None];gt=mp@Rg.T+tg
 return (pred-gt[None]).norm(dim=-1).mean(1)
def chordal_mean(Rh):
 M=Rh.mean(0);U,S,Vt=torch.linalg.svd(M);D=torch.eye(3,device=Rh.device,dtype=Rh.dtype);D[2,2]=torch.sign(torch.det(U@Vt));return U@D@Vt
def ang(Ra,Rb):
 c=((Ra@Rb.transpose(-1,-2)).diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2;return torch.rad2deg(torch.arccos(c.clamp(-1,1)))
def run(name):
 A=np.load(R/OUT/name/'clean_s901/cand.npz');B=np.load(R/OUT/name/'gauss16_s901/cand.npz')
 assert (A['choose_hash']==B['choose_hash']).all() and (A['frame']==B['frame']).all()
 assert np.allclose(A['MP'],B['MP']) and np.allclose(A['RG'],B['RG'])
 obj=A['obj'];N=len(obj);thr=np.array([info[int(o)]['diameter']/10000 for o in obj]);sym=np.isin(obj,[10,11])
 # stored per-hypothesis errors (ADD or ADD-S)
 succ_c=A['perr']<thr[:,None];succ_n=B['perr']<thr[:,None]
 out=dict(run=name,N=int(N),n_nonsym=int((~sym).sum()))
 out['oracle_clean']=float(succ_c.any(1).mean()*100);out['oracle_noisy']=float(succ_n.any(1).mean()*100)
 out['random_clean']=float(succ_c.mean()*100);out['random_noisy']=float(succ_n.mean()*100)
 out['sel_clean']=float((A['sel_err']<thr).mean()*100);out['sel_noisy']=float((B['sel_err']<thr).mean()*100)
 out['n_within_clean_med_given_any']=float(np.median(succ_c.sum(1)[succ_c.any(1)]));out['n_within_noisy_med_given_any']=float(np.median(succ_n.sum(1)[succ_n.any(1)]))
 gain=(~succ_c.any(1))&succ_n.any(1);loss=succ_c.any(1)&(~succ_n.any(1))
 out['oracle_gain_frames']=int(gain.sum());out['oracle_loss_frames']=int(loss.sum())
 out['n_within_noisy_in_gain_frames_median']=float(np.median(succ_n.sum(1)[gain])) if gain.any() else None
 out['n_within_noisy_in_gain_frames_p90']=float(np.percentile(succ_n.sum(1)[gain],90)) if gain.any() else None
 # per-frame quantities for non-symmetric objects
 keys=['rot_med','rot_min','rot_spread','rot_bias','tr_med','tr_min','tr_spread','tr_bias','trz_bias_abs','trz_spread','trxy_spread','trxy_bias','off_change','add_min','add_med','cf_oracle_tclean_plus_dp','cf_oracle_rclean_tnoisy','cf_oracle_rnoisy_tclean','cf_oracle_iso_jitter','cf_oracle_centroid_shift','cf_oracle_tmean_noisy_spread_clean','add_mean_pose']
 F={c:{k:np.full(N,np.nan) for k in keys} for c in ('clean','noisy')}
 g=torch.Generator(device=dev).manual_seed(20261130)
 for i in np.flatnonzero(~sym):
  Rg=torch.tensor(A['RG'][i],device=dev);tg=torch.tensor(A['TG'][i],device=dev);mp=torch.tensor(A['MP'][i],device=dev,dtype=torch.float64)
  Rc=rotmat(torch.tensor(A['Q'][i],device=dev,dtype=torch.float64));Rn=rotmat(torch.tensor(B['Q'][i],device=dev,dtype=torch.float64))
  tc=torch.tensor(A['T'][i],device=dev,dtype=torch.float64);tn=torch.tensor(B['T'][i],device=dev,dtype=torch.float64)
  pc=torch.tensor(A['PC'][i],device=dev,dtype=torch.float64);pn=torch.tensor(B['PC'][i],device=dev,dtype=torch.float64)
  for c,(Rh,th,pp) in {'clean':(Rc,tc,pc),'noisy':(Rn,tn,pn)}.items():
   f=F[c];a=ang(Rh,Rg[None]);f['rot_med'][i]=float(a.median());f['rot_min'][i]=float(a.min())
   Rm=chordal_mean(Rh);f['rot_bias'][i]=float(ang(Rm[None],Rg[None])[0]);f['rot_spread'][i]=float(ang(Rh,Rm[None]).median())
   d=(th-tg)*1000;f['tr_med'][i]=float(d.norm(dim=1).median());f['tr_min'][i]=float(d.norm(dim=1).min())
   tm=th.mean(0);f['tr_bias'][i]=float((tm-tg).norm()*1000);f['tr_spread'][i]=float(((th-tm).norm(dim=1)**2).mean().sqrt()*1000)
   # depth axis: viewing ray of the object centre
   ray=tg/tg.norm();dz=((th-tm)@ray)*1000;f['trz_spread'][i]=float(dz.std());f['trz_bias_abs'][i]=float(abs(((tm-tg)@ray)*1000))
   lat=(th-tm)-((th-tm)@ray)[:,None]*ray[None];f['trxy_spread'][i]=float((lat.norm(dim=1)**2).mean().sqrt()*1000)
   bl=(tm-tg)-((tm-tg)@ray)*ray;f['trxy_bias'][i]=float(bl.norm()*1000)
   e=add_err(Rh,th,Rg,tg,mp);f['add_min'][i]=float(e.min());f['add_med'][i]=float(e.median())
   f['add_mean_pose'][i]=float(add_err(Rm[None],tm[None],Rg,tg,mp)[0])
  F['noisy']['off_change'][i]=float((((tn-pn)-(tc-pc)).norm(dim=1)).median()*1000)
  dp=pn-pc;t_=thr[i]
  orc=lambda Rh,th:float((add_err(Rh,th,Rg,tg,mp)<t_).any())
  F['noisy']['cf_oracle_tclean_plus_dp'][i]=orc(Rc,tc+dp)          # clean network outputs, anchor points moved by the noise only
  F['noisy']['cf_oracle_rclean_tnoisy'][i]=orc(Rc,tn)               # clean rotations, noisy translations
  F['noisy']['cf_oracle_rnoisy_tclean'][i]=orc(Rn,tc)               # noisy rotations, clean translations
  rms=float(((dp**2).sum(1).mean()).sqrt())
  F['noisy']['cf_oracle_iso_jitter'][i]=orc(Rc,tc+torch.randn(tc.shape,generator=g,device=dev,dtype=tc.dtype)*rms/np.sqrt(3))  # isotropic jitter of equal RMS
  F['noisy']['cf_oracle_centroid_shift'][i]=orc(Rc,tc+dp.mean(0))  # only the mean displacement (no widening)
  F['noisy']['cf_oracle_tmean_noisy_spread_clean'][i]=orc(Rc,tc-tc.mean(0)+tn.mean(0))  # noisy cloud centre, clean spread
 ns=~sym
 for c in F:
  out[c]={k:float(np.nanmedian(v[ns])) for k,v in F[c].items() if not np.isnan(v[ns]).all()}
 for k in ['cf_oracle_tclean_plus_dp','cf_oracle_rclean_tnoisy','cf_oracle_rnoisy_tclean','cf_oracle_iso_jitter','cf_oracle_centroid_shift','cf_oracle_tmean_noisy_spread_clean']:
  out['noisy'][k]=float(np.nanmean(F['noisy'][k][ns])*100)
 out['oracle_clean_nonsym']=float(succ_c[ns].any(1).mean()*100);out['oracle_noisy_nonsym']=float(succ_n[ns].any(1).mean()*100)
 # gain frames (non-sym): characterise clean cloud
 gm=gain&ns;out['gain_frames_nonsym']=int(gm.sum())
 if gm.any():
  out['gain']={c:{k:float(np.nanmedian(F[c][k][gm])) for k in ['tr_bias','tr_spread','trz_spread','trxy_spread','rot_bias','rot_spread','rot_min','tr_min','add_min','add_mean_pose']} for c in F}
  out['gain']['cf_tclean_plus_dp_success']=float(np.nanmean(F['noisy']['cf_oracle_tclean_plus_dp'][gm])*100)
  out['gain']['clean_add_min_over_thr']=float(np.median(F['clean']['add_min'][gm]/thr[gm]))
  out['gain']['clean_mean_pose_over_thr']=float(np.median(F['clean']['add_mean_pose'][gm]/thr[gm]))
  out['gain']['noisy_mean_pose_over_thr']=float(np.median(F['noisy']['add_mean_pose'][gm]/thr[gm]))
 np.savez_compressed(R/AN/f'{name}_perframe.npz',**{f'{c}_{k}':v for c in F for k,v in F[c].items()},obj=obj,thr=thr,gain=gain,loss=loss)
 return out
(R/AN).mkdir(exist_ok=True)
res={}
for name in sys.argv[1:]:
 p=R/AN/f'{name}.json'
 if p.exists():res[name]=json.loads(p.read_text());continue
 o=run(name);p.write_text(json.dumps(o,indent=1));res[name]=o;print(name,json.dumps({k:o[k] for k in ['oracle_clean','oracle_noisy','random_clean','random_noisy']}),flush=True)
