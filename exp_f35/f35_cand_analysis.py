"""2026-12-07: adapted to cohort F, clean vs 35.9 mm (f35_dump.py output). Original: R8 task 1 (vectorized version of cand_analysis.py; same quantities, batched over frames).
Candidate-cloud analysis, clean vs 16 mm, cohort-A models, seed 901. Non-symmetric objects for rotation-based quantities and
counterfactual oracles (ADD); symmetric eggbox/glue only via stored ADD-S per-hypothesis errors."""
import numpy as np,torch,json,sys,yaml,os
from pathlib import Path
R=Path(__file__).resolve().parent;info=yaml.safe_load(open(R/'code/datasets/linemod/Linemod_preprocessed/models/models_info.yml'))
OUT=os.environ.get('CAND_OUT','out');AN=os.environ.get('CAND_AN','analysis_vec');dev='cuda';CH=48
def rotmat(q):
 q=q/q.norm(dim=-1,keepdim=True);w,x,y,z=q.unbind(-1)
 return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)
def ang(Ra,Rb):
 c=((Ra@Rb.transpose(-1,-2)).diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2;return torch.rad2deg(torch.arccos(c.clamp(-1,1)))
def chordal_mean(Rh):  # (F,P,3,3)
 M=Rh.mean(1);U,S,Vt=torch.linalg.svd(M);d=torch.sign(torch.det(U@Vt));D=torch.diag_embed(torch.stack([torch.ones_like(d),torch.ones_like(d),d],-1));return U@D@Vt
def add_err(Rh,th,Rg,tg,mp):  # Rh (F,P,3,3) th (F,P,3) Rg (F,3,3) tg (F,3) mp (F,M,3) -> (F,P)
 Dm=Rh-Rg[:,None];dt=th-tg[:,None]
 v=torch.einsum('fpij,fmj->fpmi',Dm,mp)+dt[:,:,None,:]
 return v.norm(dim=-1).mean(-1)
def run(name):
 A=np.load(R/OUT/name/'cand_clean.npz');B=np.load(R/OUT/name/'cand_noisy.npz')
 assert (A['choose_hash']==B['choose_hash']).all() and (A['frame']==B['frame']).all() and np.allclose(A['MP'],B['MP']) and np.allclose(A['RG'],B['RG'])
 obj=A['obj'];N=len(obj);thr=np.array([info[int(o)]['diameter']/10000 for o in obj]);sym=np.isin(obj,[10,11]);ns=~sym
 succ_c=A['perr']<thr[:,None];succ_n=B['perr']<thr[:,None]
 gain=(~succ_c.any(1))&succ_n.any(1);loss=succ_c.any(1)&(~succ_n.any(1))
 out=dict(run=name,N=int(N),n_nonsym=int(ns.sum()),oracle_clean=float(succ_c.any(1).mean()*100),oracle_noisy=float(succ_n.any(1).mean()*100),
  random_clean=float(succ_c.mean()*100),random_noisy=float(succ_n.mean()*100),sel_clean=float((A['sel_err']<thr).mean()*100),sel_noisy=float((B['sel_err']<thr).mean()*100),
  oracle_gain_frames=int(gain.sum()),oracle_loss_frames=int(loss.sum()),
  n_within_clean_med_given_any=float(np.median(succ_c.sum(1)[succ_c.any(1)])),n_within_noisy_med_given_any=float(np.median(succ_n.sum(1)[succ_n.any(1)])),
  n_within_noisy_gain_median=float(np.median(succ_n.sum(1)[gain])) if gain.any() else None,
  oracle_clean_nonsym=float(succ_c[ns].any(1).mean()*100),oracle_noisy_nonsym=float(succ_n[ns].any(1).mean()*100))
 keys=['rot_med','rot_min','rot_spread','rot_bias','tr_med','tr_min','tr_spread','tr_bias','trz_bias_abs','trz_spread','trxy_spread','trxy_bias','add_min','add_mean_pose','off_sd']
 F={c:{k:np.full(N,np.nan) for k in keys} for c in ('clean','noisy')}
 CF={k:np.full(N,np.nan) for k in ['tclean_plus_dp','rclean_tnoisy','rnoisy_tclean','iso_jitter','centroid_shift','noisy_centre_clean_spread','dp_rms','off_change']}
 g=torch.Generator(device=dev).manual_seed(20261130)
 idx=np.flatnonzero(ns)
 T=lambda a,ii,dt=torch.float64:torch.tensor(a[ii],device=dev,dtype=dt)
 for s in range(0,len(idx),CH):
  ii=idx[s:s+CH];thr_t=torch.tensor(thr[ii],device=dev)
  Rg=T(A['RG'],ii);tg=T(A['TG'],ii);mp=T(A['MP'],ii)
  Rc=rotmat(T(A['Q'],ii));Rn=rotmat(T(B['Q'],ii));tc=T(A['T'],ii);tn=T(B['T'],ii);pc=T(A['PC'],ii);pn=T(B['PC'],ii)
  for c,(Rh,th,pp) in {'clean':(Rc,tc,pc),'noisy':(Rn,tn,pn)}.items():
   f=F[c];a=ang(Rh,Rg[:,None]);f['rot_med'][ii]=a.median(1).values.cpu().numpy();f['rot_min'][ii]=a.min(1).values.cpu().numpy()
   Rm=chordal_mean(Rh);f['rot_bias'][ii]=ang(Rm,Rg).cpu().numpy();f['rot_spread'][ii]=ang(Rh,Rm[:,None]).median(1).values.cpu().numpy()
   d=(th-tg[:,None])*1000;dn=d.norm(dim=-1);f['tr_med'][ii]=dn.median(1).values.cpu().numpy();f['tr_min'][ii]=dn.min(1).values.cpu().numpy()
   tm=th.mean(1);f['tr_bias'][ii]=((tm-tg).norm(dim=-1)*1000).cpu().numpy();f['tr_spread'][ii]=((((th-tm[:,None])**2).sum(-1).mean(1)).sqrt()*1000).cpu().numpy()
   ray=tg/tg.norm(dim=-1,keepdim=True);dz=torch.einsum('fpi,fi->fp',th-tm[:,None],ray)*1000
   f['trz_spread'][ii]=dz.std(1).cpu().numpy();f['trz_bias_abs'][ii]=(torch.einsum('fi,fi->f',tm-tg,ray).abs()*1000).cpu().numpy()
   lat=(th-tm[:,None])-dz[...,None]/1000*ray[:,None];f['trxy_spread'][ii]=(((lat**2).sum(-1).mean(1)).sqrt()*1000).cpu().numpy()
   bl=(tm-tg)-torch.einsum('fi,fi->f',tm-tg,ray)[:,None]*ray;f['trxy_bias'][ii]=(bl.norm(dim=-1)*1000).cpu().numpy()
   e=add_err(Rh,th,Rg,tg,mp);f['add_min'][ii]=e.min(1).values.cpu().numpy()
   f['add_mean_pose'][ii]=add_err(Rm[:,None],tm[:,None],Rg,tg,mp)[:,0].cpu().numpy()
   f['off_sd'][ii]=((th-pp).std(1).norm(dim=-1)*1000).cpu().numpy()
  dp=pn-pc;orc=lambda Rh,th:(add_err(Rh,th,Rg,tg,mp)<thr_t[:,None]).any(1).double().cpu().numpy()
  CF['off_change'][ii]=(((tn-pn)-(tc-pc)).norm(dim=-1).max(1).values*1000).cpu().numpy()
  CF['tclean_plus_dp'][ii]=orc(Rc,tc+dp);CF['rclean_tnoisy'][ii]=orc(Rc,tn);CF['rnoisy_tclean'][ii]=orc(Rn,tc)
  rms=((dp**2).sum(-1).mean(1)).sqrt();CF['dp_rms'][ii]=(rms*1000).cpu().numpy()
  CF['iso_jitter'][ii]=orc(Rc,tc+torch.randn(tc.shape,generator=g,device=dev,dtype=tc.dtype)*(rms/np.sqrt(3))[:,None,None])
  CF['centroid_shift'][ii]=orc(Rc,tc+dp.mean(1,keepdim=True))
  CF['noisy_centre_clean_spread'][ii]=orc(Rc,tc-tc.mean(1,keepdim=True)+tn.mean(1,keepdim=True))
 for c in F: out[c]={k:float(np.nanmedian(v[ns])) for k,v in F[c].items()}
 out['cf_oracle_pct']={k:float(np.nanmean(CF[k][ns])*100) for k in ['tclean_plus_dp','rclean_tnoisy','rnoisy_tclean','iso_jitter','centroid_shift','noisy_centre_clean_spread']}
 out['dp_rms_mm_median']=float(np.nanmedian(CF['dp_rms'][ns]));out['offset_change_max_mm']=float(np.nanmax(CF['off_change'][ns]));out['offset_change_median_of_frame_max_mm']=float(np.nanmedian(CF['off_change'][ns]))
 gm=gain&ns;out['gain_frames_nonsym']=int(gm.sum())
 if gm.any():
  out['gain']={c:{k:float(np.nanmedian(F[c][k][gm])) for k in keys} for c in F}
  out['gain']['clean_add_min_over_thr']=float(np.median(F['clean']['add_min'][gm]/thr[gm]));out['gain']['clean_mean_pose_over_thr']=float(np.median(F['clean']['add_mean_pose'][gm]/thr[gm]))
  out['gain']['noisy_mean_pose_over_thr']=float(np.median(F['noisy']['add_mean_pose'][gm]/thr[gm]))
  out['gain']['n_within_noisy_median']=float(np.median(succ_n[gm].sum(1)))
  out['gain']['cf_tclean_plus_dp_pct']=float(np.nanmean(CF['tclean_plus_dp'][gm])*100);out['gain']['cf_rnoisy_tclean_pct']=float(np.nanmean(CF['rnoisy_tclean'][gm])*100)
  out['gain']['cf_iso_jitter_pct']=float(np.nanmean(CF['iso_jitter'][gm])*100);out['gain']['cf_centroid_shift_pct']=float(np.nanmean(CF['centroid_shift'][gm])*100)
 np.savez_compressed(R/AN/f'{name}_perframe.npz',**{f'{c}_{k}':v for c in F for k,v in F[c].items()},**{f'cf_{k}':v for k,v in CF.items()},obj=obj,thr=thr,gain=gain,loss=loss,succ_c_any=succ_c.any(1),succ_n_any=succ_n.any(1))
 return out
(R/AN).mkdir(exist_ok=True)
for name in sys.argv[1:]:
 p=R/AN/f'{name}.json'
 if p.exists():continue
 o=run(name);p.write_text(json.dumps(o,indent=1));print(name,json.dumps({k:o[k] for k in ['oracle_clean','oracle_noisy','random_clean','random_noisy']}),json.dumps(o['cf_oracle_pct']),flush=True)
