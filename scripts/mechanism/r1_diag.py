"""Round-1 review controls (post hoc, 2026-11-24): native FP32 confidences (ties, margins, numerical ceiling,
selection agreement vs FP16-rounded values, within-frame rank correlation) and clean vs noisy oracle success."""
import numpy as np,json,yaml,glob
from pathlib import Path
from scipy import stats
M=Path('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122');S=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
info=yaml.safe_load(open(glob.glob(str(S)+'/**/models_info.yml',recursive=True)[0]));D=lambda o:np.array([info[int(k)]['diameter']/1000 for k in o])
out={}
for r in [f'C3_{v}_s{s}' for v in ('on','off') for s in range(1,6)]:
  z=np.load(M/'out_fp32'/r/'clean_s901/mech.npz');c=z['conf'].astype(np.float64);pe=z['perr'];n=len(c);i=np.arange(n)
  ref=np.load(M/'out'/r/'clean_s901/mech.npz');assert (ref['sel']==z['sel']).all()
  top=c.max(1);srt=np.sort(c,1);margin=srt[:,-1]-srt[:,-2]
  ties=((c==top[:,None]).sum(1)>=2)
  k16=np.argmax(z['conf'].astype(np.float16),1)
  rho=[]
  for f in range(0,n,7):
    if np.ptp(c[f])>0: rho.append(stats.spearmanr(c[f],pe[f]).correlation)
  nz=np.load(M/'out'/r/'gauss16_s901/mech.npz');thr=0.1*D(z['obj'])
  out[r]=dict(pc_dtype=str(z['pc_dtype']),frac_conf_eq1_fp32=float((c>=1.0).mean()),frac_frames_exact_tie_at_max_fp32=float(ties.mean()),
    median_top2_margin=float(np.median(margin)),frac_frames_margin_lt_1e6=float((margin<1e-6).mean()),
    agree_fp32_vs_fp16_argmax=float((k16==z['sel']).mean()),
    frac_frames_conf_constant_fp32=float((np.ptp(c,1)==0).mean()),median_within_frame_spearman_fp32=float(np.nanmedian(rho)) if rho else None,n_rho_frames=len(rho),
    S_clean_oracle=float((pe<thr[:,None]).any(1).mean()*100),S_noisy_oracle=float((nz['perr']<thr[:,None]).any(1).mean()*100),
    S_clean_sel=float((pe[i,z['sel']]<thr).mean()*100),S_noisy_sel=float((nz['perr'][i,nz['sel'].astype(int)]<thr).mean()*100))
json.dump(out,open(M/'analysis/r1_diag.json','w'),indent=1)
for r,x in out.items(): print(r,{k:(round(v,4) if isinstance(v,float) else v) for k,v in x.items()})
