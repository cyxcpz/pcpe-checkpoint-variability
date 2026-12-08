"""Post-hoc diagnostics requested by pre-submission review round 0 (2026-11-23). Exploratory, not preregistered.
(a) absolute confidence + hypothesis-error distributions (clean, gauss16; eval seed 901)
(b) exact success decomposition (gains/losses split into drift vs switch) + selection controls
    (noisy argmax / retained clean index / random / oracle) on the same noisy hypotheses
(c) threshold sensitivity of ON-OFF excess loss (0.05/0.10/0.15 D) and mean-error change, all 5 sigma levels, C3 perframe."""
import numpy as np,json,yaml
from pathlib import Path
from scipy import stats
M=Path('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122/out');S=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
info=yaml.safe_load(open(S/'data/Linemod_preprocessed/models/models_info.yml')) if (S/'data/Linemod_preprocessed').exists() else None
if info is None:
  import glob;cand=glob.glob(str(S)+'/**/models_info.yml',recursive=True);info=yaml.safe_load(open(cand[0]))
D=lambda o:np.array([info[int(k)]['diameter']/1000 for k in o])  # m
W=0.015;RUNS=[f'C3_{v}_s{s}' for v in ('on','off') for s in range(1,6)];out={'a':{},'b':{},'c':{}}
for r in RUNS:
  c0=np.load(M/r/'clean_s901/mech.npz');c1=np.load(M/r/'gauss16_s901/mech.npz')
  assert (c0['frame']==c1['frame']).all()
  thr=0.1*D(c0['obj'])
  A={}
  for tag,z in (('clean',c0),('gauss16',c1)):
    cf=z['conf'].astype(np.float32);pe=z['perr']
    top=np.sort(cf,1)[:,-1];
    A[tag]=dict(conf_median=float(np.median(cf)),frac_points_conf_ge_0p99=float((cf>=0.99).mean()),frac_points_conf_ge_0p999=float((cf>=0.999).mean()),
      top1_median=float(np.median(top)),frac_frames_top1_ge_0p999=float((top>=0.999).mean()),
      frac_frames_ge2_points_at_fp16_max=float(((cf==top[:,None]).sum(1)>=2).mean()),
      sigmoid_deriv_median=float(np.median(cf*(1-cf))),
      frac_hyp_err_lt_w=float((pe<W).mean()),frac_frames_all_hyp_lt_w=float((pe<W).all(1).mean()),
      frac_frames_all_hyp_success=float((pe<thr[:,None]).all(1).mean()))
  out['a'][r]=A
  k=c0['sel'].astype(int);kp=c1['sel'].astype(int);n=len(k);ii=np.arange(n)
  I0=c0['perr'][ii,k]<thr;Ik=c1['perr'][ii,k]<thr;Ikp=c1['perr'][ii,kp]<thr
  succ=c1['perr']<thr[:,None]
  gain=(~I0)&Ikp;loss=I0&(~Ikp)
  out['b'][r]=dict(S_clean=float(I0.mean()*100),S_noisy_argmax=float(Ikp.mean()*100),S_noisy_retained_clean_index=float(Ik.mean()*100),
    S_noisy_random=float(succ.mean()*100),S_noisy_oracle=float(succ.any(1).mean()*100),
    dS=float((Ikp.mean()-I0.mean())*100),drift_term=float((Ik.mean()-I0.mean())*100),switch_term=float((Ikp.mean()-Ik.mean())*100),
    gains_pct=float(gain.mean()*100),gains_needing_switch_pct_of_gains=float((gain&~Ik).sum()/max(gain.sum(),1)*100),
    losses_pct=float(loss.mean()*100),losses_due_to_switch_pct_of_losses=float((loss&Ik).sum()/max(loss.sum(),1)*100),
    switch_rate=float((k!=kp).mean()*100))
# (c) threshold sensitivity from C3 perframe (repeats n1-3 averaged per run)
LV=['gauss16','gaussclip_kinect','gaussrms_zed2','gaussrms_phoxi','gaussrms_kinect']
def pf(r,t):
  z=np.load(S/'evals'/r/t/'perframe.npz');ks=list(z.keys());return z
probe=np.load(S/'evals/C3_on_s1/clean_n1/perframe.npz');out['c']['perframe_keys']=list(probe.keys())
ek=[x for x in probe.keys() if 'err' in x.lower()][0];ok=[x for x in probe.keys() if 'obj' in x.lower()][0]
for f in (0.05,0.10,0.15):
  res={}
  for lv in LV:
    dS={'on':[],'off':[]};dM={'on':[],'off':[]}
    for v in ('on','off'):
      for s in range(1,6):
        r=f'C3_{v}_s{s}';a=[];b=[];am=[];bm=[]
        for n in (1,2,3):
          z0=np.load(S/'evals'/r/f'clean_n{n}/perframe.npz');z1=np.load(S/'evals'/r/f'{lv}_n{n}/perframe.npz')
          t0=f*D(z0[ok]);t1=f*D(z1[ok])
          a.append((z0[ek]<t0).mean()*100);b.append((z1[ek]<t1).mean()*100);am.append(z0[ek].mean()*1000);bm.append(z1[ek].mean()*1000)
        dS[v].append(np.mean(b)-np.mean(a));dM[v].append(np.mean(bm)-np.mean(am))
    E=np.mean(dS['off'])-np.mean(dS['on']);t=stats.ttest_ind(dS['on'],dS['off'],equal_var=False)
    Em=np.mean(dM['on'])-np.mean(dM['off']);tm=stats.ttest_ind(dM['on'],dM['off'],equal_var=False)
    res[lv]=dict(excess_loss_pp=float(E),welch_p=float(t.pvalue),excess_mean_err_increase_mm=float(Em),welch_p_mm=float(tm.pvalue))
  out['c'][f'thr_{f:.2f}D']=res
json.dump(out,open('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122/analysis/r0_diag.json','w'),indent=1)
print(json.dumps(out['b'],indent=0)[:3000]);print(json.dumps(out['c'],indent=0))
