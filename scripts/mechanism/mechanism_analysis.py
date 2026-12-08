"""Pre-specified mechanism analysis (PROTOCOL.md, frozen 2026-11-22). Runs on whatever model/seed pairs are complete."""
import json,yaml,sys
from pathlib import Path
import numpy as np
from scipy import stats
R=Path('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122');SRC=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
info=yaml.safe_load((SRC/'code/datasets/linemod/Linemod_preprocessed/models/models_info.yml').read_text())
runs=[f'C3_{v}_s{s}' for v in ('on','off') for s in range(1,6)];seeds=[901,902,903,904,905]
out={'per_run':{},'gate':[]}
for run in runs:
  recs=[]
  for s in seeds:
    fc,fn=R/f'out/{run}/clean_s{s}/mech.npz',R/f'out/{run}/gauss16_s{s}/mech.npz'
    if not (fc.exists() and fn.exists()):continue
    C,N=np.load(fc),np.load(fn)
    hc=bool(C['choose_hash'].max()<2**32 and N['choose_hash'].max()<2**32)  # crc32 only; early python-hash files cannot be compared
    if hc: assert np.array_equal(C['choose_hash'],N['choose_hash']),'point sampling differs between clean and noisy'
    out.setdefault('hash_checked',[]).append(dict(run=run,seed=s,checked=hc))
    if s<=903:
      for tag,Z in (('clean',C),('gauss16',N)):
        old=np.load(SRC/f'evals/{run}/{tag}_n{s-900}/perframe.npz')['error_m'];d=float(np.abs(old-Z['sel_err']).max())
        out['gate'].append(dict(run=run,seed=s,cond=tag,maxdiff_m=d));assert d<=1e-6,(run,s,tag,d)
    obj=C['obj'];thr=np.array([info[int(k)]['diameter']/10000 for k in obj]);F=len(obj);ix=np.arange(F)
    kc,kn=C['sel'].astype(int),N['sel'].astype(int)
    ec,en=C['sel_err'],N['sel_err'];en_at_kc=N['perr'][ix,kc].astype(float)
    drift=en_at_kc-ec;switch=en-en_at_kc
    sc,sn,sx=ec<thr,en<thr,en_at_kc<thr
    gain=(~sc)&sn;loss=sc&(~sn)
    # attribution of transitions: would the transition happen without switching (fixed clean point)?
    gain_by_switch=gain&(~sx);loss_by_switch=loss&sx
    # confidence ranking quality on clean: percentile of selected point error among 500 hypotheses
    rank_pct=(C['perr']<C['perr'][ix,kc][:,None]).mean(1)*100
    oracle_gap=(ec-C['perr'].min(1))*1000
    conf=C['conf'].astype(float);top=np.sort(conf,1);margin=top[:,-1]-top[:,-2]
    recs.append(dict(seed=s,clean_succ=float(sc.mean()*100),noisy_succ=float(sn.mean()*100),delta_succ_pp=float((sn.mean()-sc.mean())*100),
      delta_err_mm=float((en-ec).mean()*1000),drift_mm=float(drift.mean()*1000),switch_mm=float(switch.mean()*1000),
      switch_rate_pct=float((kc!=kn).mean()*100),gains=int(gain.sum()),losses=int(loss.sum()),
      gains_needing_switch=int(gain_by_switch.sum()),losses_from_switch=int(loss_by_switch.sum()),
      clean_sel_rank_pct_median=float(np.median(rank_pct)),clean_oracle_gap_mm_median=float(np.median(oracle_gap)),
      clean_conf_margin_median=float(np.median(margin)),
      gain_frames_clean_rank_pct_median=float(np.median(rank_pct[gain])) if gain.any() else None,
      loss_frames_clean_rank_pct_median=float(np.median(rank_pct[loss])) if loss.any() else None,
      gain_frames_oracle_gap_mm_median=float(np.median(oracle_gap[gain])) if gain.any() else None,
      rot_delta_deg=float((N['rot_deg']-C['rot_deg']).mean()),trans_delta_mm=float((N['trans_mm']-C['trans_mm']).mean())))
  if recs:
    agg={k:float(np.mean([r[k] for r in recs if r[k] is not None])) for k in recs[0] if k!='seed' and any(r[k] is not None for r in recs)}
    agg['n_seeds']=len(recs);agg['delta_succ_sign_consistent']=bool(len({np.sign(r['delta_succ_pp']) for r in recs})==1)
    out['per_run'][run]=dict(mean=agg,seeds=recs)
done=[r for r in runs if r in out['per_run']]
if len(done)>=4:
  x=[out['per_run'][r]['mean']['clean_succ'] for r in done];y=[out['per_run'][r]['mean']['delta_succ_pp'] for r in done]
  rho=stats.spearmanr(x,y).correlation;perm=np.array([stats.spearmanr(x,np.random.default_rng(i).permutation(y)).correlation for i in range(20000)])
  out['H1']=dict(n_runs=len(done),spearman_rho=float(rho),perm_p_two_sided=float((np.abs(perm)>=abs(rho)-1e-12).mean()))
  q=[out['per_run'][r]['mean']['clean_sel_rank_pct_median'] for r in done];g=[out['per_run'][r]['mean']['clean_oracle_gap_mm_median'] for r in done]
  out['H3_run_level']=dict(rho_cleansucc_vs_selrank=float(stats.spearmanr(x,q).correlation),rho_delta_vs_selrank=float(stats.spearmanr(y,q).correlation),rho_delta_vs_oraclegap=float(stats.spearmanr(y,g).correlation))
(R/'analysis').mkdir(exist_ok=True);(R/'analysis/mechanism.json').write_text(json.dumps(out,indent=1))
for r in done:
  m=out['per_run'][r]['mean'];print(f"{r:10s} n={m['n_seeds']} clean={m['clean_succ']:.2f} Δsucc={m['delta_succ_pp']:+.2f} Δerr={m['delta_err_mm']:+.2f} drift={m['drift_mm']:+.2f} switch={m['switch_mm']:+.2f} swrate={m['switch_rate_pct']:.1f}% gains={m['gains']:.0f}(sw {m['gains_needing_switch']:.0f}) losses={m['losses']:.0f}(sw {m['losses_from_switch']:.0f}) selrank={m['clean_sel_rank_pct_median']:.1f} gap={m['clean_oracle_gap_mm_median']:.2f} rot={m['rot_delta_deg']:+.2f} trans={m['trans_delta_mm']:+.2f}")
print({k:out.get(k) for k in ('H1','H3_run_level')});print('gate max',max([g['maxdiff_m'] for g in out['gate']] or [0]))
