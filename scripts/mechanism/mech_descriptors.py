"""Exploratory descriptors (added after H1-H3 results; labelled exploratory): hypothesis dispersion and confidence concentration, seed 901."""
import json
from pathlib import Path
import numpy as np
R=Path('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122');out={}
for v in ('on','off'):
  for s in range(1,6):
    run=f'C3_{v}_s{s}';rec={}
    for c in ('clean','gauss16'):
      Z=np.load(R/f'out/{run}/{c}_s901/mech.npz');pe=Z['perr'].astype(float)*1000;cf=Z['conf'].astype(float)
      p=cf/np.clip(cf.sum(1,keepdims=True),1e-12,None);ent=-(p*np.log(np.clip(p,1e-12,None))).sum(1)/np.log(500)
      top=np.sort(cf,1)
      rec[c]=dict(perr_median_mm=float(np.median(np.median(pe,1))),perr_iqr_mm=float(np.median(np.percentile(pe,75,1)-np.percentile(pe,25,1))),
        perr_min_mm=float(np.median(pe.min(1))),sel_mm=float(np.median(Z['sel_err'])*1000),
        conf_max=float(np.median(top[:,-1])),conf_top2_ratio=float(np.median(top[:,-2]/np.clip(top[:,-1],1e-12,None))),conf_norm_entropy=float(np.median(ent)),
        corr_conf_vs_err_spearman=float(np.median([np.corrcoef(np.argsort(np.argsort(cf[i])),np.argsort(np.argsort(pe[i])))[0,1] for i in range(0,len(pe),25)])))
    out[run]=rec
    a,b=rec['clean'],rec['gauss16']
    print(f"{run:10s} hyp median {a['perr_median_mm']:6.1f}->{b['perr_median_mm']:6.1f} IQR {a['perr_iqr_mm']:5.1f}->{b['perr_iqr_mm']:5.1f} min {a['perr_min_mm']:5.1f}->{b['perr_min_mm']:5.1f} sel {a['sel_mm']:5.1f}->{b['sel_mm']:5.1f} | conf max {a['conf_max']:.3f}->{b['conf_max']:.3f} top2/top1 {a['conf_top2_ratio']:.3f}->{b['conf_top2_ratio']:.3f} H {a['conf_norm_entropy']:.3f}->{b['conf_norm_entropy']:.3f} ρ(conf,err) {a['corr_conf_vs_err_spearman']:+.2f}->{b['corr_conf_vs_err_spearman']:+.2f}")
(R/'analysis/mech_descriptors.json').write_text(json.dumps(out,indent=1))
