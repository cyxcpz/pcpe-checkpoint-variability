"""H9 secondary descriptors (PROTOCOL_H9 H9b secondary): same per-run quantities as h8_analyze.py, for H9 runs. Output h8/h9_mech.json"""
import json;from pathlib import Path;import numpy as np
R=Path.home()/"pcpe_retrain";out={}
for d in sorted((R/"h8").glob("H9*")):
  run=d.name;A=np.load(d/"clean_s901/mech.npz");B=np.load(d/"gauss16_s901/mech.npz")
  sa=json.load(open(d/"clean_s901/summary.json"));sb=json.load(open(d/"gauss16_s901/summary.json"))
  pe0=A["perr"].astype(float);pe1=B["perr"].astype(float);k0=A["sel"].astype(int);k1=B["sel"].astype(int);i=np.arange(len(k0))
  cf=A["conf"].astype(float);p=cf/np.clip(cf.sum(1,keepdims=True),1e-12,None);H=-(p*np.log(np.clip(p,1e-12,None))).sum(1)/np.log(cf.shape[1])
  out[run]=dict(clean_S=sa["success_pct"],dS16=sb["success_pct"]-sa["success_pct"],drift_mm=float((pe1[i,k0]-pe0[i,k0]).mean()*1000),
    switch_mm=float((pe1[i,k1]-pe1[i,k0]).mean()*1000),switch_rate=float((k0!=k1).mean()*100),H_median=float(np.median(H)),
    saturated=bool(np.median(H)>=0.999),frac_conf_ge_0p99=float((cf>=0.99).mean()))
(R/"h8/h9_mech.json").write_text(json.dumps(out,indent=1))
for k,v in out.items(): print(k,{a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items()})
