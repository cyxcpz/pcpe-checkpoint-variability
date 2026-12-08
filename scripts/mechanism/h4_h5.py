"""H4/H5 (PROTOCOL.md). CPU only. H5 recomputes per-frame clouds with the exact eval dataset code (seed 901)."""
import sys,os,json,yaml
from pathlib import Path
import numpy as np
from scipy import stats
SRC=Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025');R=Path('/home/wds/workspace/dfg_pose/pcpe_mechanism_20261122')
info=yaml.safe_load((SRC/'code/datasets/linemod/Linemod_preprocessed/models/models_info.yml').read_text())
GAUSS={'gauss16':16.,'gaussclip_kinect':18.798127793391185,'gaussrms_zed2':22.2778125,'gaussrms_phoxi':35.86133333333333,'gaussrms_kinect':68.96144876325089}
part=sys.argv[1]
if part=='h5':
  sys.path.insert(0,str(SRC/'code'));sys.path.insert(0,str(SRC/'scripts'))
  import torch
  os.environ['PCPE_EVAL_SEED']='901'
  def clouds(sigma):
    if sigma:os.environ['PCPE_NOISE']='gauss';os.environ['PCPE_SIGMA']=repr(sigma)
    else:os.environ.pop('PCPE_NOISE',None);os.environ.pop('PCPE_SIGMA',None)
    import importlib,core;importlib.reload(core)
    d=core.dataset('test');L=torch.utils.data.DataLoader(d,batch_size=1,num_workers=4);P=[]
    for k,b in enumerate(L):P.append(b[0][0].numpy().astype(np.float32))
    return np.stack(P),np.array(d.list_obj)
  C,obj=clouds(0.);out={'obj':obj}
  def unit(x):
    c=x-x.mean(1,keepdims=True);r=np.linalg.norm(c,axis=2).max(1);return c/r[:,None,None],r
  uc,rc=unit(C);out['r_clean_mm']=rc*1000
  for name,s in GAUSS.items():
    N,_=clouds(s);un,rn=unit(N)
    out[f'{name}_rratio']=rn/rc;out[f'{name}_du']=np.sqrt(((un-uc)**2).sum(2).mean(1))
    print(name,'median r ratio',np.median(rn/rc),'median d_u',np.median(out[f'{name}_du']),flush=True)
  np.savez_compressed(R/'analysis/h5_clouds.npz',**out);print('h5 done')
else:
  runs_on=[f'C3_on_s{i}' for i in range(1,6)];runs_off=[f'C3_off_s{i}' for i in range(1,6)]
  def load(run,c,n):return np.load(SRC/f'evals/{run}/{c}_n{n}/perframe.npz')
  z=load('C3_on_s1','clean',1);obj=z['obj'];thr=np.array([info[int(k)]['diameter']/10000 for k in obj]);objs=np.unique(obj);diam=np.array([info[int(o)]['diameter'] for o in objs])
  def dsucc(run,c):return np.mean([(load(run,c,n)['error_m']<thr).astype(float)-(load(run,'clean',n)['error_m']<thr) for n in (1,2,3)],0)
  def derr(run,c):return np.mean([load(run,c,n)['error_m']-load(run,'clean',n)['error_m'] for n in (1,2,3)],0)*1000
  res={'objects':objs.tolist(),'diameter_mm':diam.tolist(),'conditions':{}}
  h5=np.load(R/'analysis/h5_clouds.npz') if (R/'analysis/h5_clouds.npz').exists() else None
  for c,s in GAUSS.items():
    Son=np.stack([dsucc(r,c) for r in runs_on]);Soff=np.stack([dsucc(r,c) for r in runs_off])
    Eon=np.stack([derr(r,c) for r in runs_on]);Eoff=np.stack([derr(r,c) for r in runs_off])
    # per-object ON excess degradation (success pp, positive = ON loses more); per-run object means then variant means
    ex_s=np.array([(Soff[:,obj==o].mean(1).mean()-Son[:,obj==o].mean(1).mean())*100 for o in objs])
    ex_e=np.array([(Eon[:,obj==o].mean(1).mean()-Eoff[:,obj==o].mean(1).mean()) for o in objs])
    rho_s=stats.spearmanr(diam,ex_s).correlation;rho_e=stats.spearmanr(diam,ex_e).correlation
    perm=np.array([stats.spearmanr(diam,np.random.default_rng(i).permutation(ex_s)).correlation for i in range(20000)])
    rec=dict(sigma_mm=s,excess_succ_pp_overall=float(ex_s.mean()),excess_succ_pp_by_obj=ex_s.tolist(),excess_err_mm_by_obj=ex_e.tolist(),
      spearman_diam_vs_excess_succ=float(rho_s),perm_p=float((np.abs(perm)>=abs(rho_s)-1e-12).mean()),spearman_diam_vs_excess_err=float(rho_e),
      run_level_excess_by_small_vs_large=None)
    # run-level check: ON excess on 6 smallest vs 6 largest objects, per training-run pairing-free (Welch on run-level object-group means)
    small=objs[np.argsort(diam)[:6]];large=objs[np.argsort(diam)[-6:]]
    def grp(S,G):return S[:,np.isin(obj,G)].mean(1)*100
    rec['run_level']=dict(on_small=grp(Son,small).tolist(),off_small=grp(Soff,small).tolist(),on_large=grp(Son,large).tolist(),off_large=grp(Soff,large).tolist())
    dd=(grp(Soff,small).mean()-grp(Son,small).mean())-(grp(Soff,large).mean()-grp(Son,large).mean());rec['run_level']['excess_small_minus_large_pp']=float(dd)
    if h5 is not None:
      du=h5[f'{c}_du'];fe=Eon.mean(0)-Eoff.mean(0)
      rec['frame_spearman_du_vs_excess_err']=float(stats.spearmanr(du,fe).correlation)
      rec['median_du']=float(np.median(du));rec['median_rratio']=float(np.median(h5[f'{c}_rratio']))
      rec['obj_median_du']=[float(np.median(du[obj==o])) for o in objs]
      rec['spearman_obj_du_vs_excess_succ']=float(stats.spearmanr(rec['obj_median_du'],ex_s).correlation)
    res['conditions'][c]=rec
  # dose-response over sigma (overall excess)
  sig=[GAUSS[c] for c in GAUSS];exo=[res['conditions'][c]['excess_succ_pp_overall'] for c in GAUSS]
  res['dose_spearman']=float(stats.spearmanr(sig,exo).correlation)
  (R/'analysis/h4.json').write_text(json.dumps(res,indent=1))
  for c in GAUSS:
    r=res['conditions'][c];print(f"{c:18s} σ={r['sigma_mm']:5.1f} excess={r['excess_succ_pp_overall']:+6.2f}pp ρ(diam,excess_succ)={r['spearman_diam_vs_excess_succ']:+.2f} p={r['perm_p']:.3f} ρ(diam,excess_err)={r['spearman_diam_vs_excess_err']:+.2f} small−large={r['run_level']['excess_small_minus_large_pp']:+.2f} "+(f"du={r['median_du']:.3f} rr={r['median_rratio']:.2f} ρ(frame du,exc)={r['frame_spearman_du_vs_excess_err']:+.2f} ρ(obj du,exc)={r['spearman_obj_du_vs_excess_succ']:+.2f}" if 'median_du' in r else ''))
  print('dose ρ',res['dose_spearman'])
