"""LM-O evaluator mirroring pcpe_sensors_autonomous_20261025/scripts/evaluate.py.
Reuses core.model/geometry/metrics/seed_all read-only. Writes evals/<run>/<tag>/{perframe.npz,summary.json}."""
import sys, os, argparse, time, json
from pathlib import Path
W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W/'scripts'))
import lmo_dataset as L
sys.path.insert(0, str(L.ORIG/'scripts'))
from core import *   # noqa  (ROOT = original project, read-only)
p = argparse.ArgumentParser(); p.add_argument('--run', required=True); p.add_argument('--on', type=int, required=True)
p.add_argument('--tag', required=True); p.add_argument('--limit', type=int, default=0); p.add_argument('--out', default=str(W/'evals'))
a = p.parse_args()
seed_all(int(os.environ.get('PCPE_EVAL_SEED', '901')))
m = model(a.on); ck = ROOT/'runs'/a.run/'best.pth'; m.load_state_dict(torch.load(ck, map_location='cpu'), strict=True); m.eval()
full = L.LMODataset()
valid_idx = [i for i, v in enumerate(full.valid) if v > 0]; invalid_idx = [i for i, v in enumerate(full.valid) if v == 0]
d = L.Subset(full, valid_idx)
loader = torch.utils.data.DataLoader(d, batch_size=1, num_workers=2)
out = Path(a.out)/a.run/a.tag; out.mkdir(parents=True, exist_ok=True)
errs = []; obs = []; ims = []; gidx = []; dsidx = []; audit = {}; t0 = time.time()
with torch.no_grad():
    for k, batch in enumerate(loader):
        it = full.items[valid_idx[k]]
        points, choose, img, target, mesh, idx = [x.cuda() for x in batch]; pr, pt, pc, _ = m(img, points, choose, idx)
        e, q, t = geometry(pr, pt, pc, points, target, mesh, idx)
        errs.append(float(e)); obs.append(it['obj']); ims.append(it['im']); gidx.append(it['gt_idx']); dsidx.append(valid_idx[k])
        if k % 257 == 0 or (int(idx[0]) in (7, 8) and not any(v['obj'] == obs[-1] for v in audit.values())):
            audit[str(k)] = dict(obj=obs[-1], frame=ims[-1], q=q[0].cpu().numpy(), t=t[0].cpu().numpy(), mesh=mesh[0].cpu().numpy(), target=target[0].cpu().numpy(), error=errs[-1])
        if a.limit and k + 1 >= a.limit: break
np.savez_compressed(out/'perframe.npz', error_m=np.array(errs), obj=np.array(obs), im_id=np.array(ims), gt_idx=np.array(gidx),
                    ds_index=np.array(dsidx), visib=np.array([full.items[i]['visib'] for i in dsidx]))
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
check = []
for k, v in audit.items():
    q = v['q'].astype(float); q = q/np.linalg.norm(q); R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(); pred = v['mesh'].astype(float)@R.T + v['t'].astype(float)
    independent = cKDTree(v['target'].astype(float)).query(pred)[0].mean() if v['obj'] in (10, 11) else np.linalg.norm(pred - v['target'], axis=1).mean()
    delta = abs(independent - v['error']); assert delta < 2e-6, (k, delta)
    check.append(dict(index=int(k), obj=v['obj'], error_m=v['error'], independent_error_m=float(independent), delta_m=float(delta)))
summary = metrics(errs, obs)   # over evaluable instances (identical to original metrics())
# All-targets success: un-evaluable instances (empty mask&depth in crop) count as failures (primary).
n_inv = len(invalid_idx) if not a.limit else 0
summary.update(n_invalid=n_inv, invalid_instances=[(full.items[i]['im'], full.items[i]['obj']) for i in invalid_idx],
               n_all_targets=len(errs) + n_inv,
               success_pct_all_targets=float(summary['success_pct']*len(errs)/(len(errs)+n_inv)),
               n_bop19_targets=full.n_targets, n_dropped_low_visib=len(full.dropped_low_visib),
               checkpoint_sha256=sha(ck), data_sha256=sha(out/'perframe.npz'), geometry_check=check, run=a.run, tag=a.tag,
               elapsed_seconds=time.time()-t0, noise_env={k: v for k, v in os.environ.items() if k.startswith('PCPE_')},
               complete_test=not a.limit and len(errs) == len(d), protocol_sha256=sha(W/'PROTOCOL_LMO.md') if (W/'PROTOCOL_LMO.md').exists() else None)
dump(out/'summary.json', summary); print(json.dumps({k: summary[k] for k in ('run', 'tag', 'n', 'n_invalid', 'success_pct', 'success_pct_all_targets', 'mean_mm', 'median_mm', 'elapsed_seconds')}), flush=True)
