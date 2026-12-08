"""Cohort F at 35.9 mm: input-path and Fourier-band counterfactuals (2026-12-07). Forward inference only.

The point cloud enters the trained network at four places:
  cat    - concatenated with the RGB embedding before the shared LayerNorm (residual path and fusion module)
  geo    - linear projection proj_geo(xyz) inside the fusion module (attention has no geometric bias in this model)
  pcpe   - Fourier positional encoding of the unit-normalised cloud (ON models only)
  anchor - each predicted translation is an offset from its own point
For every path p: rescue_p = noisy everywhere except p clean; inject_p = clean everywhere except p noisy.
For ON models the PCPE features are split into lin (xyz itself), low (k = 0, 1) and high (k = 2, 3) components with
rescue_band_b / inject_band_b defined the same way (all other paths as in the base condition).
Noise as in f35_dump.py: p_noisy = p_clean (1 + delta / z), delta ~ N(0, sigma) mm, so pixels and ground truth are shared.
Per frame and mode: selected / random-point / oracle success, rotation bias (angle of the chordal-mean rotation to the
ground truth), rotation spread (median angle to that mean), translation bias (mm). --modes clean,noisy gives a plain
repeat with another noise seed.
"""
import os, sys, json, time, argparse, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code')); sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['PCPE_T3ACT'] = 'leaky'
for v in ('PCPE_NOISE', 'PCPE_SIGMA', 'PCPE_EVAL_SEED'): os.environ.pop(v, None)
import numpy as np, torch, yaml
import core
import lib.fusion.gcte_lite as G
from core import model, dataset, rotation, sha

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True); ap.add_argument('--sigma', type=float, default=35.86133333333333)
ap.add_argument('--seed', type=int, default=902); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--modes', default='all'); ap.add_argument('--out', default='out_paths')
a = ap.parse_args()
on = 1 if '_on_' in a.run else 0
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
m = model(on); ck = ROOT / 'runs' / a.run / 'best.pth'
m.load_state_dict(torch.load(ck, map_location='cpu'), strict=True); m.eval()
d = dataset('test'); N = len(d) if not a.limit else a.limit; P = 500
info = yaml.safe_load(open(core.DATA / 'models/models_info.yml'))

PATHS = ['cat', 'geo', 'anchor'] + (['pcpe'] if on else [])
BANDS = ['lin', 'low', 'high'] if on else []
CF = {}            # per-pass source ('c' or 'n') of every path and band
CLOUD = {}         # 'c' / 'n' -> tensor [1, P, 3]
_orig_norm = G.normalize_points_unit_sphere
G.normalize_points_unit_sphere = lambda pts, eps=1e-6: pts      # PCPE features are built from CLOUD below
_pe_fwd = G.PCPositionalEncoding.forward
calls = {'pe': 0, 'gcte': 0}
def feats(self, xyz_unit):
    B, Np, _ = xyz_unit.shape
    k = torch.arange(self.fourier_dim, device=xyz_unit.device, dtype=xyz_unit.dtype)
    x = xyz_unit.unsqueeze(-1) * ((2.0 ** k) * np.pi).view(1, 1, 1, -1)
    return xyz_unit, torch.sin(x), torch.cos(x)                       # [B,N,3], [B,N,3,K] x2
def pe_fwd(self, _ignored):
    calls['pe'] += 1
    F = {s: feats(self, _orig_norm(CLOUD[s])) for s in ('c', 'n')}
    K = self.fourier_dim; low = torch.zeros(K, dtype=torch.bool, device=CLOUD['c'].device); low[:K // 2] = True
    lin = F[CF['lin']][0]
    def band(i):
        return torch.where(low.view(1, 1, 1, -1), F[CF['low']][i], F[CF['high']][i])
    sin, cos = band(1), band(2)
    B, Np, _ = lin.shape
    return self.proj(torch.cat([lin, sin.reshape(B, Np, -1), cos.reshape(B, Np, -1)], dim=-1))
G.PCPositionalEncoding.forward = pe_fwd
_gcte_fwd = m.gcte.forward
def gcte_fwd(x_cat, xyz=None):
    calls['gcte'] += 1
    return _gcte_fwd(x_cat, xyz=CLOUD[CF['geo']])
m.gcte.forward = gcte_fwd

def mode_spec(md):
    """clean / noisy / {rescue,inject}_<p> / {rescue,inject}_band_<b> / joint {rescue,inject}_<t1>+<t2>[+...]
    where tokens are paths (cat, geo, anchor, pcpe) or PCPE bands (lin, low, high)."""
    base = 'c' if md == 'clean' or md.startswith('inject') else 'n'
    other = 'n' if base == 'c' else 'c'
    s = {p: base for p in ['cat', 'geo', 'anchor', 'lin', 'low', 'high']}
    if md in ('clean', 'noisy'): return s
    body = md.split('_', 1)[1]
    if body.startswith('band_'): body = body[5:]
    for t in body.split('+'):
        if t == 'pcpe': s['lin'] = s['low'] = s['high'] = other
        else:
            assert t in s, md; s[t] = other
    return s
JOINT = (['rescue_pcpe+anchor', 'rescue_low+anchor', 'rescue_geo+anchor', 'rescue_cat+anchor'] if on
         else ['rescue_geo+anchor', 'rescue_cat+anchor'])
if a.modes == 'all':
    modes = ['clean', 'noisy'] + [f'{w}_{p}' for p in PATHS for w in ('rescue', 'inject')] + [f'{w}_band_{b}' for b in BANDS for w in ('rescue', 'inject')]
elif a.modes == 'all+joint':
    modes = ['clean', 'noisy'] + [f'{w}_{p}' for p in PATHS for w in ('rescue', 'inject')] + [f'{w}_band_{b}' for b in BANDS for w in ('rescue', 'inject')] + JOINT
elif a.modes == 'joint':
    modes = ['clean', 'noisy', 'rescue_anchor'] + JOINT
else:
    modes = a.modes.split(',')

def chordal_mean(R):
    U, S_, Vt = torch.linalg.svd(R.mean(0)); D = torch.eye(3, device=R.device, dtype=R.dtype)
    D[2, 2] = torch.sign(torch.linalg.det(U @ Vt)); return U @ D @ Vt
def ang(Ra, Rb):
    c = ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))

KEYS = ['sel', 'rand', 'orc', 'rot_bias', 'rot_spread', 'tr_bias', 'tr_spread', 'tr_err_med', 'sel_rerr', 'sel_terr']
R_ = {md: {k: np.zeros(N, np.float32) for k in KEYS} for md in modes}
obs = np.zeros(N, np.int16); thr = np.zeros(N)
out = Path(a.out) / f'{a.run}_s{a.seed}'; out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
with torch.no_grad():
    for k in range(N):
        s = (a.seed * 1000003 + k) % (2 ** 32); random.seed(s); np.random.seed(s); torch.manual_seed(s)
        points, choose, img, target, mesh, idx = d[k]
        rng = np.random.RandomState((s + int(round(a.sigma * 1000))) % (2 ** 32))
        pc_np = points.numpy().astype(np.float64); z_mm = pc_np[:, 2] * 1000.0
        pn_np = pc_np * (1.0 + rng.normal(0.0, a.sigma, z_mm.shape) / z_mm)[:, None]
        CLOUD['c'] = points[None].cuda(); CLOUD['n'] = torch.from_numpy(pn_np.astype(np.float32))[None].cuda()
        ch = choose[None].cuda(); im = img[None].cuda(); ix = idx[None].cuda()
        tg = target.cuda().float(); msh = mesh.cuda().float(); sym = int(idx) in (7, 8)
        mh = mesh.double().numpy(); tn = target.double().numpy(); mu_m = mh.mean(0); mu_t = tn.mean(0)
        U, S_, Vt = np.linalg.svd((mh - mu_m).T @ (tn - mu_t)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T)); Rg = Vt.T @ D @ U.T
        TG = torch.tensor(mu_t - Rg @ mu_m, device='cuda', dtype=torch.float32); RGt = torch.tensor(Rg, device='cuda', dtype=torch.float32)
        th = info[int(d.list_obj[k])]['diameter'] / 10000
        for md in modes:
            CF.clear(); CF.update(mode_spec(md)); calls['pe'] = calls['gcte'] = 0
            pr, pt, pcf, _ = m(im, CLOUD[CF['cat']], ch, ix)
            assert calls['gcte'] == 1 and calls['pe'] == on
            R = rotation(pr[0].float()); Tt = pt[0].float() + CLOUD[CF['anchor']][0].float()
            pred = msh[None] @ R.transpose(1, 2) + Tt[:, None, :]
            if sym: e = torch.cat([torch.cdist(pred[q:q + 125], tg[None].expand(min(125, P - q), -1, -1)).min(2).values.mean(1) for q in range(0, P, 125)])
            else: e = torch.linalg.vector_norm(pred - tg[None], dim=-1).mean(1)
            c = pcf.reshape(-1); succ = (e < th).float(); Rm = chordal_mean(R)
            r = R_[md]; r['sel'][k] = succ[int(c.argmax())]; r['rand'][k] = succ.mean(); r['orc'][k] = succ.max()
            r['rot_bias'][k] = ang(Rm, RGt); r['rot_spread'][k] = ang(R, Rm[None]).median(); r['tr_bias'][k] = torch.linalg.vector_norm(Tt.mean(0) - TG) * 1000
            r['tr_spread'][k] = torch.linalg.vector_norm(Tt - Tt.mean(0, keepdim=True), dim=-1).median() * 1000   # mm, hypothesis cloud
            r['tr_err_med'][k] = torch.linalg.vector_norm(Tt - TG[None], dim=-1).median() * 1000                  # mm, offset+anchor residual
            j = int(c.argmax()); r['sel_rerr'][k] = ang(R[j], RGt); r['sel_terr'][k] = torch.linalg.vector_norm(Tt[j] - TG) * 1000
        obs[k] = d.list_obj[k]; thr[k] = th
        if k % 1000 == 0: print(a.run, k, N, round(time.time() - t0), flush=True)

np.savez_compressed(out / 'perframe.npz', obj=obs, thr=thr, **{f'{md}__{kk}': R_[md][kk] for md in modes for kk in KEYS})
ns = ~np.isin(obs, [10, 11])   # eggbox, glue (object ids) excluded from rotation statistics
summ = dict(run=a.run, on=on, sigma_mm=a.sigma, seed=a.seed, frames=int(N), complete_test=not a.limit, checkpoint_sha256=sha(ck),
            elapsed_s=round(time.time() - t0, 1), torch=torch.__version__, gpu=torch.cuda.get_device_name(0), modes={})
for md in modes:
    r = R_[md]
    summ['modes'][md] = dict(spec=mode_spec(md), success_pct=float(r['sel'].mean() * 100), random_pct=float(r['rand'].mean() * 100),
                             oracle_pct=float(r['orc'].mean() * 100), oracle_nonsym_pct=float(r['orc'][ns].mean() * 100),
                             rot_bias_deg_median=float(np.median(r['rot_bias'][ns])), rot_spread_deg_median=float(np.median(r['rot_spread'][ns])),
                             tr_bias_mm_median=float(np.median(r['tr_bias'][ns])),
                             tr_spread_mm_median=float(np.median(r['tr_spread'][ns])), tr_err_mm_median=float(np.median(r['tr_err_med'][ns])),
                             sel_rot_err_deg_median=float(np.median(r['sel_rerr'][ns])), sel_tr_err_mm_median=float(np.median(r['sel_terr'][ns])))
(out / 'summary.json').write_text(json.dumps(summ, indent=1)); print(json.dumps(summ['modes'], indent=0)[:3000], flush=True)
