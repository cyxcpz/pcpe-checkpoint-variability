"""Cohort F at 35.9 mm: forward-inference-only candidate dump plus PCPE-path counterfactuals (2026-12-07).

For every LineMOD test frame the clean item is loaded once (per-frame seed), and the noisy cloud is derived from it:
Gaussian depth noise delta ~ N(0, sigma) mm on each sampled depth z, back-projected, i.e. p_noisy = p_clean * (1 + delta / z)
(identical to adding the noise to depth_masked before back-projection in the evaluation dataset). The pixel sample, model
points and ground truth are therefore identical between clean and noisy passes; only depth noise differs.

Modes (all models): clean, noisy.
Counterfactual modes (ON models only; PCPE input is the only thing that changes):
  pcpe_clean   - network input noisy, PCPE branch sees the clean cloud
  pcpe_noisy   - network input clean, PCPE branch sees the noisy cloud
  radius_clean - network input noisy, PCPE normalisation uses the noisy centre but the clean maximum radius
Saved per mode: per-hypothesis errors (ADD / ADD-S for eggbox, glue), confidences, selected index.
Saved for clean/noisy also quaternions, translations, clouds, model points and GT pose (same layout as R8 cand_rt.py).
"""
import os, sys, json, time, argparse, random, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code')); sys.path.insert(0, str(ROOT / 'scripts'))
os.environ['PCPE_T3ACT'] = 'leaky'
os.environ.pop('PCPE_NOISE', None); os.environ.pop('PCPE_SIGMA', None); os.environ.pop('PCPE_EVAL_SEED', None)
import numpy as np, torch, yaml
import core
import lib.fusion.gcte_lite as G
from core import model, dataset, rotation, sha

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True); ap.add_argument('--sigma', type=float, default=35.86133333333333)
ap.add_argument('--seed', type=int, default=901); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--out', default='out')
a = ap.parse_args()
on = 1 if '_on_' in a.run else 0
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True

m = model(on); ck = ROOT / 'runs' / a.run / 'best.pth'
m.load_state_dict(torch.load(ck, map_location='cpu'), strict=True); m.eval()
d = dataset('test'); N = len(d) if not a.limit else a.limit; P = 500
info = yaml.safe_load(open(core.DATA / 'models/models_info.yml'))

_orig_norm = G.normalize_points_unit_sphere
CF = {'mode': None, 'clean': None, 'noisy': None}
def patched(pts, eps=1e-6):
    mode = CF['mode']
    if mode is None: return _orig_norm(pts, eps)
    if mode == 'pcpe_clean': return _orig_norm(CF['clean'], eps)
    if mode == 'pcpe_noisy': return _orig_norm(CF['noisy'], eps)
    if mode == 'radius_clean':
        c = pts.mean(dim=1, keepdim=True); pc = pts - c
        cc = CF['clean'] - CF['clean'].mean(dim=1, keepdim=True)
        r = cc.norm(dim=-1, keepdim=True).max(dim=1, keepdim=True)[0] + eps
        return pc / r
    raise ValueError(mode)
G.normalize_points_unit_sphere = patched
calls = {'n': 0}
_pe_fwd = G.PCPositionalEncoding.forward
def pe_fwd(self, x):
    calls['n'] += 1; return _pe_fwd(self, x)
G.PCPositionalEncoding.forward = pe_fwd

modes = ['clean', 'noisy'] + (['pcpe_clean', 'pcpe_noisy', 'radius_clean'] if on else [])
out = Path(a.out) / a.run; out.mkdir(parents=True, exist_ok=True)
E = {k: np.zeros((N, P), np.float32) for k in modes}; C = {k: np.zeros((N, P), np.float32) for k in modes}
SEL = {k: np.zeros(N, np.int16) for k in modes}
Q = {k: np.zeros((N, P, 4), np.float32) for k in ('clean', 'noisy')}; T = {k: np.zeros((N, P, 3), np.float32) for k in ('clean', 'noisy')}
PC = {k: np.zeros((N, P, 3), np.float32) for k in ('clean', 'noisy')}
MP = np.zeros((N, P, 3), np.float32); RG = np.zeros((N, 3, 3)); TG = np.zeros((N, 3)); obs = np.zeros(N, np.int16); frames = np.zeros(N, np.int32)
thr = np.zeros(N); chash = np.zeros(N, np.int64)

def hyp_err(pr, pt, pts, msh, tg, sym):
    R = rotation(pr[0].float()); Tt = pt[0].float() + pts[0].float()
    pred = msh[None] @ R.transpose(1, 2) + Tt[:, None, :]
    if sym:
        e = torch.cat([torch.cdist(pred[s:s + 125], tg[None].expand(min(125, P - s), -1, -1)).min(2).values.mean(1) for s in range(0, P, 125)])
    else:
        e = torch.linalg.vector_norm(pred - tg[None], dim=-1).mean(1)
    qn = pr[0].float(); qn = qn / torch.linalg.vector_norm(qn, dim=-1, keepdim=True)
    return e, qn, Tt

t0 = time.time()
with torch.no_grad():
    for k in range(N):
        s = (a.seed * 1000003 + k) % (2 ** 32)
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        points, choose, img, target, mesh, idx = d[k]
        rng = np.random.RandomState((s + int(round(a.sigma * 1000))) % (2 ** 32))
        pc_np = points.numpy().astype(np.float64)
        z_mm = pc_np[:, 2] * 1000.0
        delta = rng.normal(0.0, a.sigma, z_mm.shape)
        pn_np = pc_np * (1.0 + delta / z_mm)[:, None]
        pts_c = points[None].cuda(); pts_n = torch.from_numpy(pn_np.astype(np.float32))[None].cuda()
        ch = choose[None].cuda(); im = img[None].cuda(); ix = idx[None].cuda()
        tg = target.cuda().float(); msh = mesh.cuda().float(); sym = int(idx) in (7, 8)
        CF['clean'] = pts_c; CF['noisy'] = pts_n
        for md in modes:
            inp = pts_c if md in ('clean', 'pcpe_noisy') else pts_n
            CF['mode'] = md if md in ('pcpe_clean', 'pcpe_noisy', 'radius_clean') else None
            calls['n'] = 0
            pr, pt, pcf, _ = m(im, inp, ch, ix)
            if md in ('pcpe_clean', 'pcpe_noisy', 'radius_clean'): assert calls['n'] == 1, calls
            e, qn, Tt = hyp_err(pr, pt, inp, msh, tg, sym)
            c = pcf.reshape(-1).float()
            E[md][k] = e.cpu().numpy(); C[md][k] = c.cpu().numpy(); SEL[md][k] = int(c.argmax())
            if md in ('clean', 'noisy'):
                Q[md][k] = qn.cpu().numpy(); T[md][k] = Tt.cpu().numpy(); PC[md][k] = inp[0].cpu().numpy()
        CF['mode'] = None
        mh = mesh.double().numpy(); tn = target.double().numpy(); mu_m = mh.mean(0); mu_t = tn.mean(0)
        U, S_, Vt = np.linalg.svd((mh - mu_m).T @ (tn - mu_t)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T)); Rg = Vt.T @ D @ U.T
        RG[k] = Rg; TG[k] = mu_t - Rg @ mu_m; MP[k] = mh; obs[k] = d.list_obj[k]; frames[k] = d.list_rank[k]
        thr[k] = info[int(d.list_obj[k])]['diameter'] / 10000; chash[k] = zlib.crc32(choose.numpy().tobytes())
        if k % 1000 == 0: print(a.run, k, N, round(time.time() - t0), flush=True)

rows = np.arange(N)
for md in ('clean', 'noisy'):
    np.savez(out / f'cand_{md}.npz', Q=Q[md], T=T[md], conf=C[md], perr=E[md], sel=SEL[md], sel_err=E[md][rows, SEL[md]],
             RG=RG, TG=TG, MP=MP, PC=PC[md], obj=obs, frame=frames, choose_hash=chash)
np.savez_compressed(out / 'modes.npz', **{f'perr_{k}': E[k] for k in modes}, **{f'conf_{k}': C[k] for k in modes},
                    **{f'sel_{k}': SEL[k] for k in modes}, obj=obs, frame=frames, thr=thr)
summ = dict(run=a.run, on=on, sigma_mm=a.sigma, seed=a.seed, frames=int(N), complete_test=not a.limit, checkpoint_sha256=sha(ck),
            elapsed_s=round(time.time() - t0, 1), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
            success_pct={k: float((E[k][rows, SEL[k]] < thr).mean() * 100) for k in modes},
            oracle_pct={k: float((E[k] < thr[:, None]).any(1).mean() * 100) for k in modes},
            random_point_pct={k: float((E[k] < thr[:, None]).mean() * 100) for k in modes})
(out / 'summary.json').write_text(json.dumps(summ, indent=1)); print(json.dumps(summ), flush=True)
