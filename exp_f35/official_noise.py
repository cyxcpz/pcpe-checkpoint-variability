"""Official DenseFusion LineMOD estimator (no refiner) under depth noise, 2026-12-07. Forward inference only.

Same protocol as R8 official_full.py (official test mode, GT masks and GT boxes, all 13,407 test frames, 500 points,
per-frame seed 271130+index), plus (--nseed: independent noise draws, same pixels) Gaussian depth noise sigma in {16, 35.86} mm on each sampled depth, applied as
p_noisy = p_clean * (1 + delta / z) (equivalent to adding delta to depth_masked before back-projection). The clean pixel
sample, model points and ground truth are reused, so clean/noisy differ only in depth noise.
Per condition: per-hypothesis ADD / ADD-S errors, FP32 confidences and logits.
"""
import sys, json, time, random, hashlib, importlib.util, argparse
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parent
OFF = ROOT / 'official' / 'official'; sys.path.insert(0, str(OFF))
from lib.network import PoseNet
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--nseed', type=int, default=0)
ap.add_argument('--data', default=str(ROOT / 'code/datasets/linemod/Linemod_preprocessed')); a = ap.parse_args()
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
body = (OFF / 'datasets/linemod/dataset.py').read_text()
assert body.count('yaml.load(meta_file)') == 1 and body.count("if self.mode == 'test' and item_count % 10 != 0:") == 1
body = body.replace('yaml.load(meta_file)', 'yaml.safe_load(meta_file)').replace("if self.mode == 'test' and item_count % 10 != 0:", 'if False:')
ad = ROOT / 'official_dataset_gtmask_full.py'; ad.write_text(body)
spec = importlib.util.spec_from_file_location('odf', ad); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
ds = mod.PoseDataset('test', 500, False, a.data, 0., False)
N = len(ds) if not a.limit else a.limit; print('frames', len(ds), flush=True)
prov = {c['file']: c['sha256'] for c in json.loads((ROOT / 'official/official_provenance.json').read_text())['checkpoints']}
ck = ROOT / 'official' / a.ckpt; assert sha(ck) == prov[a.ckpt]
m = PoseNet(num_points=500, num_obj=13).cuda(); m.load_state_dict(torch.load(ck, map_location='cpu'), strict=True); m.eval()
buf = []; m.conv4_c.register_forward_hook(lambda mod_, i, o: buf.append(o.detach()))
info = yaml.safe_load(open(Path(a.data) / 'models/models_info.yml'))
SIG = {'clean': 0.0, 'gauss16': 16.0, 'gauss35': 35.86133333333333}
conf = {k: np.zeros((N, 500), np.float32) for k in SIG}; logit = {k: np.zeros((N, 500), np.float32) for k in SIG}
perr = {k: np.zeros((N, 500), np.float32) for k in SIG}; obj = np.zeros(N, np.int16); frame = np.zeros(N, np.int32); thr = np.zeros(N)
def quat2mat(q):
    q = q / q.norm(dim=-1, keepdim=True); w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(-1, 3, 3)
t0 = time.time()
with torch.no_grad():
    for i in range(N):
        s = 271130 + i; random.seed(s); np.random.seed(s); torch.manual_seed(s)
        pt, ch, img, ta, me, idx = ds[i]; assert pt.ndim == 2
        o = ds.list_obj[i]; pc = pt.numpy().astype(np.float64); z = pc[:, 2] * 1000.0
        for k, sg in SIG.items():
            if sg > 0:
                rng = np.random.RandomState((s * 7 + int(round(sg * 1000)) + a.nseed * 1000003) % (2 ** 32))
                p = torch.from_numpy((pc * (1.0 + rng.normal(0.0, sg, z.shape) / z)[:, None]).astype(np.float32))
            else:
                p = pt
            buf.clear(); pr, dt, pcf, _ = m(img.unsqueeze(0).cuda(), p.unsqueeze(0).cuda(), ch.unsqueeze(0).cuda(), idx.unsqueeze(0).cuda())
            lg = buf[0][0, int(idx), :]; c = pcf.reshape(-1); assert torch.equal(torch.sigmoid(lg), c)
            Rm = quat2mat(pr[0].double()); t = dt[0].double() + p.cuda().double()
            pred = me.cuda().double()[None] @ Rm.transpose(1, 2) + t[:, None, :]; tg = ta.cuda().double()
            if o in (10, 11): e = torch.cdist(pred, tg[None].expand(500, -1, -1)).min(2).values.mean(1)
            else: e = (pred - tg[None]).norm(dim=-1).mean(1)
            conf[k][i] = c.cpu().numpy(); logit[k][i] = lg.cpu().numpy(); perr[k][i] = e.cpu().numpy()
        obj[i] = o; frame[i] = ds.list_rank[i]; thr[i] = info[o]['diameter'] / 10000
        if i % 1000 == 0: print(i, N, round(time.time() - t0), flush=True)
out = ROOT / 'official_out'; out.mkdir(exist_ok=True); tag = a.ckpt.split('_0.')[0] + (f'_n{a.nseed}' if a.nseed else '') + ('_smoke' if a.limit else '')
np.savez_compressed(out / f'{tag}.npz', **{f'conf_{k}': v for k, v in conf.items()}, **{f'logit_{k}': v for k, v in logit.items()},
                    **{f'perr_{k}': v for k, v in perr.items()}, obj=obj, frame=frame, thr=thr)
rows = np.arange(N); S = dict(checkpoint=a.ckpt, sha256=prov[a.ckpt], frames=int(N), torch=torch.__version__, gpu=torch.cuda.get_device_name(0), elapsed_s=round(time.time() - t0, 1))
sc = conf['clean']; ksc = sc.argmax(1); succ_c = perr['clean'] < thr[:, None]
for k in SIG:
    c = conf[k]; e = perr[k]; succ = e < thr[:, None]; mx = c.max(1); ties = (c == mx[:, None]).sum(1); sel = c.argmax(1)
    sel_s = succ[rows, sel]; ret = succ[rows, ksc]
    S[k] = dict(success_selected=float(sel_s.mean() * 100), success_clean_index=float(ret.mean() * 100), success_random_point=float(succ.mean() * 100),
                success_oracle=float(succ.any(1).mean() * 100), success_logit_argmax=float(succ[rows, logit[k].argmax(1)].mean() * 100),
                share_conf_exact_1=float((c == 1.0).mean() * 100), share_conf_ge_099=float((c >= 0.99).mean() * 100),
                frames_max_tied=float((ties >= 2).mean() * 100), median_hyp_iqr_mm=float(np.median(np.subtract(*np.percentile(e, [75, 25], axis=1))) * 1000),
                dS_pp=float((sel_s.mean() - succ_c[rows, ksc].mean()) * 100), drift_pp=float((ret.mean() - succ_c[rows, ksc].mean()) * 100),
                switch_pp=float((sel_s.mean() - ret.mean()) * 100), switched_frames_pct=float((sel != ksc).mean() * 100))
(out / f'{tag}_summary.json').write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1), flush=True)
