"""Aggregate LM-O evals -> results/lmo_summary.json (protocol PROTOCOL_LMO.md)."""
import json, hashlib
from pathlib import Path
import numpy as np, yaml
from scipy import stats
W = Path(__file__).resolve().parent.parent
DF = Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025/code/datasets/linemod/Linemod_preprocessed')
info = yaml.safe_load((DF/'models/models_info.yml').read_text())
TAGS = ['clean', 'gauss16', 'gauss22.28', 'gauss35.86', 'gauss68.96']
SIG = dict(zip(TAGS, [0, 16, 22.2778125, 35.86133333333333, 68.96144876325089]))
RUNS = {v: [f'C3_{v}_s{s}' for s in range(1, 6)] for v in ('on', 'off')}
train02 = set(int(x) for x in (DF/'data/02/train.txt').read_text().split())

def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a.mean()-b.mean()
    va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b); se = np.sqrt(va+vb)
    df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1)) if se > 0 else np.inf
    t, p = stats.ttest_ind(a, b, equal_var=False)
    h = stats.t.ppf(.975, df)*se
    return dict(diff=float(d), ci95=[float(d-h), float(d+h)], p=float(p), t=float(t), df=float(df), n=[len(a), len(b)])

def mci(a):
    a = np.asarray(a, float); h = stats.t.ppf(.975, len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return dict(mean=float(a.mean()), ci95=[float(a.mean()-h), float(a.mean()+h)], sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max()), values=[float(x) for x in a])

S = {}; S_ex = {}; per_obj = {}; mm = {}; audit = []
for v, runs in RUNS.items():
    for r in runs:
        for t in TAGS:
            sm = json.loads((W/'evals'/r/t/'summary.json').read_text()); z = np.load(W/'evals'/r/t/'perframe.npz')
            assert sm['complete_test'] and sm['n'] == 1432 and sm['n_invalid'] == 0
            assert hashlib.sha256((W/'evals'/r/t/'perframe.npz').read_bytes()).hexdigest() == sm['data_sha256']
            e, o, im = z['error_m'], z['obj'], z['im_id']; thr = np.array([info[int(k)]['diameter']/10000 for k in o]); ok = e < thr
            assert abs(ok.mean()*100 - sm['success_pct_all_targets']) < 1e-9   # independent recompute
            keep = ~np.isin(im, list(train02))
            S[(r, t)] = float(ok.mean()*100); S_ex[(r, t)] = float(ok[keep].mean()*100)
            mm[(r, t)] = dict(mean_mm=sm['mean_mm'], median_mm=sm['median_mm'], p95_mm=sm['p95_mm'])
            per_obj[(r, t)] = {str(k): float(ok[o == k].mean()*100) for k in np.unique(o)}
            audit.append(dict(run=r, tag=t, n=int(len(e)), n_excl_train_imgs=int(keep.sum()), sha=sm['data_sha256'], ckpt=sm['checkpoint_sha256'][:16]))

out = dict(protocol='PROTOCOL_LMO.md', protocol_sha256=hashlib.sha256((W/'PROTOCOL_LMO.md').read_bytes()).hexdigest(),
           n_instances=1432, metric='ADD(-S)<0.1d success %, instance-weighted; ADD-S for obj 10,11', inference_seed=901,
           per_model={r: {t: dict(success_pct=S[(r, t)], **mm[(r, t)], success_pct_excl_train_imgs=S_ex[(r, t)]) for t in TAGS} for rs in RUNS.values() for r in rs})
out['per_variant'] = {v: {t: dict(success=mci([S[(r, t)] for r in rs]), mean_mm=float(np.mean([mm[(r, t)]['mean_mm'] for r in rs])),
                              delta_vs_clean=mci([S[(r, t)]-S[(r, 'clean')] for r in rs])) for t in TAGS} for v, rs in RUNS.items()}
out['on_minus_off_S'] = {t: welch([S[(r, t)] for r in RUNS['on']], [S[(r, t)] for r in RUNS['off']]) for t in TAGS}
out['on_minus_off_deltaS'] = {t: welch([S[(r, t)]-S[(r, 'clean')] for r in RUNS['on']], [S[(r, t)]-S[(r, 'clean')] for r in RUNS['off']]) for t in TAGS[1:]}
out['PRIMARY_on_minus_off_deltaS_sigma35.86'] = out['on_minus_off_deltaS']['gauss35.86']
out['sensitivity_excl_29_train_images'] = dict(
    n_instances=audit[0]['n_excl_train_imgs'],
    per_variant_success={v: {t: mci([S_ex[(r, t)] for r in rs]) for t in TAGS} for v, rs in RUNS.items()},
    on_minus_off_deltaS={t: welch([S_ex[(r, t)]-S_ex[(r, 'clean')] for r in RUNS['on']], [S_ex[(r, t)]-S_ex[(r, 'clean')] for r in RUNS['off']]) for t in TAGS[1:]})
objs = sorted(per_obj[(RUNS['on'][0], 'clean')], key=int)
out['per_object'] = {dict(on='ON', off='OFF')[v]: {t: {k: mci([per_obj[(r, t)][k] for r in rs])['mean'] for k in objs} for t in TAGS} for v, rs in RUNS.items()}
out['per_object_per_model'] = {r: {t: per_obj[(r, t)] for t in TAGS} for rs in RUNS.values() for r in rs}
out['audit'] = audit
(W/'results/lmo_summary.json').write_text(json.dumps(out, indent=1))
# compact print
print('model', *TAGS)
for rs in RUNS.values():
    for r in rs: print(r, *[f'{S[(r, t)]:.2f}' for t in TAGS])
for v in RUNS: print(v, 'mean', *[f"{out['per_variant'][v][t]['success']['mean']:.2f}±{out['per_variant'][v][t]['success']['sd']:.2f}" for t in TAGS])
for t in TAGS[1:]:
    w = out['on_minus_off_deltaS'][t]; print('ON-OFF dS', t, f"{w['diff']:.2f} [{w['ci95'][0]:.2f},{w['ci95'][1]:.2f}] p={w['p']:.4f}")
for t in TAGS:
    w = out['on_minus_off_S'][t]; print('ON-OFF S', t, f"{w['diff']:.2f} [{w['ci95'][0]:.2f},{w['ci95'][1]:.2f}] p={w['p']:.4f}")
for t in TAGS[1:]:
    w = out['sensitivity_excl_29_train_images']['on_minus_off_deltaS'][t]; print('excl ON-OFF dS', t, f"{w['diff']:.2f} [{w['ci95'][0]:.2f},{w['ci95'][1]:.2f}] p={w['p']:.4f}")
for V, d in out['per_object'].items():
    for t in ('clean', 'gauss35.86'): print(V, t, {k: round(x, 1) for k, x in d[t].items()})
