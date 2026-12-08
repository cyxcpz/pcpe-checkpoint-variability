"""CPU check: re-aggregate every results/paths/*.json (S27(c), noise draws) and results/hybrid/*.json (S27(d)) from its bundled per-frame array.
Level 1 of README 'Three levels of reproduction': it checks aggregation, not the candidate geometry behind each frame.
Usage: python3 exp_f35/verify_f35_summaries.py   (from the archive root; numpy only)"""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent / 'results/paths'; worst = 0.0; n = 0; bad = []
for js in sorted(R.glob('F_*_s9*.json')):
    s = json.loads(js.read_text()); z = np.load(js.with_name(js.stem + '_perframe.npz')); ns = ~np.isin(z['obj'], [10, 11])
    for md, v in s['modes'].items():
        g = lambda k: z[f'{md}__{k}']
        calc = dict(success_pct=g('sel').mean() * 100, random_pct=g('rand').mean() * 100, oracle_pct=g('orc').mean() * 100,
                    oracle_nonsym_pct=g('orc')[ns].mean() * 100, rot_bias_deg_median=np.median(g('rot_bias')[ns]),
                    rot_spread_deg_median=np.median(g('rot_spread')[ns]), tr_bias_mm_median=np.median(g('tr_bias')[ns]))
        for k in ('tr_spread', 'tr_err_med', 'sel_rerr', 'sel_terr'):
            key = {'tr_spread': 'tr_spread_mm_median', 'tr_err_med': 'tr_err_mm_median', 'sel_rerr': 'sel_rot_err_deg_median', 'sel_terr': 'sel_tr_err_mm_median'}[k]
            if key in v: calc[key] = np.median(g(k)[ns])
        for k, x in calc.items():
            d = abs(float(x) - v[k]); n += 1; worst = max(worst, d)
            if d > 1e-4: bad.append((js.name, md, k, d))
for js in sorted((R.parent / 'hybrid').glob('F_*_s9*.json')):
    s = json.loads(js.read_text()); z = np.load(js.with_name(js.stem + '_perframe.npz'))
    for k, v in s['success_pct'].items():
        d = abs(float(z[k].mean() * 100) - v); n += 1; worst = max(worst, d)
        if d > 1e-4: bad.append((js.name, k, d))
print(f'{n} aggregates checked, max |diff| = {worst:.2e}', 'OK' if not bad else f'{len(bad)} mismatches: {bad[:5]}')
sys.exit(1 if bad else 0)
