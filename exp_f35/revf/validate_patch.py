"""Full-test check of the patched forward pass (f35_paths.py) against the unpatched dump (f35_dump.py), draw 901."""
import numpy as np, os, json
res = {}
for r in [f'F_{a}_s{i}' for a in ('on', 'off') for i in range(1, 6)]:
    f = f'revf/joint/{r}_s901/perframe.npz'; g = f'results/analysis/{r}_perframe.npz'
    if not (os.path.exists(f) and os.path.exists(g)): res[r] = 'n/a'; continue
    a, b = np.load(f), np.load(g); o = {}
    for m, c in (('clean', 'c'), ('noisy', 'n')):
        o[m] = dict(oracle_mismatch_frames=int((a[f'{m}__orc'] != b[f'succ_{c}_any']).sum()),
                    rot_bias_max_abs_diff_deg=round(float(np.nanmax(np.abs(a[f'{m}__rot_bias'] - b[f'{m}_rot_bias']))), 4))
    res[r] = o
json.dump(res, open('revf/validate_patch.json', 'w'), indent=1); print(json.dumps(res))
