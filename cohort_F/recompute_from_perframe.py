"""Recompute cohort-F success rates from saved per-frame ADD(-S) errors (CPU only) and compare with analysis_f.json."""
import json, numpy as np, sys
J = json.load(open('H10_H11/object_diameters_mm.json'))
D = dict(zip(J['objects'], J['diameter_mm']))
F = json.load(open('cohort_F/analysis_f.json'))['per_model']
worst = 0.0
for run in sorted(F):
    for key, cond in (('clean', 'clean'), ('g16', 'gauss16'), ('g35', 'gaussrms_phoxi'), ('g69', 'gaussrms_kinect')):
        rates = []
        for n in (1, 2, 3):
            z = np.load(f'cohort_F/evals/{run}/{cond}_n{n}/perframe.npz')
            thr = np.array([0.1 * D[int(o)] for o in z['obj']]) / 1000.0
            rates.append(100.0 * (z['error_m'] < thr).mean())
        worst = max(worst, abs(np.mean(rates) - F[run][key]))
print(f'max |recomputed - reported| = {worst:.4f} pp')
sys.exit(0 if worst < 0.01 else 1)
