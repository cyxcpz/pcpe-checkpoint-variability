"""Review round f: aggregate joint swaps (out_joint) and output-level hybrids (out_hybrid). Usage: analyze_revf.py JOINT_DIR HYBRID_DIR OUT.json"""
import json, sys, glob, os
import numpy as np
from scipy import stats
J, H, OUT = sys.argv[1:4]
ON = [f'F_on_s{i}' for i in range(1, 6)]; OFF = [f'F_off_s{i}' for i in range(1, 6)]
def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); t = stats.t.ppf(.975, df)
    return [round(d, 2), round(d - t * se, 2), round(d + t * se, 2)]
def paired(a, b):
    x = np.asarray(a, float) - np.asarray(b, float); t = stats.t.ppf(.975, len(x) - 1); se = x.std(ddof=1) / np.sqrt(len(x))
    return [round(x.mean(), 2), round(x.mean() - t * se, 2), round(x.mean() + t * se, 2), round(x.min(), 2), round(x.max(), 2)]
res = {'joint': {}, 'hybrid': {}}
for seed in (901, 902, 903):
    S = {}
    for r in ON + OFF:
        f = f'{J}/{r}_s{seed}/summary.json'
        if os.path.exists(f): S[r] = json.load(open(f))['modes']
    if len(S) < 10: res['joint'][seed] = f'incomplete {len(S)}'; continue
    out = {}
    for arm, runs in (('ON', ON), ('OFF', OFF)):
        modes = [md for md in S[runs[0]] if all(md in S[r] for r in runs)]
        tab = {}
        for md in modes:
            v = lambda k: [S[r][md][k] for r in runs]
            tab[md] = dict(success_mean=round(float(np.mean(v('success_pct'))), 2), success_range=[round(min(v('success_pct')), 1), round(max(v('success_pct')), 1)],
                           oracle_nonsym_mean=round(float(np.mean(v('oracle_nonsym_pct'))), 2),
                           rot_bias_range=[round(min(v('rot_bias_deg_median')), 1), round(max(v('rot_bias_deg_median')), 1)],
                           tr_bias_mean=round(float(np.mean(v('tr_bias_mm_median'))), 2),
                           tr_spread_mean=round(float(np.mean(v('tr_spread_mm_median'))), 2), tr_err_mean=round(float(np.mean(v('tr_err_mm_median'))), 2),
                           sel_rerr_range=[round(min(v('sel_rot_err_deg_median')), 1), round(max(v('sel_rot_err_deg_median')), 1)],
                           sel_terr_mean=round(float(np.mean(v('sel_tr_err_mm_median'))), 2),
                           # paired per-model change vs the fully noisy pass
                           d_success_vs_noisy=paired(v('success_pct'), [S[r]['noisy']['success_pct'] for r in runs]),
                           d_rotbias_vs_noisy=paired(v('rot_bias_deg_median'), [S[r]['noisy']['rot_bias_deg_median'] for r in runs]),
                           d_oracle_vs_noisy=paired(v('oracle_nonsym_pct'), [S[r]['noisy']['oracle_nonsym_pct'] for r in runs]))
        out[arm] = tab
    sp = lambda md, runs: [S[r][md]['success_pct'] for r in runs]
    out['A'] = {md: welch(sp(md, ON), sp(md, OFF)) for md in ('clean', 'noisy', 'rescue_anchor', 'rescue_geo+anchor', 'rescue_cat+anchor')}
    out['A']['ON pcpe+anchor vs OFF geo+anchor'] = welch(sp('rescue_pcpe+anchor', ON), sp('rescue_geo+anchor', OFF))
    out['A']['ON pcpe+anchor vs OFF noisy'] = welch(sp('rescue_pcpe+anchor', ON), sp('noisy', OFF))
    out['A']['ON low+anchor vs OFF noisy'] = welch(sp('rescue_low+anchor', ON), sp('noisy', OFF))
    res['joint'][seed] = out
for seed in (901, 902, 903):
    S = {}
    for r in ON + OFF:
        f = f'{H}/{r}_s{seed}/summary.json'
        if os.path.exists(f): S[r] = json.load(open(f))['success_pct']
    if len(S) < 10: res['hybrid'][seed] = f'incomplete {len(S)}'; continue
    keys = list(S[ON[0]]); o = {}
    for k in keys:
        a = [S[r][k] for r in ON]; b = [S[r][k] for r in OFF]
        o[k] = dict(ON=round(float(np.mean(a)), 2), OFF=round(float(np.mean(b)), 2), ON_range=[round(min(a), 1), round(max(a), 1)],
                    OFF_range=[round(min(b), 1), round(max(b), 1)], A=welch(a, b))
    A0 = None
    cj = f'{J}/F_on_s1_s{seed}/summary.json'
    if all(os.path.exists(f'{J}/{r}_s{seed}/summary.json') for r in ON + OFF):
        A0 = welch([json.load(open(f'{J}/{r}_s{seed}/summary.json'))['modes']['clean']['success_pct'] for r in ON],
                   [json.load(open(f'{J}/{r}_s{seed}/summary.json'))['modes']['clean']['success_pct'] for r in OFF])[0]
    An = o['RnTn']['A'][0]
    if A0 is not None:
        for k in ('RcTn', 'RnTc', 'RcTc'):
            o[k]['share_of_E_closed'] = round((o[k]['A'][0] - An) / (A0 - An), 3)   # E = A(0) - A(noisy)
        o['A0'] = A0
    o['ON_paired_RcTn_minus_RnTn'] = paired([S[r]['RcTn'] for r in ON], [S[r]['RnTn'] for r in ON])
    o['ON_paired_RnTc_minus_RnTn'] = paired([S[r]['RnTc'] for r in ON], [S[r]['RnTn'] for r in ON])
    o['OFF_paired_RcTn_minus_RnTn'] = paired([S[r]['RcTn'] for r in OFF], [S[r]['RnTn'] for r in OFF])
    o['OFF_paired_RnTc_minus_RnTn'] = paired([S[r]['RnTc'] for r in OFF], [S[r]['RnTn'] for r in OFF])
    res['hybrid'][seed] = o
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=0)[:200])
