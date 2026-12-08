"""Exploratory clean-conditional logit regressions of S24(d) and S26 (run from the archive root).

logit S(sigma) ~ 1 + logit S(0) + ON + cohort blocks, one point per trained model, OLS.
The ON effect is reported (i) as a logit coefficient with a t interval and (ii) in percentage points at a
reference clean level x0 = inverse-logit of the mean clean logit of the subset, averaged over cohort blocks.
The pp interval uses the delta method with the full OLS covariance (not only the ON coefficient).
Proportions enter the logit (S/100). Inputs are archive-relative; output: posthoc_S24_S26/regressions.json.
"""
import json, numpy as np
from scipy import stats

CC = json.load(open('R8_diagnostics/data/cohort_comparison.json'))['cohorts']
TL = {r['run']: r for r in json.load(open('R8_diagnostics/results/train_logs_rows.json'))}
DEAD = {x[0] for x in json.load(open('R8_diagnostics/results/probe_merged.json')) if x[5] == 0}
F = json.load(open('cohort_F/analysis_f.json'))['per_model']

rows = []
for arch, lab in (('C3', 'A'), ('H7', 'B'), ('H10', 'D')):
    for arm in ('on', 'off'):
        s0 = CC[arch]['arms'][arm]['clean']['per_model_pct']; s35 = CC[arch]['arms'][arm]['gaussrms_phoxi']['per_model_pct']
        for i in range(5):
            run = f'{arch}_{arm}_s{i + 1}'
            rows.append(dict(cohort=lab, arm=arm, run=run, s0=s0[i], s35=s35[i], s16=TL[run]['g16'], collapsed=run in DEAD))
for i in range(1, 6):
    for arm in ('on', 'off'):
        v = F[f'F_{arm}_s{i}']
        rows.append(dict(cohort='F', arm=arm, run=f'F_{arm}_s{i}', s0=v['clean'], s35=v['g35'], s16=v['g16'], collapsed=False))

lg = lambda p: np.log((np.asarray(p) / 100) / (1 - np.asarray(p) / 100))
inv = lambda z: 100 / (1 + np.exp(-z))


def fit(sub, key):
    cs = sorted({r['cohort'] for r in sub})[1:]
    X = np.array([[1, lg(r['s0']), r['arm'] == 'on'] + [r['cohort'] == c for c in cs] for r in sub], float)
    y = lg([r[key] for r in sub])
    b = np.linalg.lstsq(X, y, rcond=None)[0]; n, k = X.shape; df = n - k
    s2 = ((y - X @ b) ** 2).sum() / df; V = s2 * np.linalg.inv(X.T @ X); t = stats.t.ppf(.975, df)
    c = np.zeros(k); c[0] = 1; c[1] = lg([r['s0'] for r in sub]).mean()
    for j, co in enumerate(cs): c[3 + j] = np.mean([r['cohort'] == co for r in sub])
    e = np.zeros(k); e[2] = 1
    p0, p1 = inv(c @ b) / 100, inv((c + e) @ b) / 100
    pp = 100 * (p1 - p0)
    g = 100 * (p1 * (1 - p1) * (c + e) - p0 * (1 - p0) * c)
    se = float(np.sqrt(g @ V @ g))
    return dict(n=n, slope=round(float(b[1]), 2), on_logit=round(float(b[2]), 2),
                on_logit_ci=[round(float(b[2] - t * np.sqrt(V[2, 2])), 2), round(float(b[2] + t * np.sqrt(V[2, 2])), 2)],
                p=float(2 * stats.t.sf(abs(b[2] / np.sqrt(V[2, 2])), df)),
                pp=round(pp, 1), pp_ci=[round(pp - t * se, 1), round(pp + t * se, 1)], ref_clean_pct=round(float(inv(c[1])), 1))


sel = {
    'All A,B,D': lambda r: r['cohort'] in 'ABD',
    'Active heads A,B,D': lambda r: r['cohort'] in 'ABD' and not r['collapsed'],
    'A+D only': lambda r: r['cohort'] in 'AD',
    'A+D active heads': lambda r: r['cohort'] in 'AD' and not r['collapsed'],
    'F only': lambda r: r['cohort'] == 'F',
    'A,D,F': lambda r: r['cohort'] in 'ADF',
    'A,D,F active heads': lambda r: r['cohort'] in 'ADF' and not r['collapsed'],
}
out = {f'{name} | {lev}': fit([r for r in rows if f(r)], key) for name, f in sel.items() for lev, key in (('35.9 mm', 's35'), ('16 mm', 's16'))}
json.dump(dict(rows=rows, fits=out), open('posthoc_S24_S26/regressions.json', 'w'), indent=1)
for k, v in out.items():
    print(f"{k:32s} n={v['n']:2d} slope={v['slope']:5.2f} b_ON={v['on_logit']:6.2f} {v['on_logit_ci']} p={v['p']:.1e} pp={v['pp']:6.1f} {v['pp_ci']} ref={v['ref_clean_pct']}")

# ---- sensitivity: leave-one-model-out and arm-specific slopes (35.9 mm) ----
def loo(sub, key):
    return [fit([r for j, r in enumerate(sub) if j != i], key)['pp'] for i in range(len(sub))]


def sep_slopes(sub, key):
    """ON-OFF difference in pp at the common reference when each arm has its own slope."""
    cs = sorted({r['cohort'] for r in sub})[1:]
    X = np.array([[1, lg(r['s0']), r['arm'] == 'on', (r['arm'] == 'on') * lg(r['s0'])] + [r['cohort'] == c for c in cs] for r in sub], float)
    y = lg([r[key] for r in sub]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    x0 = lg([r['s0'] for r in sub]).mean(); blk = sum(b[4 + j] * np.mean([r['cohort'] == co for r in sub]) for j, co in enumerate(cs))
    base = b[0] + b[1] * x0 + blk
    return round(float(inv(base + b[2] + b[3] * x0) - inv(base)), 1)


sens = {}
for name in ('All A,B,D', 'A+D only', 'A,D,F'):
    sub = [r for r in rows if sel[name](r)]
    l = loo(sub, 's35')
    sens[name] = dict(loo_min=min(l), loo_max=max(l), arm_specific_slopes_pp=sep_slopes(sub, 's35'))
print(json.dumps(sens))
J = json.load(open('posthoc_S24_S26/regressions.json')); J['sensitivity_35'] = sens
json.dump(J, open('posthoc_S24_S26/regressions.json', 'w'), indent=1)

# ---- figure for S24: clean vs 35.9 mm on the logit scale ----
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(4.6, 3.2))
mk = dict(A='o', B='^', D='s', F='D')
for r in rows:
    col = '#006bac' if r['arm'] == 'on' else '#fa3c3e'
    ax.plot(lg(r['s0']), lg(r['s35']), mk[r['cohort']], ms=4.5, mec=col, mfc='white' if r['collapsed'] else col, alpha=.85)
for arm, col in (('on', '#006bac'), ('off', '#fa3c3e')):
    sub = [r for r in rows if r['arm'] == arm]
    x, y = lg([r['s0'] for r in sub]), lg([r['s35'] for r in sub]); k = np.polyfit(x, y, 1); xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, np.polyval(k, xs), '-', color=col, lw=1, label=f'{arm.upper()} (pooled fit, descriptive)')
from matplotlib.lines import Line2D
h = [Line2D([], [], ls='', marker=mk[c], color='0.3', label=f'cohort {c}') for c in 'ABDF'] + [Line2D([], [], ls='', marker='o', mfc='white', mec='0.3', label='collapsed head')]
ax.legend(handles=ax.get_legend_handles_labels()[0] + h, fontsize=7, frameon=False, loc='upper left')
ax.set_xlabel('logit clean success'); ax.set_ylabel('logit success at 35.9 mm')
fig.tight_layout(); fig.savefig('posthoc_S24_S26/figS24_logit_scatter.pdf'); fig.savefig('posthoc_S24_S26/figS24_logit_scatter.png', dpi=200)

# ---- additional robustness checks: HC3 covariance, arm-specific-slope intervals, residual/leverage diagnostics ----
def design(sub, arm_slope=False):
    cs = sorted({r['cohort'] for r in sub})[1:]
    base = lambda r: [1, lg(r['s0']), r['arm'] == 'on'] + ([(r['arm'] == 'on') * lg(r['s0'])] if arm_slope else [])
    X = np.array([base(r) + [r['cohort'] == c for c in cs] for r in sub], float)
    return X, cs


def contrast(sub, key, arm_slope=False):
    X, cs = design(sub, arm_slope); y = lg([r[key] for r in sub]); n, k = X.shape; df = n - k
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; res = y - X @ b
    s2 = (res ** 2).sum() / df; V_ols = s2 * XtXi
    h = np.einsum('ij,jk,ik->i', X, XtXi, X)
    V_hc3 = XtXi @ (X.T * (res ** 2 / (1 - h) ** 2)) @ X @ XtXi
    off = 4 if arm_slope else 3
    x0 = lg([r['s0'] for r in sub]).mean()
    c = np.zeros(k); c[0] = 1; c[1] = x0
    for j, co in enumerate(cs): c[off + j] = np.mean([r['cohort'] == co for r in sub])
    e = np.zeros(k); e[2] = 1
    if arm_slope: e[3] = x0
    p0, p1 = inv(c @ b) / 100, inv((c + e) @ b) / 100; pp = 100 * (p1 - p0)
    g = 100 * (p1 * (1 - p1) * (c + e) - p0 * (1 - p0) * c); t = stats.t.ppf(.975, df)
    ci = lambda V: [round(pp - t * float(np.sqrt(g @ V @ g)), 1), round(pp + t * float(np.sqrt(g @ V @ g)), 1)]
    cook = res ** 2 / (k * s2) * h / (1 - h) ** 2
    on = [r['s0'] for r in sub if r['arm'] == 'on']; offv = [r['s0'] for r in sub if r['arm'] == 'off']
    return dict(n=n, pp=round(pp, 1), ci_ols=ci(V_ols), ci_hc3=ci(V_hc3), ref_clean_pct=round(float(inv(x0)), 1),
                max_leverage=round(float(h.max()), 2), max_cook=round(float(cook.max()), 2),
                max_cook_run=sub[int(cook.argmax())]['run'], shapiro_p=round(float(stats.shapiro(res).pvalue), 3),
                clean_range_on=[round(min(on), 1), round(max(on), 1)], clean_range_off=[round(min(offv), 1), round(max(offv), 1)])


rev5 = {}
for name in ('All A,B,D', 'Active heads A,B,D', 'A+D only', 'A+D active heads', 'F only', 'A,D,F'):
    sub = [r for r in rows if sel[name](r)]
    for lev, key in (('35.9 mm', 's35'), ('16 mm', 's16')):
        rev5[f'{name} | {lev} | common slope'] = contrast(sub, key)
        if name in ('All A,B,D', 'A+D only', 'A,D,F') and lev == '35.9 mm':
            rev5[f'{name} | {lev} | arm-specific slopes'] = contrast(sub, key, arm_slope=True)
for k, v in rev5.items():
    print(f"{k:45s} pp={v['pp']:6.1f} OLS{v['ci_ols']} HC3{v['ci_hc3']} ref={v['ref_clean_pct']} lev={v['max_leverage']} cook={v['max_cook']}({v['max_cook_run']}) SW p={v['shapiro_p']} cleanON{v['clean_range_on']} OFF{v['clean_range_off']}")
J = json.load(open('posthoc_S24_S26/regressions.json')); J['robustness_checks'] = rev5
json.dump(J, open('posthoc_S24_S26/regressions.json', 'w'), indent=1)
