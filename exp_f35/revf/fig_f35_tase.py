"""Main-text figure (fig:f35), cohort F at 35.9 mm, TASE/Origin register (review round f, 2026-12-08).
(a) Output-level hybrids (S27(d)): success of the returned noisy hypothesis scored with noisy or clean rotation /
    translation, per model (dots) and arm mean (bar), noise draw 902.
(b) Anchor-consistent input swaps (S27(c)): success (bars, per-model dots) and rotation bias (diamonds, right axis,
    median over models of the per-model frame median), noise draw 902.
Usage: python3 fig_f35_tase.py <out_joint dir> <out_hybrid dir> <out_stem>
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

FD = os.path.expanduser('~/.local/share/fonts/nsfc-route/')
for f in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'):
    if os.path.exists(FD + f):
        font_manager.fontManager.addfont(FD + f)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'ytick.right': False,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'legend.fontsize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.edgecolor': '0.45', 'legend.fancybox': False, 'legend.framealpha': 1.0,
})
RED, BLUE, GREY = '#fa3c3e', '#006bac', '0.35'
J, H, out = sys.argv[1:4]
SEED = 902
ON = [f'F_on_s{i}' for i in range(1, 6)]; OFF = [f'F_off_s{i}' for i in range(1, 6)]
hyb = {r: json.load(open(f'{H}/{r}_s{SEED}/summary.json'))['success_pct'] for r in ON + OFF}
jt = {r: json.load(open(f'{J}/{r}_s{SEED}/summary.json'))['modes'] for r in ON + OFF}

fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.30, 2.35), gridspec_kw=dict(width_ratios=[1, 1.35]))
rng = np.random.default_rng(0)

# (a) hybrids
conds = [('RnTn', 'noisy $R$,\nnoisy $t$'), ('RcTn', 'clean $R$,\nnoisy $t$'), ('RnTc', 'noisy $R$,\nclean $t$'), ('RcTc', 'clean $R$,\nclean $t$')]
w = 0.36
for i, (k, _) in enumerate(conds):
    for arm, runs, col, dx in (('ON', ON, BLUE, -w / 2), ('OFF', OFF, RED, w / 2)):
        v = np.array([hyb[r][k] for r in runs])
        axa.bar(i + dx, v.mean(), w * 0.92, color='white', edgecolor=col, linewidth=1.0, label=arm if i == 0 else None)
        axa.scatter(i + dx + rng.uniform(-0.07, 0.07, len(v)), v, s=7, color=col, zorder=3, linewidths=0)
    a = np.mean([hyb[r][k] for r in ON]) - np.mean([hyb[r][k] for r in OFF])
    axa.text(i, 99, f'$A$ = {a:+.1f}'.replace('-', '\u2212'), ha='center', va='bottom')
axa.set_xticks(range(len(conds))); axa.set_xticklabels([c[1] for c in conds])
axa.set_ylim(0, 122); axa.set_yticks(range(0, 101, 20)); axa.set_ylabel('Success at 35.9 mm (%)')
axa.legend(loc='upper left', ncol=2, handlelength=1.2, columnspacing=0.8, borderpad=0.3, frameon=False)
axa.text(-0.2, 1.02, '(a)', transform=axa.transAxes, ha='left', va='bottom', fontsize=9)

# (b) input swaps: (arm, mode, label)
sw = [('ON', 'noisy', 'noisy'), ('ON', 'rescue_geo+anchor', 'geo\n+A'), ('ON', 'rescue_low+anchor', 'low\n+A'),
      ('ON', 'rescue_pcpe+anchor', 'PCPE\n+A'), ('ON', 'clean', 'clean'),
      ('OFF', 'noisy', 'noisy'), ('OFF', 'rescue_geo+anchor', 'geo\n+A'), ('OFF', 'clean', 'clean')]
xs = [0, 1, 2, 3, 4, 5.6, 6.6, 7.6]
axr = axb.twinx()
for x, (arm, md, _) in zip(xs, sw):
    runs, col = (ON, BLUE) if arm == 'ON' else (OFF, RED)
    v = np.array([jt[r][md]['success_pct'] for r in runs]); rb = np.median([jt[r][md]['rot_bias_deg_median'] for r in runs])
    axb.bar(x, v.mean(), 0.62, color='white', edgecolor=col, linewidth=1.0)
    axb.scatter(x + rng.uniform(-0.1, 0.1, len(v)), v, s=7, color=col, zorder=3, linewidths=0)
    axr.scatter(x, rb, marker='D', s=16, color='0.15', zorder=4, linewidths=0)
axb.set_xticks(xs); axb.set_xticklabels([s[2] for s in sw])
axb.set_ylim(0, 112); axb.set_ylabel('Success at 35.9 mm (%)')
axr.set_ylim(0, 28); axr.set_ylabel('Rotation bias (°)')
axr.tick_params(direction='in', length=3, width=0.6)
axb.axvline(4.8, color='0.6', lw=0.6, ls=':')
axb.text(2, 113, 'ON', ha='center', va='bottom', color=BLUE, clip_on=False); axb.text(6.6, 113, 'OFF', ha='center', va='bottom', color=RED, clip_on=False)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
axb.legend(handles=[Patch(facecolor='white', edgecolor='0.2', label='success'), Line2D([], [], marker='D', ls='', color='0.15', ms=4, label='rotation bias')], loc='upper left', ncol=2, frameon=False, handlelength=1.0, columnspacing=0.8, borderaxespad=0.2)
axb.text(-0.14, 1.02, '(b)', transform=axb.transAxes, ha='left', va='bottom', fontsize=9)
for ax in (axa, axb):
    ax.tick_params(axis='x', length=0)
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)
vals = {'seed': SEED, 'hybrid': {k: {arm: [hyb[r][k] for r in runs] for arm, runs in (('ON', ON), ('OFF', OFF))} for k, _ in conds},
        'swaps': [{'arm': a, 'mode': m, 'success': [jt[r][m]['success_pct'] for r in (ON if a == 'ON' else OFF)],
                   'rot_bias': [jt[r][m]['rot_bias_deg_median'] for r in (ON if a == 'ON' else OFF)]} for a, m, _ in sw]}
json.dump(vals, open(out + '_values.json', 'w'), indent=1)
print('wrote', out)
