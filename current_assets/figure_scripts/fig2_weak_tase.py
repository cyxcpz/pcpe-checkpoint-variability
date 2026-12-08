"""Fig. 2 (main text, single column), TASE/Origin register: weak checkpoints.
(a) Training error (epoch mean ADD(-S) of the most confident hypothesis, training frames) of the 45 trained models,
    weak (clean test success < 85 %, the manuscript's exploratory threshold; 15 models) vs the other 30; bold = median.
(b) Clean test success vs active conv3_t channels of the translation head (forward probe, 200 frames per model).
Data: PCPE_R8_修改稿_20261130/internal/data/histories/<run>/history.jsonl (epochs 0-119; continuation epochs excluded),
      internal/results/train_logs_rows.json (clean success, weak flag), internal/results/probe_merged.json.
Usage: python3 fig2_weak_tase.py <internal_dir> <out_stem>
"""
import json, os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

FD = os.path.expanduser('~/.local/share/fonts/nsfc-route/')
for f in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'):
    if os.path.exists(FD + f):
        font_manager.fontManager.addfont(FD + f)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
    'legend.fontsize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.edgecolor': '0.45', 'legend.fancybox': False, 'legend.framealpha': 1.0,
})
RED, BLUE, GREEN, ORANGE, GREY = '#fa3c3e', '#006bac', '#009E73', '#E69F00', '0.55'

I, out = sys.argv[1], sys.argv[2]
rows = json.load(open(os.path.join(I, 'results', 'train_logs_rows.json')))
assert len(rows) == 45
curves = {}
for r in rows:
    h = [json.loads(l) for l in open(os.path.join(I, 'data', 'histories', r['run'], 'history.jsonl'))]
    h = sorted([x for x in h if x['epoch'] < 120], key=lambda x: x['epoch'])
    assert len(h) == 120, r['run']
    curves[r['run']] = np.array([x['train_mean_mm'] for x in h])
weak = [r['run'] for r in rows if r['weak']]
other = [r['run'] for r in rows if not r['weak']]
assert len(weak) == 15 and len(other) == 30
assert all((r['clean'] < 85) == bool(r['weak']) for r in rows)
WC, OC = ORANGE, '0.25'  # weak / other (not the ON/OFF colours)
mW = np.median([curves[r] for r in weak], 0)
mO = np.median([curves[r] for r in other], 0)
sep = int(np.argmax(mW - mO > 2)) + 1  # first 1-based epoch with median difference > 2 mm
finW = np.median([r['tr_final'] for r in rows if r['weak']]); finO = np.median([r['tr_final'] for r in rows if not r['weak']])
rho = stats.spearmanr([r['tr_final'] for r in rows], [r['clean'] for r in rows]).correlation

P = json.load(open(os.path.join(I, 'results', 'probe_merged.json')))  # (run, cohort, clean, weak, frac, active, offset_sd, tr_final, osc)
assert len(P) == 45

fig = plt.figure(figsize=(3.0, 1.62))
gs = fig.add_gridspec(1, 2, left=0.15, right=0.985, bottom=0.222, top=0.888, wspace=0.44)
a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1])
ep = np.arange(1, 121)
for r in other:
    a.plot(ep, curves[r], color=OC, lw=0.35, alpha=0.30, zorder=1)
for r in weak:
    a.plot(ep, curves[r], color=WC, lw=0.35, alpha=0.40, zorder=2)
a.plot(ep, mO, color=OC, lw=1.3, zorder=4)
a.plot(ep, mW, color=WC, lw=1.3, zorder=5)
a.set_yscale('log')
a.set_xlim(0, 121); a.set_ylim(3, 200)
a.set_yticks([5, 10, 20, 50, 100]); a.set_yticklabels(['5', '10', '20', '50', '100'])
a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(40)); a.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(10))
a.set_xlabel('Epoch', labelpad=1.5); a.set_ylabel('Training error (mm)', labelpad=1.5)
hA = [Line2D([], [], color=WC, lw=1.3, label='Weak (15)'), Line2D([], [], color=OC, lw=1.3, label='Other (30)')]
a.legend(handles=hA, loc='upper right', frameon=True, borderpad=0.3, handlelength=1.3, handletextpad=0.35, labelspacing=0.2, borderaxespad=0.3)
a.text(-0.36, 1.02, '(a)', transform=a.transAxes, ha='left', va='bottom', fontsize=9)

# (b) clean success vs active channels; dead heads (0 channels) offset to the right of 0 (never negative) for visibility
mk = {'on': ('o', BLUE), 'off': ('s', RED), 'lb': ('^', GREEN), 'rr': ('v', ORANGE), 'co': ('D', '0.35')}
xs = []
dead = sorted([p for p in P if p[5] == 0], key=lambda p: p[2])
for k, p in enumerate(dead):
    xs.append((p, (k % 3) * 1.8))  # non-negative offsets
for p in P:
    if p[5] > 0:
        xs.append((p, p[5]))
for p, x in xs:
    v = p[0].split('_')[-2]
    m, c = mk[v]
    b.plot(x, p[2], ls='', marker=m, ms=3.0, mfc='none' if p[3] else c, mec=c, mew=0.7, zorder=3)
b.axhline(85, color='k', lw=0.6, ls='--', zorder=1)
b.set_xlim(-8, 95); b.set_ylim(50, 100)
b.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(40)); b.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(10))
b.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10)); b.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(5))
b.set_xlabel('Active channels (of 128)', labelpad=1.5); b.set_ylabel('Clean success (%)', labelpad=1.5)
hB = [Line2D([], [], ls='', marker=mk[v][0], ms=3.2, mfc=mk[v][1], mec=mk[v][1], label=l)
      for v, l in (('on', 'ON'), ('off', 'OFF'), ('lb', '$K$=2'), ('rr', 'Rob. $r$'), ('co', 'Coord.'))]
b.legend(handles=hB, loc='lower right', ncol=1, frameon=True, borderpad=0.25, handlelength=0.8, handletextpad=0.25,
         labelspacing=0.12, borderaxespad=0.3)
b.text(-0.36, 1.02, '(b)', transform=b.transAxes, ha='left', va='bottom', fontsize=9)

fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=600)
info = dict(n_weak=len(weak), n_other=len(other), median_final_train_weak=round(finW, 2), median_final_train_other=round(finO, 2),
            spearman_final_train_vs_clean=round(rho, 3), first_epoch_median_gap_gt2mm=sep,
            dead_heads=len(dead), dead_clean_range=[round(dead[0][2], 1), round(dead[-1][2], 1)],
            weak_with_active_head=[(p[0], round(p[2], 1), p[5]) for p in P if p[3] and p[5] > 0])
json.dump(info, open(out + '_values.json', 'w'), indent=1)
print(info)
