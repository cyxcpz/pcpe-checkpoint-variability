"""Fig. 1 (main text), TASE/Origin register.
(a) Clean and 35.9 mm success of every model in cohorts A, B, D (three inference repeats averaged),
    arm mean with 95% t interval (per arm), and the Welch contrasts of Eq. (2): A(0), A(sigma), E = A(0) - A(sigma).
(b) Oracle (best-candidate) success of seven cohort-A models, clean vs 16 mm and counterfactual oracles.
Data: PCPE_R8_修改稿_20261130/internal/data/cohort_comparison.json and internal/results/cand/C3_*.json
Usage: python3 fig1_cohorts_tase.py <cohort_comparison.json> <cand_dir> <out_stem>
"""
import json, math, os, sys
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
RED, BLUE, GREEN, ORANGE, GREY = '#fa3c3e', '#006bac', '#009E73', '#E69F00', '0.45'

src, cand_dir, out, probe = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
D = json.load(open(src))['cohorts']
# cohort F (post hoc LeakyReLU control): optional 5th argument = analysis_f.json
if len(sys.argv) > 5:
    _F = json.load(open(sys.argv[5]))['per_model']
    D['F'] = {'arms': {arm: {'clean': {'per_model_pct': [_F[f'F_{arm}_s{i}']['clean'] for i in range(1, 6)]},
                             'gaussrms_phoxi': {'per_model_pct': [_F[f'F_{arm}_s{i}']['g35'] for i in range(1, 6)]}} for arm in ('on', 'off')}}
# collapsed head = 0 active conv3_t channels (head probe, S22); used only for marker fill
DEAD = {x[0] for x in json.load(open(probe)) if x[5] == 0}
RNG = np.random.default_rng(20261206)


def bci(a, B=20000):
    a = np.asarray(a, float)
    bs = RNG.choice(a, (B, len(a))).mean(1)
    return a.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = stats.t.ppf(.975, df)
    d = a.mean() - b.mean()
    return d, d - q * se, d + q * se


def tci(a):
    a = np.asarray(a, float)
    h = stats.t.ppf(.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a))
    return a.mean(), h


def fmt(x):
    return ('−' if x < 0 else '+') + f'{abs(x):.1f}'


fig = plt.figure(figsize=(6.30, 2.12))
# panel (a): three cohort axes; panel (b): oracle axis
L, R, B, T = 0.068, 0.985, 0.215, 0.92
CO = ['C3', 'H7', 'H10'] + (['F'] if 'F' in D else [])
nA = len(CO)
gs = fig.add_gridspec(1, nA + 2, width_ratios=[1] * nA + [0.62 if nA == 4 else 0.42, 1.62 if nA == 4 else 1.95], left=L, right=R, bottom=B, top=T, wspace=0.0)
axA = [fig.add_subplot(gs[0, i]) for i in range(nA)]
axB = fig.add_subplot(gs[0, nA + 1])

names = {'C3': 'A', 'H7': 'B', 'H10': 'D', 'F': 'F'}
summary = {}
for k, (ax, c) in enumerate(zip(axA, CO)):
    arms = D[c]['arms']
    on0, on1 = np.array(arms['on']['clean']['per_model_pct']), np.array(arms['on']['gaussrms_phoxi']['per_model_pct'])
    of0, of1 = np.array(arms['off']['clean']['per_model_pct']), np.array(arms['off']['gaussrms_phoxi']['per_model_pct'])
    for arm, arr0, arr1, col, mk, dx, xmn in (('on', on0, on1, BLUE, 'o', -0.06, (-0.50, 1.32)), ('off', of0, of1, RED, 's', 0.06, (-0.32, 1.50))):
        for i, (y0, y1) in enumerate(zip(arr0, arr1)):
            dead = f'{c}_{arm}_s{i + 1}' in DEAD
            ax.plot([0 + dx, 1 + dx], [y0, y1], ls='--' if dead else '-', color=col, lw=0.6, alpha=0.6, zorder=2)
            ax.plot([0 + dx, 1 + dx], [y0, y1], ls='', marker=mk, ms=3.0, mfc='white' if dead else col, mec=col, mew=0.7, zorder=3)
        # arm mean with 95% percentile-bootstrap interval of the mean (bounded by the observed values)
        for xi, arr in ((0, arr0), (1, arr1)):
            m, lo, hi = bci(arr)
            xm = xmn[xi]
            ax.errorbar(xm, m, yerr=[[m - lo], [hi - m]], fmt=mk, ms=4.6, mfc=col, mec='k', mew=0.6, ecolor='k', elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=4)
    A0 = welch(on0, of0)
    As = welch(on1, of1)
    E = welch(of1 - of0, on1 - on0)
    summary[names[c]] = dict(A0=A0, A35=As, E=E)
    ax.plot([-0.22, 0.30], [85, 85], ls='--', color='0.45', lw=0.6, zorder=1)  # exploratory 85% weak threshold (clean only)
    ax.set_xlim(-0.68, 1.68)
    ax.set_ylim(20, 110)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Clean', '35.9 mm'])
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20))
    ax.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(5))
    ax.tick_params(axis='x', which='minor', bottom=False, top=False)
    if k > 0:
        ax.set_yticklabels([])
    ax.text(0.5, 0.975, f'Cohort {names[c]}' + ('$^\\dagger$' if c == 'F' else ''), transform=ax.transAxes, ha='center', va='top')
    # contrasts of Eq. (2) (Welch, unadjusted)
    ax.text(0.5, -0.13, f'$A$: {fmt(A0[0])} \u2192 {fmt(As[0])}\n$E$ = {E[0]:.1f} [{E[1]:.1f}, {E[2]:.1f}]', transform=ax.transAxes, ha='center', va='top', linespacing=1.15, fontsize=6.6)
axA[0].set_ylabel('Success rate (%)', labelpad=2)
axA[0].text(-0.36, 1.02, '(a)', transform=axA[0].transAxes, ha='left', va='bottom', fontsize=9)

h = [Line2D([], [], ls='-', color=BLUE, marker='o', ms=3.0, mfc=BLUE, mec=BLUE, lw=0.6, label='ON'),
     Line2D([], [], ls='-', color=RED, marker='s', ms=3.0, mfc=RED, mec=RED, lw=0.6, label='OFF')]
h2 = [Line2D([], [], ls='--', color='0.3', marker='o', ms=3.0, mfc='white', mec='0.3', lw=0.6, label='Collapsed'),
      Line2D([], [], ls='', marker='o', ms=4.6, mfc='0.6', mec='k', mew=0.6, label='Mean, 95% CI')]
axA[0].legend(handles=h, loc='lower center', frameon=True, borderpad=0.3, handlelength=1.5, handletextpad=0.35, labelspacing=0.25, borderaxespad=0.3)
axA[1].legend(handles=h2, loc='lower center', frameon=True, borderpad=0.3, handlelength=1.5, handletextpad=0.35, labelspacing=0.25, borderaxespad=0.3)

# ---------- panel (b) ----------
models = [('C3_on_s2', 'ON 6302', True), ('C3_on_s3', 'ON 6303', True), ('C3_off_s5', 'OFF 7305', True),
          ('C3_on_s1', 'ON 6301', False), ('C3_on_s4', 'ON 6304', False), ('C3_off_s1', 'OFF 7301', False), ('C3_off_s2', 'OFF 7302', False)]
cats = [('Clean', lambda j: j['oracle_clean_nonsym']),
        ('16 mm', lambda j: j['oracle_noisy_nonsym']),
        ('$+\\delta\\mathbf{p}$', lambda j: j['cf_oracle_pct']['tclean_plus_dp']),
        ('Jitter', lambda j: j['cf_oracle_pct']['iso_jitter']),
        ('Rot.', lambda j: j['cf_oracle_pct']['rnoisy_tclean'])]
xs = np.arange(len(cats))
vals = {}
for run, lab, weak in models:
    j = json.load(open(os.path.join(cand_dir, run + '.json')))
    y = [f(j) for _, f in cats]
    vals[run] = y
    col = BLUE if '_on_' in run else RED
    mk = 'o' if '_on_' in run else 's'
    axB.plot(xs, y, ls='-' if weak else ':', color=col, lw=0.9 if weak else 0.9, marker=mk, ms=3.2,
             mfc=col, mec=col, mew=0.7, zorder=3 if weak else 2)
axB.set_xticks(xs)
axB.set_xticklabels([c for c, _ in cats])
axB.tick_params(axis='x', which='minor', bottom=False, top=False)
axB.set_xlim(-0.4, len(cats) - 0.6)
axB.set_ylim(55, 101)
axB.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
axB.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(2))
axB.set_ylabel('Oracle success (%)', labelpad=2)
axB.text(-0.16, 1.02, '(b)', transform=axB.transAxes, ha='left', va='bottom', fontsize=9)
hb = [Line2D([], [], ls='-', color='k', lw=0.9, label='Weak (3)'),
      Line2D([], [], ls=':', color='k', lw=0.9, label='Strong (4)'),
      Line2D([], [], ls='', marker='o', ms=3.4, mfc=BLUE, mec=BLUE, label='ON'),
      Line2D([], [], ls='', marker='s', ms=3.4, mfc=RED, mec=RED, label='OFF')]
axB.legend(handles=hb, loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=True, borderpad=0.35, handlelength=1.9,
           handletextpad=0.4, columnspacing=0.8, labelspacing=0.25)

fig.savefig(out + '.pdf')
fig.savefig(out + '.png', dpi=600)
json.dump({'contrasts_pp': {k: {kk: [round(x, 3) for x in vv] for kk, vv in v.items()} for k, v in summary.items()},
           'oracle_pct': {k: [round(x, 2) for x in v] for k, v in vals.items()}},
          open(out + '_values.json', 'w'), indent=1)
print(json.dumps(summary, default=lambda x: round(float(x), 2)))
