"""Supplementary data plots, TASE/Origin register (ON blue / OFF red, Times, 4-sided frame, inward ticks).
  paired      (S7) : evidence/paired_rows.csv -> mean over five noise draws per checkpoint and amplitude
  full16      (S10): full_checkpoint_changes.csv, condition gauss16 (three-repeat means)
  mech        (S16(b), \"S15\" figure): results/mechanism.json (H1 and per-run drift/switch)
  scale       (S20): results/h4.json + results/variance_power.json (Welch E(sigma), per-object E vs sigma/D_o)
  violin      (S19): cohort E compact.npz (per-frame share of the 500 confidences >= 0.99), control vs low w
Usage: python3 fig_supp_tase.py <which> <out_stem> <paths...>
"""
import csv, json, math, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FD = os.path.expanduser('~/.local/share/fonts/nsfc-route/')
for f in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'):
    if os.path.exists(FD + f):
        font_manager.fontManager.addfont(FD + f)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
    'legend.fontsize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.edgecolor': '0.45', 'legend.fancybox': False, 'legend.framealpha': 1.0,
})
RED, BLUE, GREEN, ORANGE, GREY = '#fa3c3e', '#006bac', '#009E73', '#E69F00', '0.55'
ML = matplotlib.ticker.AutoMinorLocator


def lab(run):
    return ('ON' if '_on_' in run else 'OFF') + ' ' + run[-1]


def tag(ax, t, x=-0.13):
    ax.text(x, 1.02, t, transform=ax.transAxes, ha='left', va='bottom', fontsize=10)


def minor(ax, x=True):
    ax.yaxis.set_minor_locator(ML())
    if x:
        ax.xaxis.set_minor_locator(ML())
    else:
        ax.tick_params(axis='x', which='minor', bottom=False, top=False)


def spread(ys, gap):
    """Return label y positions, in order of ys, separated by at least gap (keeps mean position)."""
    idx = np.argsort(ys); pos = np.array(ys, float)[idx]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                d = (gap - (pos[i] - pos[i - 1])) / 2; pos[i - 1] -= d; pos[i] += d; moved = True
        if not moved:
            break
    out = np.empty_like(pos); out[idx] = pos
    return out


def welch_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); q = stats.t.ppf(.975, df); d = a.mean() - b.mean()
    return d, d - q * se, d + q * se


which, out = sys.argv[1], sys.argv[2]
vals = {}

if which == 'paired':
    acc = defaultdict(list)
    for r in csv.DictReader(open(sys.argv[3])):
        acc[(r['run'], int(r['rms_mm']))].append((float(r['mean_delta_mm']), float(r['net_success_pp'])))
    runs = sorted({k[0] for k in acc}, key=lambda r: (0 if '_off_' in r else 1, r))
    amps = [8, 16, 32]
    fig, axs = plt.subplots(1, 2, figsize=(6.30, 2.75))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.92, wspace=0.30)
    for k, (ax, ylabel) in enumerate(zip(axs, ['Change in mean ADD(-S) (mm)', 'Change in success (pp)'])):
        ends = []
        for r in runs:
            y = [np.mean([v[k] for v in acc[(r, a)]]) for a in amps]
            vals.setdefault(r, {})['err' if k == 0 else 'succ'] = [round(x, 3) for x in y]
            on = '_on_' in r
            ax.plot(amps, y, ls='-' if on else '--', color=BLUE if on else RED, lw=0.9, marker='o' if on else 's',
                    ms=3.6, mfc=BLUE if on else 'white', mec=BLUE if on else RED, mew=0.8)
            ends.append((r, y[-1]))
        ax.axhline(0, color='k', lw=0.5)
        rng = ax.get_ylim(); gap = 0.075 * (rng[1] - rng[0])
        ly = spread([e[1] for e in ends], gap)
        for (r, y), yy in zip(ends, ly):
            ax.annotate(lab(r), (32, y), xytext=(35.2, yy), textcoords='data', va='center', fontsize=8.5,
                        color=BLUE if '_on_' in r else RED,
                        arrowprops=dict(arrowstyle='-', lw=0.4, color='0.5', shrinkA=0, shrinkB=2))
        ax.set_xlim(5, 41.5); ax.set_xticks(amps)
        ax.set_xlabel('Added Gaussian standard deviation (mm)', labelpad=2); ax.set_ylabel(ylabel, labelpad=2)
        minor(ax, x=False)
        tag(ax, '(a)' if k == 0 else '(b)', -0.15)
    h = [Line2D([], [], ls='-', color=BLUE, marker='o', ms=3.6, lw=0.9, label='PCPE-ON'),
         Line2D([], [], ls='--', color=RED, marker='s', ms=3.6, mfc='white', lw=0.9, label='PCPE-OFF')]
    axs[0].legend(handles=h, loc='upper left', frameon=True, borderpad=0.35, handlelength=2.2, labelspacing=0.25)

elif which == 'full16':
    rows = [r for r in csv.DictReader(open(sys.argv[3])) if r['condition'] == 'gauss16']
    rows.sort(key=lambda r: (0 if '_off_' in r['run'] else 1, r['run']))
    fig, axs = plt.subplots(1, 2, figsize=(6.30, 2.55))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.92, wspace=0.27)
    x = np.arange(len(rows))
    for k, (ax, key, ylabel, fmtv) in enumerate(zip(axs, ['delta_error_mm', 'delta_success_pp'],
                                                   ['Change in mean ADD(-S) (mm)', 'Change in success (pp)'], ['{:.2f}', '{:.2f}'])):
        y = [float(r[key]) for r in rows]
        vals[key] = {r['run']: round(v, 3) for r, v in zip(rows, y)}
        cols = [BLUE if '_on_' in r['run'] else RED for r in rows]
        ax.bar(x, y, 0.68, color=cols, edgecolor='0.2', lw=0.5, zorder=2)
        ax.axhline(0, color='k', lw=0.6)
        lo, hi = min(y + [0]), max(y + [0]); pad = 0.17 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        for xi, v in zip(x, y):
            ax.text(xi, v + (0.025 * (hi - lo) if v >= 0 else -0.025 * (hi - lo)), fmtv.format(v).replace('-', '\u2212'), ha='center',
                    va='bottom' if v >= 0 else 'top', fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([lab(r['run']) for r in rows], fontsize=8.5, rotation=40, ha='right', rotation_mode='anchor')
        for t, r in zip(ax.get_xticklabels(), rows):
            t.set_color(BLUE if '_on_' in r['run'] else RED)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_ylabel(ylabel, labelpad=2); minor(ax, x=False)
        tag(ax, '(a)' if k == 0 else '(b)', -0.13)
    axs[0].legend(handles=[Patch(fc=BLUE, ec='0.2', lw=0.5, label='PCPE-ON'), Patch(fc=RED, ec='0.2', lw=0.5, label='PCPE-OFF')],
                  loc='lower left', frameon=True, borderpad=0.35, handlelength=1.3, labelspacing=0.25)

elif which == 'mech':
    me = json.load(open(sys.argv[3]))
    order = [f'C3_{v}_s{s}' for v in ('on', 'off') for s in range(1, 6)]
    H1 = me['H1']
    fig, axs = plt.subplots(1, 2, figsize=(6.30, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.92, wspace=0.25)
    a = axs[0]
    pts = {r: (me['per_run'][r]['mean']['clean_succ'], me['per_run'][r]['mean']['delta_succ_pp']) for r in order}
    vals['points'] = {r: [round(v, 3) for v in p] for r, p in pts.items()}
    # hand-placed label positions (data coordinates) chosen after rendering to avoid overlaps; thin leader lines
    txt = {'C3_on_s1': (99.2, -2.9), 'C3_on_s2': (81.2, 5.2), 'C3_on_s3': (81.0, 7.2), 'C3_on_s4': (98.6, -5.6), 'C3_on_s5': (96.6, -1.5),
           'C3_off_s1': (88.6, -4.9), 'C3_off_s2': (90.8, -1.0), 'C3_off_s3': (85.0, -3.4), 'C3_off_s4': (84.0, -1.3), 'C3_off_s5': (69.0, 3.55)}
    for r in order:
        on = '_on_' in r
        a.plot(*pts[r], ls='', marker='o' if on else 's', ms=4.5, mfc=BLUE if on else RED, mec='0.15', mew=0.5, zorder=3)
        a.annotate(lab(r), pts[r], xytext=txt[r], textcoords='data', fontsize=8.5, va='center', ha='center',
                   arrowprops=dict(arrowstyle='-', lw=0.4, color='0.45', shrinkA=1, shrinkB=3))
    a.axhline(0, color='k', lw=0.5)
    a.set_xlim(62, 101.5); a.set_ylim(-6.6, 8.5)
    a.set_xlabel('Clean success $S$ (%)', labelpad=2); a.set_ylabel('$\\Delta S$ at 16 mm (pp)', labelpad=2)
    minor(a)
    a.legend(handles=[Line2D([], [], ls='', marker='o', ms=4.5, mfc=BLUE, mec='0.15', mew=0.5, label='PCPE-ON'),
                      Line2D([], [], ls='', marker='s', ms=4.5, mfc=RED, mec='0.15', mew=0.5, label='PCPE-OFF')],
             loc='center left', frameon=True, borderpad=0.35, handletextpad=0.3, labelspacing=0.25)
    a.text(0.97, 0.95, f"Spearman $\\rho$ = {H1['spearman_rho']:.2f}\npermutation $p$ = {H1['perm_p_two_sided']:.4f}".replace('-', '\u2212'),
           transform=a.transAxes, ha='right', va='top', fontsize=8.5)
    tag(a, '(a)', -0.15)
    b = axs[1]
    x = np.arange(len(order))
    dr = [me['per_run'][r]['mean']['drift_mm'] for r in order]; sw = [me['per_run'][r]['mean']['switch_mm'] for r in order]
    vals['drift_mm'] = dict(zip(order, [round(v, 3) for v in dr])); vals['switch_mm'] = dict(zip(order, [round(v, 3) for v in sw]))
    b.bar(x - 0.19, dr, 0.38, color='0.70', edgecolor='0.2', lw=0.5, label='Same-point drift', zorder=2)
    b.bar(x + 0.19, sw, 0.38, color=GREEN, edgecolor='0.2', lw=0.5, label='Selection switch', zorder=2)
    b.axhline(0, color='k', lw=0.6)
    b.set_xticks(x); b.set_xticklabels([lab(r) for r in order], fontsize=8.5, rotation=40, ha='right', rotation_mode='anchor')
    for t, r in zip(b.get_xticklabels(), order):
        t.set_color(BLUE if '_on_' in r else RED)
    b.set_xlim(-0.6, len(order) - 0.4); b.set_ylim(-7.5, 6.5)
    b.set_ylabel('Mean error change (mm)', labelpad=2); minor(b, x=False)
    b.legend(loc='upper center', bbox_to_anchor=(0.6, 0.985), frameon=True, borderpad=0.35, handlelength=1.3, labelspacing=0.25)
    tag(b, '(b)', -0.12)

elif which == 'scale':
    h4 = json.load(open(sys.argv[3])); vp = json.load(open(sys.argv[4]))
    comp = {r['condition']: r for r in vp['components_succ_frame']}
    G = ['gauss16', 'gaussclip_kinect', 'gaussrms_zed2', 'gaussrms_phoxi', 'gaussrms_kinect']
    sg = [h4['conditions'][c]['sigma_mm'] for c in G]
    ex = np.array([welch_ci(comp[c]['run_means_off'], comp[c]['run_means_on']) for c in G])
    vals['E_welch'] = {c: [round(v, 2) for v in e] for c, e in zip(G, ex)}
    fig, axs = plt.subplots(1, 2, figsize=(6.30, 2.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.92, wspace=0.26)
    a = axs[0]
    a.errorbar(sg, ex[:, 0], yerr=[ex[:, 0] - ex[:, 1], ex[:, 2] - ex[:, 0]], fmt='o-', color=BLUE, mfc=BLUE, mec='0.15',
               mew=0.5, ms=4.5, lw=0.9, ecolor='k', elinewidth=0.8, capsize=2.5, capthick=0.8)
    a.axhline(0, color='k', lw=0.5)
    a.set_xlim(8, 76); a.set_xlabel('Gaussian noise $\\sigma$ (mm)', labelpad=2); a.set_ylabel('Excess loss $E$ (pp)', labelpad=2)
    minor(a); tag(a, '(a)', -0.15)
    b = axs[1]
    d_ = np.array(h4['diameter_mm'])
    cols = [GREY, GREEN, ORANGE, BLUE, RED]; mks = ['o', 's', '^', 'D', 'v']
    for c, col, m in zip(G, cols, mks):
        h = h4['conditions'][c]
        b.plot(h['sigma_mm'] / d_, h['excess_succ_pp_by_obj'], ls='', marker=m, ms=3.8, mfc=col, mec='0.15', mew=0.4,
               label=f"$\\sigma$ = {h['sigma_mm']:.1f} mm")
    b.axhline(0, color='k', lw=0.5); b.axvline(0.15, color='0.3', lw=0.7, ls='--')
    b.set_xscale('log'); b.set_xticks([0.05, 0.1, 0.2, 0.5]); b.set_xticklabels(['0.05', '0.1', '0.2', '0.5'])
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.yaxis.set_minor_locator(ML())
    b.set_xlabel('$\\sigma/D_o$', labelpad=2); b.set_ylabel('Per-object $E$ (pp)', labelpad=2)
    b.legend(loc='upper left', frameon=True, borderpad=0.35, handletextpad=0.2, labelspacing=0.2, fontsize=8.5)
    tag(b, '(b)', -0.12)

elif which == 'violin':
    base = sys.argv[3]
    seeds = [16301, 16302, 16303, 16304, 16305]
    fig, axs = plt.subplots(1, 2, figsize=(6.30, 2.7), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.92, wspace=0.06)
    grid = np.linspace(0, 100, 401)
    for k, (ax, cond, title) in enumerate(zip(axs, ['clean', 'gauss16'], ['clean input', '16 mm noise'])):
        for i, s in enumerate(seeds):
            for j, (arm, col) in enumerate((('control', GREY), ('loww', GREEN))):
                v = 100 * np.load(os.path.join(base, f'H11_{arm}_s{i + 1}', cond, 'compact.npz'))['sat_fraction']
                vals.setdefault(cond, {}).setdefault(arm, {})[s] = dict(mean=round(float(v.mean()), 2), n=int(v.size),
                                                                        share_frames_100=round(float((v >= 100 - 1e-9).mean() * 100), 2))
                x0 = i + (j - 0.5) * 0.40
                halfw = 0.18
                if np.ptp(v) < 1e-9:
                    ax.plot([x0 - halfw, x0 + halfw], [v[0], v[0]], color=col, lw=1.6, solid_capstyle='butt', zorder=2)
                else:
                    # Gaussian KDE with reflection at the 0 and 100 % bounds
                    bw = 0.9 * min(v.std(), stats.iqr(v) / 1.34 if stats.iqr(v) > 0 else v.std()) * v.size ** (-0.2)
                    bw = max(bw, 0.8)
                    kde = np.zeros_like(grid)
                    sample = v if v.size <= 4000 else np.random.default_rng(0).choice(v, 4000, replace=False)
                    for refl in (sample, -sample, 200 - sample):
                        kde += np.exp(-0.5 * ((grid[:, None] - refl[None, :]) / bw) ** 2).sum(1)
                    kde /= kde.max()
                    m = (grid >= v.min()) & (grid <= v.max())
                    ax.fill_betweenx(grid[m], x0 - halfw * kde[m], x0 + halfw * kde[m], color=col, alpha=0.35, lw=0, zorder=1)
                    ax.plot(x0 - halfw * kde[m], grid[m], color=col, lw=0.8, zorder=2)
                    ax.plot(x0 + halfw * kde[m], grid[m], color=col, lw=0.8, zorder=2)
                ax.plot(x0, v.mean(), 'o', ms=3.2, color='k', zorder=4)
        ax.set_xticks(range(5)); ax.set_xticklabels([str(s) for s in seeds])
        ax.set_xlim(-0.6, 4.6); ax.set_ylim(-4, 122)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel(f'Source ON model (seed); {title}', labelpad=2); minor(ax, x=False)
        pass
        tag(ax, '(a)' if k == 0 else '(b)', -0.12 if k == 0 else -0.04)
    axs[0].set_ylabel('Confidences $\\geq$ 0.99 per frame (%)', labelpad=2)
    axs[1].legend(handles=[Patch(fc=GREY, alpha=0.6, ec=GREY, label='Control, $w$ = 15 mm'),
                           Patch(fc=GREEN, alpha=0.6, ec=GREEN, label='Low $w$ = 3 mm'),
                           Line2D([], [], ls='', marker='o', ms=3.2, color='k', label='Mean')],
                  loc='upper right', ncol=3, frameon=True, borderpad=0.3, fontsize=8.5, handlelength=1.2, columnspacing=0.9, handletextpad=0.4, borderaxespad=0.25)
else:
    raise SystemExit('unknown figure')

fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=400)
json.dump(vals, open(out + '_values.json', 'w'), indent=1, default=float)
print(which, 'ok')
