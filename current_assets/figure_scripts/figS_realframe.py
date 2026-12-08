"""Supplement figure (S8): real LineMOD test frames, sampled points and per-point translation hypotheses.
Data (all real files, see realframe_summary.json):
  data/frame_k<k>.npz   forward inference of cohort-A checkpoints C3_on_s1 (ON 6301, strong) and C3_on_s2
                        (ON 6302, weak) on the archived R8 sampled pixels (clean input reproduces
                        pcpe_r8_20261130/out/<run>/clean_s901/cand.npz exactly) and with synthetic Gaussian
                        depth noise sigma = 35.86 mm on the same 500 pixels (4070: scripts/realframe_infer.py)
  data/<obj>_rgb_<frame>.png, <obj>_mask_<frame>.png   LineMOD (Linemod_preprocessed) RGB and ground-truth mask
Usage: python3 figS_realframe.py <data_dir> <out_stem>"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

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
WC, SC = ORANGE, '0.25'          # weak / strong (as in main-text Fig. 3)
D, out = sys.argv[1], sys.argv[2]
S = json.load(open(os.path.join(D, 'realframe_summary.json')))
FR = [(9550, 'Holepuncher', '12', '0298'), (5199, 'Driller', '08', '0099')]
DIAM = {'12': 145.54287471, '08': 261.47178102}   # models_info.yml (mm)
STRONG, WEAK = 'C3_on_s1', 'C3_on_s2'

W_IN = float(os.environ.get('FIGW', '10.43'))
fig = plt.figure(figsize=(W_IN, 4.55))
# column geometry (inches -> figure fractions)
cols = [0.50, 2.55, 4.20, 6.72, 8.82]; pw = 1.55; cbw = 0.07
rows_y = [2.50, 0.42]; ph = 1.55
def ax_at(x, y, w=pw, h=ph):
    return fig.add_axes([x / W_IN, y / 4.55, w / W_IN, h / 4.55])
tags = iter('abcdefghij')
info = {}
for r, (k, name, oid, fid) in enumerate(FR):
    F = S['frames'][str(k)]; Z = np.load(os.path.join(D, f'frame_k{k}.npz'))
    y0 = rows_y[r]
    # ---- (a) RGB crop + GT mask + crop box
    rgb = np.array(Image.open(os.path.join(D, f'{oid}_rgb_{fid}.png')))[..., :3].astype(float) / 255
    m = np.array(Image.open(os.path.join(D, f'{oid}_mask_{fid}.png')))
    m = (m[..., 0] == 255) if m.ndim == 3 else (m == 255)
    rmin, rmax, cmin, cmax = F['bbox']
    pad = 28; r0, r1 = max(rmin - pad, 0), min(rmax + pad, 480); c0, c1 = max(cmin - pad, 0), min(cmax + pad, 640)
    s0 = max(r1 - r0, c1 - c0); r1 = min(r0 + s0, 480); c1 = min(c0 + s0, 640)
    ov = rgb.copy(); g = np.array([0, 158, 115]) / 255
    ov[m] = 0.55 * ov[m] + 0.45 * g
    a = ax_at(cols[0], y0)
    a.imshow(ov, extent=(-0.5, 639.5, 479.5, -0.5), interpolation='nearest')
    a.contour(m.astype(float), levels=[0.5], colors=[GREEN], linewidths=0.6)
    a.add_patch(Rectangle((cmin - 0.5, rmin - 0.5), cmax - cmin, rmax - rmin, fill=False, ec='k', lw=0.8, ls='--'))
    a.set_xlim(c0 - 0.5, c1 - 0.5); a.set_ylim(r1 - 0.5, r0 - 0.5)
    a.set_xlabel('$u$ (px)'); a.set_ylabel('$v$ (px)', labelpad=1)
    a.text(0.03, 0.97, f'{name}\nframe {int(fid)}', transform=a.transAxes, va='top', ha='left', fontsize=8,
           bbox=dict(fc='white', ec='0.45', lw=0.5, pad=1.5))
    a.text(-0.30, 1.02, f'({next(tags)})', transform=a.transAxes, fontsize=9, va='bottom')
    if r == 0:
        a.legend(handles=[Line2D([], [], color=GREEN, lw=3, alpha=.6, label='GT mask'),
                          Line2D([], [], color='k', lw=0.8, ls='--', label='Crop box')],
                 loc='lower center', bbox_to_anchor=(0.5, 1.10), ncol=2, handlelength=1.4, columnspacing=0.8,
                 borderpad=0.3, handletextpad=0.4, fontsize=8)
    # ---- (b) sampled points clean vs noisy, image-plane coordinates, coloured by depth
    Pc, Pn = Z['P_clean'] * 1000, Z['P_noisy'] * 1000
    zc = Pc[:, 2]; lo, hi = np.percentile(zc, 2), np.percentile(zc, 98)
    lo, hi = np.floor(lo / 10) * 10, np.ceil(hi / 10) * 10
    allxy = np.vstack([Pc[:, :2], Pn[:, :2]]); cx, cy = (allxy.min(0) + allxy.max(0)) / 2
    half = (allxy.max(0) - allxy.min(0)).max() / 2 * 1.08
    for j, (P, lab) in enumerate([(Pc, 'Clean'), (Pn, r'$\sigma=35.9$ mm')]):
        b = ax_at(cols[1 + j], y0)
        sc = b.scatter(P[:, 0], P[:, 1], c=P[:, 2], s=3.0, cmap='viridis', vmin=lo, vmax=hi, lw=0, rasterized=True)
        b.set_xlim(cx - half, cx + half); b.set_ylim(cy + half, cy - half); b.set_aspect('equal', adjustable='box')
        b.set_xlabel('$x$ (mm)')
        if j == 0: b.set_ylabel('$y$ (mm)', labelpad=1)
        else: b.set_yticklabels([])
        b.text(0.03, 0.97, lab, transform=b.transAxes, va='top', ha='left', fontsize=8,
               bbox=dict(fc='white', ec='0.45', lw=0.5, pad=1.5))
        b.minorticks_on()
        # major ticks every 50 mm, kept away from the panel edges so neighbouring labels never touch
        tk = np.arange(np.ceil((cx - half) / 50) * 50, cx + half, 50)
        b.set_xticks([t for t in tk if cx - 0.80 * half < t < cx + 0.80 * half]); b.set_xlim(cx - half, cx + half)
        b.text(-0.30 if j == 0 else -0.06, 1.02, f'({next(tags)})', transform=b.transAxes, fontsize=9, va='bottom')
    cb = fig.add_axes([(cols[2] + pw + 0.06) / W_IN, y0 / 4.55, cbw / W_IN, ph / 4.55])
    cbar = fig.colorbar(sc, cax=cb, extend='both'); cbar.set_label('$z$ (mm)', labelpad=1)
    cbar.ax.tick_params(direction='in', length=2, width=0.5); cbar.outline.set_linewidth(0.6)
    # ---- (c) translation hypotheses relative to GT object centre, x-z (top) view
    tg = np.array(F['cam_t']) / 1000.0
    thr = DIAM[oid] / 10
    for j, (run, col, lab) in enumerate([(STRONG, SC, 'Strong (ON 6301)'), (WEAK, WC, 'Weak (ON 6302)')]):
        # per-model axis limit: 99th percentile of |dx|,|dz| over clean+noisy hypotheses; points beyond are counted
        dd = np.vstack([(Z[f'T_{run}_{c}'] - tg)[:, [0, 2]] * 1000 for c in ('clean', 'noisy')])
        lim = float(np.percentile(np.abs(dd).max(1), 99)) * 1.25
        step = 10 if lim < 60 else 25
        lim = np.ceil(lim / step) * step
        n_out = {c: int((np.abs((Z[f'T_{run}_{c}'] - tg)[:, [0, 2]] * 1000).max(1) > lim).sum()) for c in ('clean', 'noisy')}
        c_ = ax_at(cols[3 + j], y0)
        for cond, fc, mk, sz in (('noisy', 'none', 'o', 5.5), ('clean', col, 'o', 3.5)):
            dT = (Z[f'T_{run}_{cond}'] - tg) * 1000
            c_.scatter(dT[:, 0], dT[:, 2], s=sz, marker=mk, facecolors=fc, edgecolors=col, lw=0.35 if cond == 'noisy' else 0,
                       alpha=0.55 if cond == 'noisy' else 0.85, rasterized=True, zorder=2 if cond == 'noisy' else 3)
        for cond, fc in (('clean', col), ('noisy', 'white')):
            rr = F['runs'][f'{run}_{cond}']; dT = (Z[f'T_{run}_{cond}'][rr['sel']] - tg) * 1000
            c_.scatter([dT[0]], [dT[2]], s=46, marker='*', facecolors=fc, edgecolors='k', lw=0.6, zorder=6)
        c_.plot([0], [0], marker='+', ms=9, mew=1.1, color=RED, zorder=7)
        c_.set_xlim(-lim, lim); c_.set_ylim(lim, -lim); c_.set_aspect('equal', adjustable='box')
        c_.set_xlabel(r'$\Delta x$ (mm)')
        c_.set_ylabel(r'$\Delta z$ (mm)', labelpad=1)
        c_.minorticks_on()
        e0 = F['runs'][f'{run}_clean']['sel_err_mm']; e1 = F['runs'][f'{run}_noisy']['sel_err_mm']
        c_.text(0.03, 0.97, f'{lab}\nADD of $k$: {e0:.1f} / {e1:.1f} mm', transform=c_.transAxes, va='top', ha='left', fontsize=8,
                bbox=dict(fc='white', ec='0.45', lw=0.5, pad=1.5), zorder=9)
        c_.text(-0.30, 1.02, f'({next(tags)})', transform=c_.transAxes, fontsize=9, va='bottom')
        info[f'{name}_{run}'] = dict(sel_clean=F['runs'][f'{run}_clean']['sel'], sel_noisy=F['runs'][f'{run}_noisy']['sel'],
                                     add_sel_clean=round(e0, 2), add_sel_noisy=round(e1, 2), thr_mm=round(thr, 2),
                                     axis_lim_mm=float(lim), n_outside=n_out,
                                     n_conf_eq1_clean=F['runs'][f'{run}_clean']['n_conf_eq1'],
                                     n_conf_eq1_noisy=F['runs'][f'{run}_noisy']['n_conf_eq1'])
    info[f'{name}_depth_range_clean_mm'] = [round(float(zc.min()), 1), round(float(zc.max()), 1)]
    info[f'{name}_noise_rms_mm'] = round(F['noise_rms_mm'], 2)
# legend for (c)
h = [Line2D([], [], ls='none', marker='o', ms=3, mfc=SC, mec=SC, label='Clean'),
     Line2D([], [], ls='none', marker='o', ms=3.5, mfc='none', mec=SC, mew=0.6, label='Noisy'),
     Line2D([], [], ls='none', marker='*', ms=7, mfc='0.6', mec='k', mew=0.6, label='Selected $k$, clean'),
     Line2D([], [], ls='none', marker='*', ms=7, mfc='white', mec='k', mew=0.6, label='Selected $k$, noisy'),
     Line2D([], [], ls='none', marker='+', ms=8, mew=1.1, color=RED, label='GT centre')]
fig.legend(handles=h, loc='lower center', bbox_to_anchor=((cols[3] + pw + 0.10) / W_IN, (rows_y[0] + ph + 0.20) / 4.55),
           ncol=5, handlelength=1.0, columnspacing=0.8, borderpad=0.3, handletextpad=0.3, fontsize=8)
fig.savefig(out + '.pdf', dpi=600); fig.savefig(out + '.png', dpi=300)
json.dump(info, open(out + '_values.json', 'w'), indent=1)
print(json.dumps(info, indent=1))
