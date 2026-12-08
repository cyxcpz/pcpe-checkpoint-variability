"""Generate every number, table and figure of the bandwidth/confidence manuscript from analysis JSON.
Inputs: ~/outputs/pcpe-mechanism-20261122/analysis/*. Outputs: tables/v2_*.tex, tables/v2values.tex, figures/v2_*.pdf/png."""
import json,math,os
from pathlib import Path
import numpy as np
from scipy import stats
import argparse
parser=argparse.ArgumentParser(description='Rebuild v2 tables, numeric macros and Figure 1 from archived summaries')
parser.add_argument('--input-root',type=Path,default=Path(__file__).resolve().parents[2]/'results')
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args(); A=args.input_root.resolve(); M=args.output_dir.resolve()
(M/'tables').mkdir(parents=True,exist_ok=True); (M/'figures').mkdir(parents=True,exist_ok=True)
T=M/'tables';F=M/'figures';V={}
def put(k,v,fmt=None):
  V[k]=(fmt.format(v) if fmt else str(v)).replace('-','$-$') if isinstance(v,(int,float,np.floating,np.integer)) and fmt and float(v)<0 else (fmt.format(v) if fmt else str(v))
r0=json.load(open(A/'r0_diag.json'));wsim=json.load(open(A/'welch_mde_sim.json'))
vp=json.load(open(A/'variance_power.json'));h4=json.load(open(A/'h4.json'));me=json.load(open(A/'mechanism.json'));de=json.load(open(A/'mech_descriptors.json'))
comp={r['condition']:r for r in vp['components_succ_frame']};compE={r['condition']:r for r in vp['components_err_frame']};pw={r['condition']:r for r in vp['power_success_frame']}
def welch_ci(a,b):
  a,b=np.asarray(a,float),np.asarray(b,float);va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b);se=math.sqrt(va+vb);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));q=stats.t.ppf(.975,df);d=a.mean()-b.mean();return d,d-q*se,d+q*se
# ---------- basic ----------
cl=comp['clean'];put('clean.on',np.mean(cl['run_means_on']),'{:.1f}');put('clean.off',np.mean(cl['run_means_off']),'{:.1f}')
d,lo,hi=welch_ci(cl['run_means_on'],cl['run_means_off']);put('clean.diff',d,'{:.1f}');put('clean.lo',lo,'{:.1f}');put('clean.hi',hi,'{:.1f}')
put('clean.runmin',min(cl['run_means_on']+cl['run_means_off']),'{:.1f}');put('clean.runmax',max(cl['run_means_on']+cl['run_means_off']),'{:.1f}')
sh=[r['seed_share'] for r in vp['components_succ_frame']];put('seedshare.min',100*min(sh),'{:.1f}')
sds=[r['sd_seed'] for r in vp['components_succ_frame']];sdr=[r['sd_repeat'] for r in vp['components_succ_frame']]
put('sdseed.min',min(sds),'{:.1f}');put('sdseed.max',max(sds),'{:.1f}');put('sdrep.min',min(sdr),'{:.2f}');put('sdrep.max',max(sdr),'{:.2f}')
for c in ('clean','gauss16'):
  p=pw[c];put(f'sd.{c}',p['sd_run_pp'],'{:.1f}');put(f'sdlo.{c}',p['sd_run_ci95'][0],'{:.1f}');put(f'sdhi.{c}',p['sd_run_ci95'][1],'{:.1f}')
  put(f'mde5.{c}',p['mde_pp_at_n']['5'],'{:.1f}')
  for dl in ('2','5','10'):
    n=p['n_needed'][dl];put(f'n{dl}.{c}',n['point']);put(f'n{dl}lo.{c}',n['sd_lower']);put(f'n{dl}hi.{c}',n['sd_upper'] if n['sd_upper'] else '$>$2000')
s16=vp['single_run_pairs_summary']['gauss16'];put('single.g16.sig',s16['frame_sig']);put('single.g16.on',s16['frame_sig_on_better']);put('single.g16.off',s16['frame_sig_off_better']);put('single.g16.p',comp['gauss16']['p_welch'],'{:.2f}')
sig=[v['frame_sig'] for v in vp['single_run_pairs_summary'].values()];put('single.sigmin',min(sig));put('single.sigmax',max(sig));put('single.ncond',len(sig))
fl=vp['flip']['gauss16'];put('flip.within.min',min(fl['frames_flip_across_inference_seeds_within_run_pct']),'{:.0f}');put('flip.within.max',max(fl['frames_flip_across_inference_seeds_within_run_pct']),'{:.0f}');put('flip.across',fl['frames_flip_across_10_runs_seed901_pct'],'{:.0f}')
# ---------- T1 power ----------
names={'clean':'Clean','gauss16':'Gauss 16 mm','gaussrms_zed2':'G-RMS ZED (22.3 mm)','gaussrms_phoxi':'G-RMS PhoXi (35.9 mm)','gaussrms_kinect':'G-RMS Kinect (69.0 mm)'}
rows=[]
for c in ('clean','gauss16','gaussrms_zed2','gaussrms_phoxi','gaussrms_kinect'):
  r=comp[c];p=pw[c];a,b=r['run_means_on'],r['run_means_off'];d,lo,hi=welch_ci(a,b)
  f=lambda x:('$-$' if x<0 else '')+f'{abs(x):.1f}'
  nn=lambda k:str(p['n_needed'][k]['point']) if p['n_needed'][k]['point'] else '$>$2000'
  rows.append(f"{names[c]} & {f(d)} [{f(lo)}, {f(hi)}] & {r['sd_seed']:.1f} & {r['sd_repeat']:.2f} & {r['p_welch']:.3f} & {p['mde_pp_at_n']['5']:.1f} & {nn('2')} & {nn('5')} & {nn('10')}\\\\")
(T/'v2_power.tex').write_text("\\begin{tabular}{lcccccccc}\n\\toprule\n & ON$-$OFF (pp) & \\multicolumn{2}{c}{SD (pp)} & & MDE & \\multicolumn{3}{c}{Seeds/arm for $\\Delta$}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){7-9}\nCondition & [95\\% Welch CI] & seed & repeat & $p$ & $n{=}5$ & 2 & 5 & 10\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")

names_c={'clean':'Clean','gauss16':'16 mm','gaussrms_zed2':'22.3 mm','gaussrms_phoxi':'35.9 mm','gaussrms_kinect':'69.0 mm'}
rows=[]
for c in ('clean','gauss16','gaussrms_zed2','gaussrms_phoxi','gaussrms_kinect'):
  r=comp[c];p_=pw[c];d,lo,hi=welch_ci(r['run_means_on'],r['run_means_off']);f=lambda x:('$-$' if x<0 else '')+f'{abs(x):.1f}'
  n5=str(p_['n_needed']['5']['point']) if p_['n_needed']['5']['point'] else '$>$2000'
  rows.append(f"{names_c[c]} & {f(d)} [{f(lo)}, {f(hi)}] & {r['sd_seed']:.1f} & {r['p_welch']:.3f} & {p_['mde_pp_at_n']['5']:.1f} & {n5}\\\\")
(T/'v2_power_c.tex').write_text("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & ON$-$OFF (pp) & Seed SD & & MDE & \\\\\n & [95\\% CI] & (pp) & $p$ & (pp) & $n_5$\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")
# ---------- T2 noise scale ----------
G=[('gauss16','Gauss 16'),('gaussclip_kinect','G-capRMS Kinect'),('gaussrms_zed2','G-RMS ZED'),('gaussrms_phoxi','G-RMS PhoXi'),('gaussrms_kinect','G-RMS Kinect')]
rows=[]
for c,lab in G:
  h=h4['conditions'][c];r=comp[c];d,lo,hi=welch_ci(r['run_means_off'],r['run_means_on'])  # excess = OFF delta - ON delta (positive: ON loses more)
  f=lambda x:('$-$' if x<0 else '')+f'{abs(x):.1f}'
  ph=lambda k:(2**k)*math.pi*h['median_du']
  rows.append(f"{lab} & {h['sigma_mm']:.1f} & {h['median_rratio']:.2f} & {h['median_du']:.3f} & {ph(1):.2f} & {ph(3):.2f} & {f(d)} [{f(lo)}, {f(hi)}] & {f(h['spearman_diam_vs_excess_succ'])} ({h['perm_p']:.3f})\\\\")
  put(f'ex.{c}',d,'{:.1f}');put(f'exlo.{c}',lo,'{:.1f}');put(f'exhi.{c}',hi,'{:.1f}');put(f'rho.{c}',h['spearman_diam_vs_excess_succ'],'{:.2f}');put(f'rhop.{c}',h['perm_p'],'{:.3f}')
  put(f'rr.{c}',h['median_rratio'],'{:.2f}');put(f'du.{c}',h['median_du'],'{:.3f}');put(f'ph1.{c}',ph(1),'{:.2f}');put(f'ph3.{c}',ph(3),'{:.2f}');put(f'rhoframe.{c}',h['frame_spearman_du_vs_excess_err'],'{:.2f}');put(f'rhoobjdu.{c}',h['spearman_obj_du_vs_excess_succ'],'{:.2f}')
(T/'v2_scale.tex').write_text("\\begin{tabular}{lccccccc}\n\\toprule\n & $\\sigma$ & $r'/r$ & $d_u$ & \\multicolumn{2}{c}{Phase scale (rad)} & ON excess loss (pp) & $\\rho(D_o,\\cdot)$\\\\\n\\cmidrule(lr){5-6}\nCondition & (mm) & median & median & $k{=}1$ & $k{=}3$ & [95\\% Welch CI] & (perm.\\ $p$)\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")
fws=[r['frame_spearman_du_vs_excess_err'] for r in h4['conditions'].values()];put('rhoframe.min',min(fws),'{:.2f}');put('rhoframe.max',max(fws),'{:.2f}')
# sigma/d exploratory
d_=np.array(h4['diameter_mm']);X=[];Y=[];S=[]
for c,_ in G:
  h=h4['conditions'][c]
  for di,ex in zip(d_,h['excess_succ_pp_by_obj']):X.append(h['sigma_mm']/di);Y.append(ex);S.append(h['sigma_mm'])
X,Y,S=map(np.array,(X,Y,S));Y=np.round(Y,10); # merge numerical tails of theoretically tied success rates
put('sd.rho',stats.spearmanr(X,Y).correlation,'{:.2f}');put('sigma.rho',stats.spearmanr(S,Y).correlation,'{:.2f}')
lowm=X<0.15;put('sd.low.mean',Y[lowm].mean(),'{:.1f}');put('sd.low.n',int(lowm.sum()))
for lo_,hi_,k in [(0.15,0.2,'a'),(0.2,0.3,'b'),(0.3,0.5,'c')]:
  m=(X>=lo_)&(X<hi_);put(f'sd.bin{k}',Y[m].mean(),'{:.1f}')
put('nobj',len(d_));put('diam.min',d_.min(),'{:.0f}');put('diam.max',d_.max(),'{:.0f}')
# ---------- figure 1 ----------
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'font.family':'serif','axes.linewidth':0.6})
fig,ax=plt.subplots(1,2,figsize=(7.0,2.5),gridspec_kw=dict(width_ratios=[1,1.35]))
sg=[h4['conditions'][c]['sigma_mm'] for c,_ in G];exo=[]
for c,_ in G:
  r=comp[c];d,lo,hi=welch_ci(r['run_means_off'],r['run_means_on']);exo.append((d,lo,hi))
exo=np.array(exo);ax[0].errorbar(sg,exo[:,0],yerr=[exo[:,0]-exo[:,1],exo[:,2]-exo[:,0]],fmt='o-',color='k',ms=3,lw=0.8,capsize=2)
ax[0].axhline(0,color='0.6',lw=0.5);ax[0].set_xlabel('Gaussian noise $\\sigma$ (mm)');ax[0].set_ylabel('ON excess success loss (pp)');ax[0].set_title('(a) Dose response, 95% Welch CI',fontsize=8)
cmap=plt.get_cmap('viridis');
for i,(c,lab) in enumerate(G):
  h=h4['conditions'][c];ax[1].scatter(h['sigma_mm']/d_,h['excess_succ_pp_by_obj'],s=10,color=cmap(0.08+0.75*i/4),label=f"$\\sigma$={h['sigma_mm']:.1f}")
ax[1].axhline(0,color='0.6',lw=0.5);ax[1].axvline(0.15,color='0.6',lw=0.5,ls='--');ax[1].set_xscale('log');ax[1].set_xticks([0.05,0.1,0.2,0.5,1.0]);ax[1].set_xticklabels(['0.05','0.1','0.2','0.5','1']);ax[1].minorticks_off();ax[1].set_xlabel('$\\sigma/D_o$');ax[1].set_ylabel('Per-object ON excess loss (pp)');ax[1].legend(fontsize=6,frameon=False,loc='upper left');ax[1].set_title('(b) Per object, mean over seeds (exploratory)',fontsize=8)
fig.tight_layout();fig.savefig(F/'fig1_scale.pdf',bbox_inches='tight',pad_inches=0.02);fig.savefig(F/'fig1_scale.png',dpi=330,bbox_inches='tight',pad_inches=0.02);plt.close(fig)
# ---------- T4 mechanism ----------
order=[f'C3_{v}_s{s}' for v in ('on','off') for s in range(1,6)]
lab=lambda r:('ON' if '_on_' in r else 'OFF')+' '+r[-1]
rows=[]
for r in order:
  m=me['per_run'][r]['mean'];dd=de[r]['clean'];g=de[r]['gauss16']
  sat=f"{100*r0['a'][r]['clean']['frac_points_conf_ge_0p99']:.0f}"
  f=lambda x:'0.0' if abs(x)<0.05 else (('$-$' if x<0 else '$+$')+f'{abs(x):.1f}')
  rows.append(f"{lab(r)} & {m['clean_succ']:.1f} & {f(m['delta_succ_pp'])} & {m['switch_rate_pct']:.0f} & {f(m['drift_mm'])} & {f(m['switch_mm'])} & {dd['perr_iqr_mm']:.1f} & {dd['perr_min_mm']:.1f}$\\to${g['perr_min_mm']:.1f} & {sat} & {('--' if r0['a'][r]['clean']['frac_points_conf_ge_0p99']>0.95 else f(dd['corr_conf_vs_err_spearman']))}\\\\")
(T/'v2_mech.tex').write_text("\\begin{tabular}{lccccccccc}\n\\toprule\n & Clean & $\\Delta S$ & Switch & Drift & Switch & Hyp.\\ IQR & Best hyp.\\ (mm) & $c{\\ge}0.99$ & $\\rho$(conf,\\\\\nModel & $S$ (\\%) & (pp) & (\\%) & (mm) & (mm) & (mm) & clean$\\to$noisy & (\\%) & error)\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")
H1=me['H1'];put('h1.rho',H1['spearman_rho'],'{:.2f}');put('h1.p',H1['perm_p_two_sided'],'{:.4f}');put('h1.n',H1['n_runs'])
weak=['C3_on_s2','C3_on_s3','C3_off_s5'];strong=[r for r in order if r not in weak]
sw=[me['per_run'][r]['mean']['switch_rate_pct'] for r in weak];put('sw.weak.min',min(sw),'{:.0f}');put('sw.weak.max',max(sw),'{:.0f}')
sws=[me['per_run'][r]['mean']['switch_rate_pct'] for r in strong];put('sw.strong.min',min(sws),'{:.0f}');put('sw.strong.max',max(sws),'{:.0f}')
gn=[me['per_run'][r]['mean']['gains_needing_switch']/me['per_run'][r]['mean']['gains']*100 for r in weak];put('gainsw.min',min(gn),'{:.0f}');put('gainsw.max',max(gn),'{:.0f}')
rk=[me['per_run'][r]['mean']['clean_sel_rank_pct_median'] for r in weak];put('rank.weak.max',max(rk),'{:.1f}');rks=[me['per_run'][r]['mean']['clean_sel_rank_pct_median'] for r in strong];put('rank.strong.min',min(rks),'{:.0f}');put('rank.strong.max',max(rks),'{:.0f}')
put('hypmed.weak',np.mean([de[r]['clean']['perr_median_mm'] for r in weak]),'{:.0f}');put('hypmed.strong.max',max(de[r]['clean']['perr_median_mm'] for r in strong),'{:.1f}')
put('nseeds.mech.min',min(me['per_run'][r]['mean']['n_seeds'] for r in order));put('nseeds.mech.max',max(me['per_run'][r]['mean']['n_seeds'] for r in order))
# figure 2
fig,ax=plt.subplots(1,2,figsize=(7.0,2.4))
for r in order:
  m=me['per_run'][r]['mean'];c='C0' if '_on_' in r else 'C3';mk='o' if '_on_' in r else 's'
  off_={'C3_on_s1':(6,1),'C3_on_s5':(2,8),'C3_on_s4':(4,-6),'C3_off_s2':(-8,8),'C3_off_s3':(-26,-8),'C3_off_s1':(4,-7)}.get(r,(4,2))
  ax[0].scatter(m['clean_succ'],m['delta_succ_pp'],color=c,marker=mk,s=18,label=('PCPE-ON' if r=='C3_on_s1' else ('PCPE-OFF' if r=='C3_off_s1' else None)));ax[0].annotate(lab(r),(m['clean_succ'],m['delta_succ_pp']),fontsize=6.5,xytext=off_,textcoords='offset points')
ax[0].set_xlim(63,100);ax[0].axhline(0,color='0.6',lw=0.5);ax[0].set_xlabel('Clean success $S$ (%)');ax[0].set_ylabel('$\\Delta S$ at 16 mm (pp)');ax[0].legend(fontsize=6.5,frameon=False,loc='center left');ax[0].set_title(f"(a) Spearman $\\rho={H1['spearman_rho']:.2f}$, permutation $p={H1['perm_p_two_sided']:.4f}$",fontsize=8)
x=np.arange(len(order));dr=[me['per_run'][r]['mean']['drift_mm'] for r in order];sw_=[me['per_run'][r]['mean']['switch_mm'] for r in order]
ax[1].bar(x-0.2,dr,0.4,label='same-point drift',color='0.55');ax[1].bar(x+0.2,sw_,0.4,label='selection switch',color='C2');ax[1].axhline(0,color='k',lw=0.5)
ax[1].set_xticks(x);ax[1].set_xticklabels([lab(r) for r in order],rotation=60,fontsize=6);ax[1].set_ylabel('Mean error change (mm)');ax[1].legend(fontsize=6,frameon=False);ax[1].set_title('(b) Decomposition of the 16 mm error change',fontsize=8)
fig.tight_layout();fig.savefig(F/'v2_mech.pdf');fig.savefig(F/'v2_mech.png',dpi=200);plt.close(fig)

# ---------- round-0 review diagnostics (post hoc) ----------
rows=[]
for r in order:
  b=r0['b'][r];g=lambda x:'0.0' if abs(x)<0.05 else (('$-$' if x<0 else '$+$')+f'{abs(x):.1f}')
  rows.append(f"{lab(r)} & {b['S_clean']:.1f} & {b['S_noisy_argmax']:.1f} & {b['S_noisy_retained_clean_index']:.1f} & {b['S_noisy_random']:.1f} & {b['S_noisy_oracle']:.1f} & {g(b['drift_term'])} & {g(b['switch_term'])} & {b['gains_pct']:.1f} & {b['losses_pct']:.1f}\\\\")
(T/'v2_select.tex').write_text("\\begin{tabular}{lcccccccccc}\n\\toprule\n & Clean & \\multicolumn{4}{c}{Noisy $S$ (\\%) with selection by} & \\multicolumn{2}{c}{$\\Delta S$ terms (pp)} & Gains & Losses\\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\nModel & $S$ (\\%) & conf. & clean $k$ & random & oracle & drift & switch & (\\%) & (\\%)\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")
wk=[r0['b'][r] for r in weak];st=[r0['b'][r] for r in strong]
put('sel.weak.argmin',min(x['S_noisy_argmax'] for x in wk),'{:.0f}');put('sel.weak.argmax',max(x['S_noisy_argmax'] for x in wk),'{:.0f}')
put('sel.weak.retmin',min(x['S_noisy_retained_clean_index'] for x in wk),'{:.0f}');put('sel.weak.retmax',max(x['S_noisy_retained_clean_index'] for x in wk),'{:.0f}')
put('sel.weak.rndmax',max(x['S_noisy_random'] for x in wk),'{:.0f}');put('sel.weak.oramin',min(x['S_noisy_oracle'] for x in wk),'{:.0f}');put('sel.weak.oramax',max(x['S_noisy_oracle'] for x in wk),'{:.0f}')
put('sel.strong.rndgap',max(x['S_noisy_argmax']-x['S_noisy_random'] for x in st),'{:.1f}')
put('sel.weak.swmin',min(x['switch_term'] for x in wk),'{:.0f}');put('sel.weak.swmax',max(x['switch_term'] for x in wk),'{:.0f}')
put('sel.weak.drmin',min(-x['drift_term'] for x in wk),'{:.0f}');put('sel.weak.drmax',max(-x['drift_term'] for x in wk),'{:.0f}')
put('sel.weak.lossw.min',min(x['losses_due_to_switch_pct_of_losses'] for x in wk),'{:.0f}');put('sel.weak.lossw.max',max(x['losses_due_to_switch_pct_of_losses'] for x in wk),'{:.0f}')
ca=lambda rr,k:[r0['a'][r]['clean'][k] for r in rr]
put('conf.strong.min',100*min(ca(strong,'frac_points_conf_ge_0p99')),'{:.0f}')
put('conf.weak.medmin',min(ca(weak,'conf_median')),'{:.2f}');put('conf.weak.medmax',max(ca(weak,'conf_median')),'{:.2f}')
put('conf.weak.fmin',100*min(ca(weak,'frac_points_conf_ge_0p99')),'{:.0f}');put('conf.weak.fmax',100*max(ca(weak,'frac_points_conf_ge_0p99')),'{:.0f}')
put('hypw.strong.min',100*min(ca(strong,'frac_hyp_err_lt_w')),'{:.0f}');put('hypw.strong.max',100*max(ca(strong,'frac_hyp_err_lt_w')),'{:.0f}')
put('allw.strong.min',100*min(ca(strong,'frac_frames_all_hyp_lt_w')),'{:.0f}');put('allw.strong.max',100*max(ca(strong,'frac_frames_all_hyp_lt_w')),'{:.0f}')
put('hypw.weak.max',100*max(ca(weak,'frac_hyp_err_lt_w')),'{:.0f}')
for fk,nm in (('thr_0.05D','t05'),('thr_0.15D','t15')):
  for c in ('gaussrms_phoxi','gaussrms_kinect'):
    put(f'{nm}.{c}',r0['c'][fk][c]['excess_loss_pp'],'{:.1f}');put(f'{nm}p.{c}',r0['c'][fk][c]['welch_p'],'{:.3f}')
for c in ('gaussrms_phoxi','gaussrms_kinect'):
  put(f'exmm.{c}',r0['c']['thr_0.10D'][c]['excess_mean_err_increase_mm'],'{:.1f}');put(f'exmmp.{c}',r0['c']['thr_0.10D'][c]['welch_p_mm'],'{:.3f}')
for c in ('clean','gauss16'):put(f'mdew.{c}',wsim[c]['mde_welch_sim_n5'],'{:.1f}')

rows=[]
for r in order:
  m=me['per_run'][r]['mean'];b=r0['b'][r];a=r0['a'][r]['clean'];g=lambda x:'0.0' if abs(x)<0.05 else (('$-$' if x<0 else '$+$')+f'{abs(x):.1f}')
  rows.append(f"{lab(r)} & {m['clean_succ']:.1f} & {g(m['delta_succ_pp'])} & {m['switch_rate_pct']:.0f} & {de[r]['clean']['perr_iqr_mm']:.1f} & {100*a['frac_points_conf_ge_0p99']:.0f} & {m['clean_sel_rank_pct_median']:.1f} & {b['S_noisy_argmax']:.1f} & {b['S_noisy_retained_clean_index']:.1f} & {b['S_noisy_random']:.1f} & {b['S_noisy_oracle']:.1f} & {g(b['drift_term'])} & {g(b['switch_term'])}\\\\")
(T/'v2_mechsel.tex').write_text("\\begin{tabular}{lcccccccccccc}\n\\toprule\n & Clean & $\\Delta S$ & Switch & Hyp. & $c{\\ge}0.99$ & Sel. & \\multicolumn{4}{c}{Noisy $S$ (\\%) with selection by} & \\multicolumn{2}{c}{$\\Delta S$ terms (pp)}\\\\\n\\cmidrule(lr){8-11}\\cmidrule(lr){12-13}\nModel & $S$ (\\%) & (pp) & (\\%) & IQR (mm) & (\\%) & rank (\\%) & conf. & clean $k$ & random & oracle & drift & switch\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")
# ---------- H6 (optional) ----------
h6p=A/'h6_summaries.json'
if h6p.exists():
  h6=json.load(open(h6p));base=json.load(open(A/'c3_seed901_summaries.json'));c_=json.load(open(A/'c_radius.json'));put('c.radius',c_['c'],'{:.2f}')
  rows=[]
  def dlt(src,run,cond,key=None):
    return src[f'{run}|{cond}']['s']-src[f'{run}|clean']['s']
  offD={cond:[dlt(base,f'C3_off_s{s}',cond) for s in range(1,6)] for cond in ('gaussrms_zed2','gaussrms_phoxi')}
  for mode,lab_ in (('baseline','Unmodified'),('robust_radius','Robust radius'),('band_trunc','Bands $k\\ge2$ removed')):
    src=base if mode=='baseline' else {f"{k.split('|')[0]}|{k.split('|')[2]}":v for k,v in h6.items() if k.split('|')[1]==mode}
    cleanS=np.mean([src[f'C3_on_s{s}|clean']['s'] for s in range(1,6)])
    cells=[f'{cleanS:.1f}']
    for cond in ('gaussrms_zed2','gaussrms_phoxi'):
      onD=[dlt(src,f'C3_on_s{s}',cond) for s in range(1,6)];d,lo,hi=welch_ci(offD[cond],onD)
      f=lambda x:('$-$' if x<0 else '')+f'{abs(x):.1f}'
      cells.append(f'{f(d)} [{f(lo)}, {f(hi)}]');put(f'h6.{mode}.{cond}',d,'{:.1f}');put(f'h6lo.{mode}.{cond}',lo,'{:.1f}');put(f'h6hi.{mode}.{cond}',hi,'{:.1f}')
    put(f'h6.{mode}.clean',cleanS,'{:.1f}')
    if mode!='baseline':
      pdiff=np.array([dlt(src,f'C3_on_s{s}','gaussrms_phoxi')-dlt(base,f'C3_on_s{s}','gaussrms_phoxi') for s in range(1,6)])
      q=stats.t.ppf(.975,4)*pdiff.std(ddof=1)/math.sqrt(5);pm=pdiff.mean()
      put(f'h6pair.{mode}',pm,'{:.1f}');put(f'h6pairlo.{mode}',pm-q,'{:.1f}');put(f'h6pairhi.{mode}',pm+q,'{:.1f}')
      cells.append(f'{f(pm)} [{f(pm-q)}, {f(pm+q)}]')
    else: cells.append('--')
    rows.append(f"{lab_} & "+" & ".join(cells)+"\\\\")
  (T/'v2_h6.tex').write_text("\\begin{tabular}{lcccc}\n\\toprule\n & ON clean & \\multicolumn{2}{c}{ON excess loss vs.\\ OFF (pp) [95\\% Welch CI]} & $\\Delta S$ vs.\\ unmodified\\\\\n\\cmidrule(lr){3-4}\nPCPE input at inference & $S$ (\\%) & 22.3 mm & 35.9 mm & 35.9 mm [paired CI]\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")


# ---------- H7 retraining / H8 replication (optional; results pulled from ws7000) ----------
RR=A
if (RR/'h7_results.json').exists():
  h7=json.load(open(RR/'h7_results.json'));g=lambda x:'0.0' if abs(x)<0.05 else ('$-$' if x<0 else '')+f'{abs(x):.1f}'
  nm={'on':'ON','off':'OFF','rr':'Robust $r$','lb':'$K{=}2$'}
  rows=[]
  for v in ('on','off','rr','lb'):
    va=h7['variant'];cl=va[f'{v}|clean']
    dl=[np.mean([h7['S'][f'H7_{v}_s{s}|{c}']-h7['S'][f'H7_{v}_s{s}|clean'] for s in range(1,6)]) for c in ('gaussrms_phoxi',)]
    e=h7['excess'].get(f'{v}|gaussrms_phoxi');vo=h7['vs_on'].get(f'{v}|gaussrms_phoxi')
    rows.append(f"{nm[v]} & {cl['mean']:.1f} ({cl['sd']:.1f}) & "+" & ".join(g(x) for x in dl)+" & "+(f"{g(e['diff'])} [{g(e['lo'])}, {g(e['hi'])}]" if e else '--')+" & "+(f"{g(vo['diff'])} ({h7['primary']['P1_lb_vs_on' if v=='lb' else 'P2_rr_vs_on']['p_holm']:.2f})" if vo else '--')+"\\\\")
    put(f'h7.clean.{v}',cl['mean'],'{:.1f}');put(f'h7.cleansd.{v}',cl['sd'],'{:.1f}')
    for c in ('gaussrms_zed2','gaussrms_phoxi','gaussrms_kinect'):
      if f'{v}|{c}' in h7['excess']:
        e=h7['excess'][f'{v}|{c}'];put(f'h7.ex.{v}.{c}',e['diff'],'{:.1f}');put(f'h7.exlo.{v}.{c}',e['lo'],'{:.1f}');put(f'h7.exhi.{v}.{c}',e['hi'],'{:.1f}');put(f'h7.exp.{v}.{c}',e['p'],'{:.3f}')
  if (RR/'h9_results.json').exists():
    h9=json.load(open(RR/'h9_results.json'));va9=h9['variant'];rows.append('\\midrule')
    for v,lab in (('co','Coord.'),('con','ON, cont.'),('coff','OFF, cont.')):
      cl=va9[f'{v}|clean'];ds=va9[f'{v}|gaussrms_phoxi']['mean']-cl['mean']
      e=h9['E_co']['gaussrms_phoxi'] if v=='co' else (h9['Q9b_primary'] if v=='con' else None);q=h9['Q9a_primary']
      rows.append(f"{lab} & {cl['mean']:.1f} ({cl['sd']:.1f}) & {g(ds)} & "+(f"{g(e['diff'])} [{g(e['lo'])}, {g(e['hi'])}]" if e else '--')+" & "+(f"{g(q['diff'])} ({q['p']:.2f})" if v=='co' else '--')+"\\\\")
      put(f'h9.clean.{v}',cl['mean'],'{:.1f}');put(f'h9.cleansd.{v}',cl['sd'],'{:.1f}')
    for k in ('Q9a_primary','Q9a_paired_sensitivity','Q9b_primary'):
      x=h9[k];put(f'h9.{k}.d',x['diff'],'{:.1f}');put(f'h9.{k}.lo',x['lo'],'{:.1f}');put(f'h9.{k}.hi',x['hi'],'{:.1f}');put(f'h9.{k}.p',x['p'],'{:.3f}')
    for c in ('gauss16','gaussrms_phoxi','gaussrms_kinect'):
      for nmk,src in (('eco',h9['E_co']),('econt',h9['E_cont']),('eh7',h9['E_h7_same_models'])):
        x=src[c];put(f'h9.{nmk}.{c}',x['diff'],'{:.1f}');put(f'h9.{nmk}lo.{c}',x['lo'],'{:.1f}');put(f'h9.{nmk}hi.{c}',x['hi'],'{:.1f}');put(f'h9.{nmk}p.{c}',x['p'],'{:.3f}')
    cc=h9['cont_clean_change'];put('h9.cont.maxchg',max(abs(v['after']-v['before']) for v in cc.values()),'{:.1f}')
    put('h9.cont.nkept',sum(abs(v['after']-v['before'])<1e-9 for v in cc.values()))
    put('h9.weak.co',h9['weak_count']['co']);put('h9.weak.con',h9['weak_count']['con'])
    if (RR/'h9_mech.json').exists():
      m9=json.load(open(RR/'h9_mech.json'));put('h9.co.nuns',sum(not m9[f'H9_co_s{s}']['saturated'] for s in range(1,6)))
      put('h9.co.unsgainmax',max(m9[f'H9_co_s{s}']['dS16'] for s in range(1,6)),'{:.1f}')
  (T/'v2_h7.tex').write_text("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & Clean $S$ & $\\Delta S$ & $E$ (pp) & vs.\\ ON\\\\\n & \\% (SD) & (pp) & [95\\% CI] & ($p$)\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")
  for k,key in (('p1','P1_lb_vs_on'),('p2','P2_rr_vs_on')):
    x=h7['primary'][key];put(f'h7.{k}.d',x['diff'],'{:.1f}');put(f'h7.{k}.lo',x['lo'],'{:.1f}');put(f'h7.{k}.hi',x['hi'],'{:.1f}');put(f'h7.{k}.p',x['p'],'{:.3f}');put(f'h7.{k}.ph',x['p_holm'],'{:.3f}')
  for v in ('off','rr','lb'):
    x=h7['clean_vs_on'][v];put(f'h7.cvo.{v}',x['diff'],'{:.1f}');put(f'h7.cvolo.{v}',x['lo'],'{:.1f}');put(f'h7.cvohi.{v}',x['hi'],'{:.1f}')
if (RR/'h8_results.json').exists():
  h8=json.load(open(RR/'h8_results.json'));pr=h8['per_run'];g=lambda x:'0.0' if abs(x)<0.05 else ('$-$' if x<0 else '')+f'{abs(x):.1f}'
  for k in ('P8a_primary_on_off','P8a_all20'):put(f'h8.{k}.rho',h8[k]['rho'],'{:.2f}');put(f'h8.{k}.p',h8[k]['p_one_sided'],'{:.4f}');put(f'h8.{k}.n',h8[k]['n'])
  b=h8['P8b'];put('h8.p8b.nsat',b['n_sat']);put('h8.p8b.nuns',b['n_unsat']);put('h8.p8b.p',b['p_one_sided'] if b['p_one_sided'] is not None else float('nan'),'{:.3f}')
  rows=[]
  for r,x in sorted(pr.items(),key=lambda t:('on off rr lb'.split().index(t[1]['variant']),t[0])):
    ph=x['posthoc'];vv={'on':'ON','off':'OFF','rr':'RR','lb':'K2'}[x['variant']]
    rows.append(f"{vv} {r[-1]} & {x['clean_S']:.1f} & {g(x['dS'])} & {x['switch_rate']:.0f} & {g(x['drift_mm'])} & {g(x['switch_mm'])} & {x['sel_rank_median']:.1f} & {x['H_median']:.3f} & {100*ph['frac_conf_ge_0p99']:.0f} & {ph['S_noisy_argmax']:.1f} & {ph['S_noisy_retained_clean_index']:.1f} & {ph['S_noisy_random']:.1f}\\\\")
  (T/'v2_h8.tex').write_text("\\begin{tabular}{lccccccccccc}\n\\toprule\n & Clean & $\\Delta S$ & Switch & Drift & Switch & Sel.\\ rank & Entropy & $c{\\ge}0.99$ & \\multicolumn{3}{c}{Noisy $S$ (\\%) by}\\\\\n\\cmidrule(lr){10-12}\nModel & $S$ (\\%) & (pp) & (\\%) & (mm) & (mm) & (\\%) & median & (\\%) & conf. & clean $k$ & random\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")
# ---------- LM-O (Occlusion-LineMOD) ----------
lp=A/'lmo_summary.json'
if lp.exists():
  L=json.load(open(lp));pv=L['per_variant']
  put('lmo.n',L['n_instances']);put('lmo.nexcl',L['sensitivity_excl_29_train_images']['n_instances'])
  _x=L['sensitivity_excl_29_train_images']['on_minus_off_deltaS']['gauss35.86'];put('lmo.exexcl.gauss35.86',-_x['diff'],'{:.1f}');put('lmo.exexclp.gauss35.86',_x['p'],'{:.3f}')
  f=lambda x:('$-$' if x<0 else '')+f'{abs(x):.1f}'
  lv=[('clean','Clean'),('gauss16','16'),('gauss22.28','22.3'),('gauss35.86','35.9'),('gauss68.96','69.0')]
  rows=[]
  for t,lab_ in lv:
    on,off=pv['on'][t]['success'],pv['off'][t]['success'];d=L['on_minus_off_S'][t]
    cells=[lab_,f"{on['mean']:.1f} ({on['sd']:.1f})",f"{off['mean']:.1f} ({off['sd']:.1f})",f"{f(d['diff'])} [{f(d['ci95'][0])}, {f(d['ci95'][1])}]"]
    if t=='clean':cells.append('--')
    else:
      e=L['on_minus_off_deltaS'][t];ex=-e['diff'];cells.append(f"{f(ex)} [{f(-e['ci95'][1])}, {f(-e['ci95'][0])}], $p={e['p']:.3f}$")
      put(f'lmo.ex.{t}',ex,'{:.1f}');put(f'lmo.exlo.{t}',-e['ci95'][1],'{:.1f}');put(f'lmo.exhi.{t}',-e['ci95'][0],'{:.1f}');put(f'lmo.exp.{t}',e['p'],'{:.3f}')
    put(f'lmo.on.{t}',on['mean'],'{:.1f}');put(f'lmo.off.{t}',off['mean'],'{:.1f}');put(f'lmo.onsd.{t}',on['sd'],'{:.1f}');put(f'lmo.offsd.{t}',off['sd'],'{:.1f}')
    put(f'lmo.d.{t}',d['diff'],'{:.1f}');put(f'lmo.dlo.{t}',d['ci95'][0],'{:.1f}');put(f'lmo.dhi.{t}',d['ci95'][1],'{:.1f}');put(f'lmo.dp.{t}',d['p'],'{:.3f}')
    rows.append(' & '.join(cells)+'\\\\')
  (T/'v2_lmo.tex').write_text("\\begin{tabular}{lcccc}\n\\toprule\n$\\sigma$ (mm) & ON $S$ (SD) & OFF $S$ (SD) & ON$-$OFF $S$ [95\\% CI] & Excess loss $E$ [95\\% CI]\\\\\n\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\n\\end{tabular}\n")
  sx=L['sensitivity_excl_29_train_images']
  e=sx['on_minus_off_deltaS']['gauss35.86'];put('lmo.sens.ex',-e['diff'],'{:.1f}');put('lmo.sens.p',e['p'],'{:.3f}')
  for t in ('gauss16','gauss22.28','gauss68.96'):
    e=sx['on_minus_off_deltaS'][t];put(f'lmo.sens.ex.{t}',-e['diff'],'{:.1f}');put(f'lmo.sens.p.{t}',e['p'],'{:.3f}')
  pv=sx['per_variant_success'];put('lmo.sens.clean',pv['on']['clean']['mean']-pv['off']['clean']['mean'],'{:.1f}')
  po=L['per_object']
  for o,nm in (('1','ape'),('9','duck'),('5','can'),('11','glue')):
    for v in ('ON','OFF'):
      put(f'lmo.obj.{nm}.{v}.clean',po[v]['clean'][o],'{:.1f}');put(f'lmo.obj.{nm}.{v}.p35',po[v]['gauss35.86'][o],'{:.1f}')
with open(T/'v2values.tex','w') as f:
  f.write('% generated by scripts/build_assets.py; do not edit\n\\makeatletter\n\\newcommand{\\W}[1]{\\@ifundefined{w@#1}{\\textbf{??#1}}{\\csname w@#1\\endcsname}}\n')
  for k,v in sorted(V.items()):f.write(f'\\expandafter\\def\\csname w@{k}\\endcsname{{{v}}}\n')
  f.write('\\makeatother\n')
json.dump(V,open(T/'v2values_index.json','w'),indent=1,ensure_ascii=False);print(len(V),'values')
