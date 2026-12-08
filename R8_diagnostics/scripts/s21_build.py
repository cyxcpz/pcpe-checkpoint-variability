"""Build S21 table and figure panel (b) from analysis_vec JSONs (R8 task 1)."""
import json,glob,os
B='/tmp/claude-1000/r8work/internal/results/cand'
order=['C3_on_s2','C3_on_s3','C3_off_s5','C3_on_s1','C3_on_s4','C3_off_s1','C3_off_s2']
lab={'C3_on_s1':'ON 1','C3_on_s2':'ON 2','C3_on_s3':'ON 3','C3_on_s4':'ON 4','C3_off_s1':'OFF 1','C3_off_s2':'OFF 2','C3_off_s5':'OFF 5'}
J={n:json.load(open(f'{B}/{n}.json')) for n in order if os.path.exists(f'{B}/{n}.json')}
f1=lambda x:f'{x:.1f}'
L=[r'\begin{tabular}{lccccccccccccc}\toprule',
r' & \multicolumn{2}{c}{Oracle $S$ (\%)} & \multicolumn{4}{c}{Counterfactual oracle at 16\,mm (\%)} & \multicolumn{2}{c}{Transl.\ bias (mm)} & \multicolumn{2}{c}{Transl.\ spread (mm)} & \multicolumn{2}{c}{Rot.\ bias ($^\circ$)} & Offset SD\\',
r'\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}',
r'Model & clean & 16\,mm & clean out.\,+\,$\delta\mathbf{p}$ & noisy rot.\ only & iso.\ jitter & centroid shift & clean & 16\,mm & clean & 16\,mm & clean & 16\,mm & (mm)\\\midrule']
for n,j in J.items():
 c=j['cf_oracle_pct']
 L.append(' & '.join([lab[n],f1(j['oracle_clean_nonsym']),f1(j['oracle_noisy_nonsym']),f1(c['tclean_plus_dp']),f1(c['rnoisy_tclean']),f1(c['iso_jitter']),f1(c['centroid_shift']),
  f1(j['clean']['tr_bias']),f1(j['noisy']['tr_bias']),f1(j['clean']['tr_spread']),f1(j['noisy']['tr_spread']),f1(j['clean']['rot_bias']),f1(j['noisy']['rot_bias']),f1(j['clean']['off_sd'])])+r'\\')
L.append(r'\bottomrule\end{tabular}')
open('/tmp/claude-1000/r8work/src/tables/r8_cand.tex','w').write('\n'.join(L))
# gain-frame table
L=[r'\begin{tabular}{lccccccccc}\toprule Model & gain frames & clean best/$0.1D_o$ & clean mean pose/$0.1D_o$ & noisy mean pose/$0.1D_o$ & cands.\ within $0.1D_o$ (16\,mm) & best transl.\ err.\ clean$\to$16\,mm (mm) & CF clean out.\,+\,$\delta\mathbf{p}$ & CF noisy rot.\ only & CF iso.\ jitter\\\midrule']
for n,j in J.items():
 if j.get('gain') and j['gain_frames_nonsym']>=50:
  g=j['gain'];L.append(' & '.join([lab[n],str(j['gain_frames_nonsym']),f'{g["clean_add_min_over_thr"]:.2f}',f'{g["clean_mean_pose_over_thr"]:.2f}',f'{g["noisy_mean_pose_over_thr"]:.2f}',f'{g["n_within_noisy_median"]:.0f}',
   f'{g["clean"]["tr_min"]:.1f}$\\to${g["noisy"]["tr_min"]:.1f}',f1(g['cf_tclean_plus_dp_pct']),f1(g['cf_rnoisy_tclean_pct']),f1(g['cf_iso_jitter_pct'])])+r'\\')
L.append(r'\bottomrule\end{tabular}')
open('/tmp/claude-1000/r8work/src/tables/r8_cand_gain.tex','w').write('\n'.join(L))
for n,j in J.items(): print(n,round(j['oracle_clean_nonsym'],1),round(j['oracle_noisy_nonsym'],1),{k:round(v,1) for k,v in j['cf_oracle_pct'].items()},'gain',j['gain_frames_nonsym'],'loss',j['oracle_loss_frames'],'offchange',j['offset_change_max_mm'],'offsd',j['clean']['off_sd'],'dp',round(j['dp_rms_mm_median'],1),'trmin',round(j['clean']['tr_min'],1),round(j['noisy']['tr_min'],1),'rotmin',round(j['clean']['rot_min'],1),round(j['noisy']['rot_min'],1))
