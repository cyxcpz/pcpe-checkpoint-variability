"""Build S17(d) H9 tables for the supplement from h9_results.json and h9_mech.json (pre-registered plan PROTOCOL_H9.md, sha256 4866cd95)."""
import json;from pathlib import Path
RR=Path.home()/'outputs/pcpe-retrain-ws7000-20261123/results';T=Path(__file__).resolve().parent.parent/'tables'
h=json.load(open(RR/'h9_results.json'));m=json.load(open(RR/'h9_mech.json'))
f=lambda x:('$-$' if x<-0.05 else '')+f'{abs(x):.1f}'
C=['clean','gauss16','gaussclip_kinect','gaussrms_zed2','gaussrms_phoxi','gaussrms_kinect']
nm={'co':'Coordinate-only','con':'ON, continued','coff':'OFF, continued','on':'ON (fresh, H7)','off':'OFF (fresh, H7)'}
r=[f"{nm[v]} & "+" & ".join(f"{h['variant'][f'{v}|{c}']['mean']:.1f} ({h['variant'][f'{v}|{c}']['sd']:.1f})" for c in C)+"\\\\" for v in ('co','con','coff','on','off')]
a="\\begin{tabular}{lcccccc}\\toprule\n & Clean & 16 & 18.8 & 22.3 & 35.9 & 69.0 mm\\\\\\midrule\n"+"\n".join(r)+"\n\\bottomrule\\end{tabular}\n"
e=lambda x:f"{f(x['diff'])} [{f(x['lo'])}, {f(x['hi'])}]"
rows=[('Coordinate-only vs.\\ fresh OFF',h['E_co']),('ON vs.\\ OFF, continued',h['E_cont']),('ON vs.\\ OFF, same models before',h['E_h7_same_models'])]
b="\\begin{tabular}{lccccc}\\toprule\n$E$ (pp) & 16 & 18.8 & 22.3 & 35.9 & 69.0 mm\\\\\\midrule\n"+"\n".join(f"{n} & "+" & ".join(e(d[c]) for c in C[1:])+"\\\\" for n,d in rows)+"\n\\bottomrule\\end{tabular}\n"
cc=h['cont_clean_change'];be=h['cont_best_epoch'];rr=[]
for v in ('on','off'):
  for s in range(1,6):
    k=f'H9c_{v}_s{s}';x=m[k];c=cc[f'{v}_s{s}']
    rr.append(f"{v.upper()} {s} & {c['before']:.1f} & {c['after']:.1f} & {be[k]['best_epoch']} & {'yes' if x['saturated'] else 'no'} & {100*x['frac_conf_ge_0p99']:.0f} & {f(x['dS16'])} & {x['switch_rate']:.0f}\\\\")
for s in range(1,6):
  k=f'H9_co_s{s}';x=m[k]
  rr.append(f"Coord.\\ {s} & -- & {h['S']['co'][s-1]['clean']:.1f} & -- & {'yes' if x['saturated'] else 'no'} & {100*x['frac_conf_ge_0p99']:.0f} & {f(x['dS16'])} & {x['switch_rate']:.0f}\\\\")
c="\\begin{tabular}{lccccccc}\\toprule\nModel & Clean $S$ before & after (\\%) & Best epoch & Saturated & $c{\\ge}0.99$ (\\%) & $\\Delta S_{16}$ (pp) & Switch (\\%)\\\\\\midrule\n"+"\n".join(rr)+"\n\\bottomrule\\end{tabular}\n"
(T/'v2_h9_S.tex').write_text(a);(T/'v2_h9_E.tex').write_text(b);(T/'v2_h9_models.tex').write_text(c)
print(a,b,c)
