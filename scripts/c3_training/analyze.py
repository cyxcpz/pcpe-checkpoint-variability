"""Independent reaggregation: per-frame files, per-object thresholds, seed-level inference."""
import sys,json,hashlib,math
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml
from experiment_queue import matrix,conditions,validate
R=Path(__file__).resolve().parent.parent;out=R/'results';out.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,x):(out/name).write_text(json.dumps(x,indent=2,allow_nan=False))
def main():
 jobs=matrix();assert all(validate(j) for j in jobs),'incomplete jobs'
 frozen=json.loads((R/'source-manifest.json').read_text())
 for name,h in frozen.items():assert sha(R/name)==h,('source changed',name)
 info=yaml.safe_load((R/'code/datasets/linemod/Linemod_preprocessed/models/models_info.yml').read_text());expected=set(map(tuple,json.loads((R/'split.json').read_text())['test']))
 data_root=R/'code/datasets/linemod/Linemod_preprocessed'
 for name,rec in json.loads((R/'input-manifest.json').read_text()).items():
  p=data_root/name;assert p.stat().st_size==rec['bytes'] and sha(p)==rec['sha256'], ('input changed',name)
 raw={};manifest={};geo_count=0
 for j in jobs:
  if j['kind']!='eval':continue
  f=Path(j['done']);s=json.loads(f.read_text());p=f.with_name('perframe.npz');z=np.load(p);err=z['error_m'];ob=z['obj'];fr=z['frame']
  assert len(err)==13407 and np.isfinite(err).all() and (err>=0).all();assert len(set(zip(ob.tolist(),fr.tolist())))==len(err);assert set(zip(ob.tolist(),fr.tolist()))==expected
  thr=np.array([info[int(k)]['diameter']/10000 for k in ob]);v=dict(success_pct=float(100*np.mean(err<thr)),mean_mm=float(1000*np.mean(err)),p95_mm=float(1000*np.percentile(err,95)))
  for k,val in v.items():assert abs(val-s[k])<1e-8,(f,k)
  for k in set(ob):
   po=s['per_object'][str(k)];assert po['n']==int((ob==k).sum()) and abs(po['success_pct']-100*np.mean(err[ob==k]<thr[ob==k]))<1e-8
  assert sha(p)==s['data_sha256'];assert sha(R/'runs'/s['run']/'best.pth')==s['checkpoint_sha256']
  az=np.load(f.with_name('geometry_audit.npz'))
  for a in s['geometry_check']:
   k=str(a['index']);q=az[k+'_q'].astype(float);rot=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();pred=az[k+'_mesh'].astype(float)@rot.T+az[k+'_t'].astype(float);target=az[k+'_target'].astype(float)
   e=cKDTree(target).query(pred)[0].mean() if a['obj'] in (10,11) else np.linalg.norm(pred-target,axis=1).mean()
   assert abs(e-err[int(k)])<2e-6;geo_count+=1
  raw.setdefault(s['run'],{})[s['tag']]=v
  for q in (f,p,f.with_name('geometry_audit.npz')):manifest[str(q.relative_to(R))]=sha(q)
 rng=np.random.default_rng(20261023)
 def comparison(a,b):
  a=np.asarray(a);b=np.asarray(b);delta=float(a.mean()-b.mean());boot=a[rng.integers(len(a),size=(20000,len(a)))].mean(1)-b[rng.integers(len(b),size=(20000,len(b)))].mean(1)
  va=a.var(ddof=1)/len(a);vb=b.var(ddof=1)/len(b);se=math.sqrt(va+vb)
  if se:
   df=(va+vb)**2/(va*va/(len(a)-1)+vb*vb/(len(b)-1));half=stats.t.ppf(.975,df)*se;p=float(2*stats.t.sf(abs(delta)/se,df))
  else:half=0.;p=1. if delta==0 else 0.
  return dict(on=a.tolist(),off=b.tolist(),on_mean=float(a.mean()),off_mean=float(b.mean()),on_sd=float(a.std(ddof=1)),off_sd=float(b.std(ddof=1)),diff=delta,bootstrap_ci=np.percentile(boot,[2.5,97.5]).tolist(),welch_ci=[delta-half,delta+half],p_welch=p)
 summary={};seedvals={}
 for tag,_ in conditions():
  byrun={r:{metric:float(np.mean([v[f'{tag}_n{n}'][metric] for n in range(1,4)])) for metric in ('success_pct','mean_mm','p95_mm')} for r,v in raw.items()};seedvals[tag]=byrun
  summary[tag]={k:comparison([v[k] for r,v in byrun.items() if '_on_' in r],[v[k] for r,v in byrun.items() if '_off_' in r]) for k in ('success_pct','mean_mm','p95_mm')}
 # Holm across the 19 conditions, separately for each prespecified outcome.
 for metric in ('success_pct','mean_mm','p95_mm'):
  order=sorted(summary,key=lambda t:summary[t][metric]['p_welch']);last=0.
  for rank,tag in enumerate(order):
   last=max(last,min(1.,(len(order)-rank)*summary[tag][metric]['p_welch']));summary[tag][metric]['p_holm']=last
 # Within-model condition contrasts retain model seed as the unit, not noise replicate or frame.
 shape={}
 for sensor in ('phoxi','zed2','kinect'):
  shape[sensor]={}
  for kind,ta,tb in [('full','het_','gaussrms_'),('clipped','clip_','gaussclip_')]:
   shape[sensor][kind]={k:comparison([seedvals[ta+sensor][r][k]-seedvals[tb+sensor][r][k] for r in raw if '_on_' in r],[seedvals[ta+sensor][r][k]-seedvals[tb+sensor][r][k] for r in raw if '_off_' in r]) for k in ('success_pct','p95_mm')}
 stability={}
 for r in raw:
  hist=[json.loads(x) for x in (R/'runs'/r/'history.jsonl').read_text().splitlines()];assert len(hist)==120 and [x['epoch'] for x in hist]==list(range(120));assert all(x['projection_max_change']>0 for x in hist)
  val=[x for x in hist if x['validation']];tail=[x['validation']['mean_mm'] for x in val[-4:]];span=(max(tail)-min(tail))/max(np.mean(tail),1e-12)
  stability[r]=dict(best=json.loads((R/'runs'/r/'best.json').read_text()),last_four_val_mean_mm=tail,relative_range=float(span),stable_1pct=bool(span<=.01),note='Descriptive stability only, not proof of convergence')
  for f in (R/'runs'/r).glob('*.json*'):manifest[str(f.relative_to(R))]=sha(f)
 write('summary.json',dict(conditions=summary,shape=shape,seed_values=seedvals,training=stability));write('evidence_manifest.json',manifest)
 lines=['# C3 全FP32修正版实验：逐帧独立复算报告','','状态：实验完成；等待稿件修订和科学复核，尚不能标为仅等真机。',f'10个训练运行；{len(raw)*len(conditions())*3}个全测试评估；{geo_count}帧独立几何抽检。','训练种子为统计单位；每个种子先平均3次噪声重复。ON/OFF非配对推断；原始数据、失败和旧结果保留。','','|条件|成功率 ON/OFF (%)|差值95% Welch CI (pp)|P95 ON/OFF (mm)|P95差95% Welch CI (mm)|','|---|---|---|---|---|']
 for tag,v in summary.items():
  s=v['success_pct'];p=v['p95_mm'];lines.append(f"|{tag}|{s['on_mean']:.2f}/{s['off_mean']:.2f}|{s['welch_ci'][0]:.2f}, {s['welch_ci'][1]:.2f}|{p['on_mean']:.2f}/{p['off_mean']:.2f}|{p['welch_ci'][0]:.2f}, {p['welch_ci'][1]:.2f}|")
 lines+=['','固定预算120轮，是否充分收敛需看逐种子诊断；不支持“已充分收敛”时必须保留限制。','新实现与旧结果同时改变投影层训练、验证协议、随机流和评价几何，不能把差异仅归因于延长训练。','仍是一个架构和一个重复使用的数据集；不声称普适鲁棒性或真实相机位姿效果。']
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n');write('VERIFIED.json',dict(passed=True,evaluation_count=len(raw)*len(conditions())*3,geometry_samples=geo_count,summary_sha256=sha(out/'summary.json'),manifest_sha256=sha(out/'evidence_manifest.json'),source_manifest_sha256=sha(R/'source-manifest.json')))
if __name__=='__main__':main()
