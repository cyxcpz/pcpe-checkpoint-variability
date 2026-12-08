"""R8 (2026-11-30): official DenseFusion LineMOD estimator (no refiner), full LineMOD test split (13,407 frames),
ground-truth masks and GT boxes (official 'test' mode with the every-10th-frame subsampling removed). Forward inference only.
Checkpoints: j96w/DenseFusion trained_checkpoints/linemod (sha256 verified against official_provenance.json, obtained 2026-10-27)."""
import sys,json,time,random,hashlib,importlib.util,argparse
from pathlib import Path
import numpy as np,torch
P0=Path('/home/wds/workspace/dfg_pose/confidence_tie_p0_20261027');OFF=P0/'official'
sys.path.insert(0,str(OFF))
from lib.network import PoseNet
R=Path(__file__).resolve().parent.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--ckpt',required=True);ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
body=(OFF/'datasets/linemod/dataset.py').read_text()
assert body.count('yaml.load(meta_file)')==1 and body.count("if self.mode == 'test' and item_count % 10 != 0:")==1
body=body.replace('yaml.load(meta_file)','yaml.safe_load(meta_file)').replace("if self.mode == 'test' and item_count % 10 != 0:","if False:")
ad=R/'scripts/official_dataset_gtmask_full.py';ad.write_text(body)
spec=importlib.util.spec_from_file_location('odf',ad);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
ds=mod.PoseDataset('test',500,False,'/home/wds/workspace/dfg_pose/Linemod_preprocessed',0.,False)
N=len(ds) if not a.limit else a.limit;print('frames',len(ds),flush=True)
prov={c['file']:c['sha256'] for c in json.loads((P0/'official_provenance.json').read_text())['checkpoints']}
ck=P0/a.ckpt;assert sha(ck)==prov[a.ckpt]
m=PoseNet(num_points=500,num_obj=13).cuda();m.load_state_dict(torch.load(ck,map_location='cpu'),strict=True);m.eval()
buf=[];m.conv4_c.register_forward_hook(lambda mod_,i,o:buf.append(o.detach()))
info=__import__('yaml').safe_load(open('/home/wds/workspace/dfg_pose/Linemod_preprocessed/models/models_info.yml'))
conf=np.zeros((N,500),np.float32);logit=np.zeros((N,500),np.float32);perr=np.zeros((N,500),np.float32);obj=np.zeros(N,np.int16);frame=np.zeros(N,np.int32);thr=np.zeros(N)
t0=time.time()
def quat2mat(q):
 q=q/q.norm(dim=-1,keepdim=True);w,x,y,z=q.unbind(-1)
 return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(-1,3,3)
with torch.no_grad():
 for i in range(N):
  s=271130+i;random.seed(s);np.random.seed(s);torch.manual_seed(s)
  pt,ch,img,ta,me,idx=ds[i];assert pt.ndim==2
  buf.clear();pr,dt,pc,_=m(img.unsqueeze(0).cuda(),pt.unsqueeze(0).cuda(),ch.unsqueeze(0).cuda(),idx.unsqueeze(0).cuda())
  lg=buf[0][0,int(idx),:];c=pc.reshape(-1);assert torch.equal(torch.sigmoid(lg),c)
  Rm=quat2mat(pr[0].double());t=dt[0].double()+pt.cuda().double()
  pred=me.cuda().double()[None]@Rm.transpose(1,2)+t[:,None,:];tg=ta.cuda().double()
  o=ds.list_obj[i]
  if o in (10,11):e=torch.cdist(pred,tg[None].expand(500,-1,-1)).min(2).values.mean(1)
  else:e=(pred-tg[None]).norm(dim=-1).mean(1)
  conf[i]=c.cpu().numpy();logit[i]=lg.cpu().numpy();perr[i]=e.cpu().numpy();obj[i]=o;frame[i]=ds.list_rank[i];thr[i]=info[o]['diameter']/10000
  if i%1000==0:print(i,N,round(time.time()-t0),flush=True)
out=R/'official';out.mkdir(exist_ok=True);tag=a.ckpt.split('_0.')[0]+('_smoke' if a.limit else '')
np.savez_compressed(out/f'{tag}.npz',conf=conf,logit=logit,perr=perr,obj=obj,frame=frame,thr=thr)
# summary
mx=conf.max(1);ties=(conf==mx[:,None]).sum(1);sel=conf.argmax(1);rows=np.arange(N)
succ=perr<thr[:,None]
rand_tie=np.array([succ[i][conf[i]==mx[i]].mean() for i in range(N)])
lsel=logit.argmax(1)
S=dict(checkpoint=a.ckpt,sha256=prov[a.ckpt],frames=int(N),
 share_conf_exact_1=float((conf==1.0).mean()*100),share_conf_ge_099=float((conf>=0.99).mean()*100),
 frames_any_exact_1=float((conf==1.0).any(1).mean()*100),frames_max_tied=float((ties>=2).mean()*100),median_tie_count=float(np.median(ties)),
 median_tie_count_tied_frames=float(np.median(ties[ties>=2])) if (ties>=2).any() else 0,
 frames_all500_tied=float((ties==500).mean()*100),median_max_conf=float(np.median(mx)),median_conf=float(np.median(conf)),
 success_selected=float(succ[rows,sel].mean()*100),success_logit_argmax=float(succ[rows,lsel].mean()*100),success_random_tie=float(rand_tie.mean()*100),
 success_random_point=float(succ.mean()*100),success_oracle=float(succ.any(1).mean()*100),
 mean_sel_err_mm=float(perr[rows,sel].mean()*1000),median_hyp_iqr_mm=float(np.median(np.subtract(*np.percentile(perr,[75,25],axis=1)))*1000),
 per_object={int(o):dict(n=int((obj==o).sum()),success=float(succ[rows,sel][obj==o].mean()*100),frames_max_tied=float((ties[obj==o]>=2).mean()*100),share_exact1=float((conf[obj==o]==1).mean()*100)) for o in np.unique(obj)},
 torch=torch.__version__,gpu=torch.cuda.get_device_name(0),elapsed_s=time.time()-t0,
 protocol='official test mode with GT masks and GT obj_bb, all test.txt frames (stride removed), 500 points, per-frame seed 271130+index; estimator only, no refiner; FP32 native')
(out/f'{tag}_summary.json').write_text(json.dumps(S,indent=1));print(json.dumps({k:v for k,v in S.items() if k!='per_object'},indent=1))
