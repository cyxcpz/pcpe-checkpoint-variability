"""Frame/unit alignment check: DenseFusion Linemod_preprocessed models vs BOP LM-O models,
plus direct GT-pose comparison on shared LineMOD seq-02 frames (Linemod_preprocessed data/02/gt.yml)."""
import sys, json
from pathlib import Path
import numpy as np, yaml
from scipy.spatial import cKDTree
ORIG = Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
sys.path.insert(0, str(ORIG/'code'))
from datasets.linemod.dataset import ply_vtx
W = Path(__file__).resolve().parent.parent
LMO = W/'data/lmo'; DF = ORIG/'code/datasets/linemod/Linemod_preprocessed'
OBJS = [1,5,6,8,9,10,11,12]

def bop_ply(p):
    with open(p) as f:
        assert f.readline().strip()=='ply'
        n=None
        while True:
            l=f.readline().strip()
            if l.startswith('element vertex'): n=int(l.split()[-1])
            if l=='end_header': break
        return np.array([np.float64(f.readline().split()[:3]) for _ in range(n)])

def icp(src, dst, it=50):
    R=np.eye(3); t=np.zeros(3); tree=cKDTree(dst)
    for _ in range(it):
        s=src@R.T+t; d,i=tree.query(s); m=dst[i]
        mu_s=s.mean(0); mu_m=m.mean(0); H=(s-mu_s).T@(m-mu_m); U,S,Vt=np.linalg.svd(H)
        Ri=Vt.T@np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))])@U.T; ti=mu_m-Ri@mu_s
        R=Ri@R; t=Ri@t+ti
    return R,t

out={'units':'mm (both model sets; DenseFusion divides by 1000 at load time)','objects':{}}
info_df=yaml.safe_load((DF/'models/models_info.yml').read_text()); info_bop=json.loads((LMO/'models/models_info.json').read_text())
for o in OBJS:
    a=ply_vtx(str(DF/f'models/obj_{o:02d}.ply')).astype(np.float64); b=bop_ply(LMO/f'models/obj_{o:06d}.ply')
    da,_=cKDTree(b).query(a); db,_=cKDTree(a).query(b)
    same_n=len(a)==len(b); maxdiff=float(np.abs(a-b).max()) if same_n else None
    R,t=icp(a,b); dr,_=cKDTree(b).query(a@R.T+t)
    out['objects'][o]=dict(n_df=len(a),n_bop=len(b),vertexwise_max_abs_mm=maxdiff,
        centroid_offset_mm=float(np.linalg.norm(a.mean(0)-b.mean(0))),
        chamfer_sym_mm=float((da.mean()+db.mean())/2),chamfer_max_mm=float(max(da.max(),db.max())),
        icp_rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))),icp_t_mm=float(np.linalg.norm(t)),
        diameter_df=float(info_df[o]['diameter']),diameter_bop=float(info_bop[str(o)]['diameter']))
# Direct GT comparison on shared frames (LM-O scene 2 == LineMOD seq 02)
gt02=yaml.safe_load((DF/'data/02/gt.yml').read_text())
sg=json.loads((LMO/'test/000002/scene_gt.json').read_text())
cmp={o:[] for o in OBJS}
for im,anns in sg.items():
    rank=int(im)
    if rank not in gt02: continue
    for an in anns:
        o=an['obj_id']; recs=[r for r in gt02[rank] if r['obj_id']==o]
        if not recs: continue
        r=recs[0]; Rb=np.array(an['cam_R_m2c']).reshape(3,3); tb=np.array(an['cam_t_m2c'])
        Rd=np.array(r['cam_R_m2c']).reshape(3,3); td=np.array(r['cam_t_m2c'])
        pts=ply_vtx(str(DF/f'models/obj_{o:02d}.ply')).astype(np.float64)
        add=np.linalg.norm((pts@Rb.T+tb)-(pts@Rd.T+td),axis=1).mean()
        cmp[o].append(add)
out['gt_pose_comparison_shared_frames']={o:dict(n=len(v),add_mean_mm=float(np.mean(v)) if v else None,add_max_mm=float(np.max(v)) if v else None) for o,v in cmp.items()}
# image overlap with LineMOD seq-02 train/test lists and project split
tr=set(int(x) for x in (DF/'data/02/train.txt').read_text().split()); te=set(int(x) for x in (DF/'data/02/test.txt').read_text().split())
ims=set(int(k) for k in sg)
out['image_overlap_seq02']=dict(lmo_images=len(ims),in_linemod_train_txt=len(ims&tr),in_linemod_test_txt=len(ims&te))
try:
    spec=json.loads((ORIG/'split.json').read_text())
    out['image_overlap_seq02']['in_project_train_split_obj2']=len([1 for o,f in spec['train'] if o==2 and f in ims])
except Exception as e: out['image_overlap_seq02']['split_err']=repr(e)
print(json.dumps(out,indent=1)); (W/'results/frame_check.json').write_text(json.dumps(out,indent=1))
