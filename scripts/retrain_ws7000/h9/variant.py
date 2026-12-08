"""Apply an H7 PCPE variant before core.model() is used. Import this before running train.py/evaluate.py via runpy."""
import os,sys,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'code'));sys.path.insert(0,str(ROOT/'scripts'))
import torch
import lib.fusion.gcte_lite as G
import core
V=os.environ['H7_VARIANT']
assert V in ('on','off','rr','lb','co'),V
if V=='rr':
  def norm(pts,eps=1e-6):
    c=pts.mean(dim=1,keepdim=True);pc=pts-c;n=pc.norm(dim=-1)
    return pc/(3.0*n.median(dim=1,keepdim=True).values.unsqueeze(-1)+eps)
  G.normalize_points_unit_sphere=norm
_orig=core.model
def model(on):
  if V in ('lb','co'):
    K=2 if V=='lb' else 0
    import lib.network as N
    m=N.PoseNet(num_points=500,num_obj=13,use_gcte=True,use_pcpe=True,pcpe_scale=1.,gamma_mode='fixed',gamma_value=.2,branch_mode='mixed',gcte_pcpe_fourier_dim=K)
    m._embed_proj=torch.nn.Linear(32,32,bias=False);m=m.cuda()
    assert m.gcte.pcpe.fourier_dim==K and m.gcte.pcpe.proj.in_features==(3+6*K)
    return m
  return _orig(1 if V in ('on','rr') else 0)
core.model=model
