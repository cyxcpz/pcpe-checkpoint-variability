import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"code"))
from core import *
from lib.loss import Loss
for on in (0,1):
 seed_all(1);m=model(on);m.train();opt=torch.optim.Adam(m.parameters(),lr=1e-4)
 d=dataset("train");L=torch.utils.data.DataLoader(d,batch_size=1,shuffle=True,num_workers=2,pin_memory=True);crit=Loss(d.get_num_points_mesh(),d.get_sym_list())
 torch.cuda.reset_peak_memory_stats();n=0;t0=None
 for data in L:
  points,choose,img,target,mesh,idx=[x.cuda() for x in data]
  pr,pt,pc,_=m(img,points,choose,idx);loss,dis,_,_=crit(pr,pt,pc,target,mesh,idx,points,.015,False);(loss/4).backward();n+=1
  if n%4==0:opt.step();opt.zero_grad()
  if n==20:torch.cuda.synchronize();t0=time.time()
  if n==220:break
 torch.cuda.synchronize();dt=(time.time()-t0)/200
 print(json.dumps(dict(on=on,s_per_step=dt,epoch_s_est=dt*len(d)*2,peak_gb=torch.cuda.max_memory_allocated()/1e9)))
