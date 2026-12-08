from pathlib import Path
import hashlib
P=Path.home()/'pcpe_h10_h11_20261125';S=P/'scripts'
s=(S/'train.py').read_text()
s=s.replace("identity=dict(run=", "identity=dict(protocol_sha256=sha(ROOT/'PROTOCOL.txt'),run=")
(S/'train.py').write_text(s)
h=s
h=h.replace("seed_all(a.seed);m=model(a.on);opt=", """seed_all(a.seed);m=model(a.on)
source=Path(os.environ['H11_SOURCE']);m.load_state_dict(torch.load(source,map_location='cpu',weights_only=False),strict=True)
HEAD=('conv1_c.','conv2_c.','conv3_c.','conv4_c.')
for param in m.parameters():param.requires_grad_(False)
seed_all(a.seed)
for name in ('conv1_c','conv2_c','conv3_c','conv4_c'):
 layer=getattr(m,name);layer.reset_parameters()
 for param in layer.parameters():param.requires_grad_(True)
def frozen_hash():
 digest=hashlib.sha256()
 for name,t in m.state_dict().items():
  if not name.startswith(HEAD):digest.update(name.encode());digest.update(t.detach().cpu().contiguous().numpy().tobytes())
 return digest.hexdigest()
frozen_before=frozen_hash();head_before=m.conv4_c.weight.detach().clone()
identity.update(confidence_weight=float(os.environ['H11_WEIGHT']),source_sha256=sha(source),frozen_sha256=frozen_before)
opt=""")
h=h.replace('torch.optim.Adam(m.parameters(),lr=1e-4)','torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-4)')
h=h.replace('sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=1e-5)','sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda epoch:1.0)')
h=h.replace('m.train();opt.zero_grad()','m.eval();opt.zero_grad()')
h=h.replace('points,.015,False)',"points,float(os.environ['H11_WEIGHT']),False)")
h=h.replace("assert float((m._embed_proj.weight-initial).abs().max())>0 or start==a.epochs", "assert frozen_hash()==frozen_before, 'hypothesis generator mutated'\nassert float((m.conv4_c.weight-head_before).abs().max())>0 or start==a.epochs, 'confidence head did not train'")
h+='''\n# H11 fixed final-epoch selection overrides validation-selected intermediate best.
if not a.smoke:
 import shutil
 shutil.copy2(out/'final.pth',out/'best.pth')
 dump(out/'best.json',dict(epoch=a.epochs-1,selection='fixed final H11 epoch, not validation/test selected',checkpoint_sha256=sha(out/'best.pth')))
 done=json.loads((out/'TRAIN_DONE.json').read_text());done.update(best_sha256=sha(out/'best.pth'),frozen_parameters_unchanged=True,identity=identity);dump(out/'TRAIN_DONE.json',done)
'''
(S/'train_head.py').write_text(h)
# Native FP32 confidence output and modern explicit torch.load compatibility.
f=S/'mech_eval_h8.py';q=f.read_text().replace('np.float16','np.float32').replace("torch.load(ck,map_location='cpu')","torch.load(ck,map_location='cpu',weights_only=False)");f.write_text(q)
