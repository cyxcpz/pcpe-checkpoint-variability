"""Equivalence test: feed LineMOD test frames through lmo_dataset.build_sample and compare
bit-exactly with the original PoseDataset('test') item (core.dataset('test')), under clean and gauss noise."""
import os, sys, json
from pathlib import Path
import numpy as np, yaml
from PIL import Image
W = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(W/'scripts'))
os.environ.setdefault('PCPE_EVAL_SEED', '901')
import lmo_dataset as L
sys.path.insert(0, str(L.ORIG/'scripts'))
res = {}
for cond, env in [('clean', {}), ('gauss35.86', {'PCPE_NOISE': 'gauss', 'PCPE_SIGMA': '35.86133333333333'})]:
    for k in ('PCPE_NOISE', 'PCPE_SIGMA'): os.environ.pop(k, None)
    os.environ.update(env)
    import importlib, core; importlib.reload(core)
    d = core.dataset('test'); nc = L.NoiseCfg()
    rng = np.random.RandomState(0); idxs = sorted(set([0, 1, len(d)-1] + list(rng.choice(len(d), 40, replace=False))))
    bad = []
    for i in idxs:
        ref = d[int(i)]
        obj = d.list_obj[i]; rank = d.list_rank[i]
        meta = [r for r in d.meta[obj][rank] if r['obj_id'] == obj][0] if obj == 2 else d.meta[obj][rank][0]
        mine = L.build_sample(int(i), Image.open(d.list_rgb[i]), np.array(Image.open(d.list_depth[i])),
                              np.array(Image.open(d.list_label[i])), meta['obj_bb'], meta['cam_R_m2c'], meta['cam_t_m2c'],
                              obj, (d.cam_fx, d.cam_fy, d.cam_cx, d.cam_cy), d.pt[obj], 500, nc)
        for a, b, name in zip(ref, mine, ('cloud', 'choose', 'img', 'target', 'mesh', 'idx')):
            if a.shape != b.shape or not bool((a == b).all()): bad.append((int(i), name))
    res[cond] = dict(n_checked=len(idxs), mismatches=bad)
print(json.dumps(res)); (W/'results/equivalence_test.json').write_text(json.dumps(res, indent=1))
