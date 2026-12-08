"""LM-O (BOP19) adapter that reproduces the DenseFusion LineMOD *test* branch of
pcpe_sensors_autonomous_20261025/code/datasets/linemod/dataset.py exactly
(same RNG call order, seeding by index, bbox border rules, 500-pixel choose,
PCPE noise branch with separate RandomState, unique-pixel handling, 500 model
points), but reads BOP LM-O files. The original project is imported read-only.
"""
import os, sys, json, random
from pathlib import Path
import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from PIL import Image

ORIG = Path('/home/wds/workspace/dfg_pose/pcpe_sensors_autonomous_20261025')
if str(ORIG/'code') not in sys.path: sys.path.insert(0, str(ORIG/'code'))
from datasets.linemod.dataset import get_bbox, ply_vtx  # noqa: E402  (read-only reuse)

OBJLIST = [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15]   # network 13-object indexing
DF_MODELS = ORIG/'code/datasets/linemod/Linemod_preprocessed/models'
LMO_ROOT = Path(__file__).resolve().parent.parent/'data/lmo'
_NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
_XMAP, _YMAP = np.indices((480, 640))


class NoiseCfg:
    """Same env-var semantics as PoseDataset.__init__ (mode != 'train')."""
    def __init__(self):
        self.pn_type = os.environ.get('PCPE_NOISE', 'none')
        self.pn_sigma = float(os.environ.get('PCPE_SIGMA', '0'))
        self.pn_mu = float(os.environ.get('PCPE_LN_MU', '0'))
        self.pn_s = float(os.environ.get('PCPE_LN_S', '0'))
        self.pn_clip = float(os.environ.get('PCPE_LN_CLIP', '0'))
        self.pn_drop = float(os.environ.get('PCPE_DROP', '0'))


def build_sample(index, img, depth, label, bbox_xywh, R, t_mm, obj, K, pt_mm, num, nc, depth_scale=1.0):
    """Line-by-line port of PoseDataset.__getitem__ for mode='test', add_noise=False,
    noise_trans=0, refine=False. `img` is a PIL image, depth/label numpy arrays.
    depth_scale converts raw depth units to mm (BOP: depth*depth_scale = mm)."""
    _s = int(os.environ.get('PCPE_EVAL_SEED', '901')) + 1000003 * int(index)
    np.random.seed(_s % (2**32)); random.seed(_s)
    fx, fy, cx, cy = K
    mask_depth = (depth != 0)
    mask_label = (label[..., 0] == 255) if label.ndim == 3 else (label == 255)
    if nc.pn_drop > 0:
        mask_depth = mask_depth & (np.random.rand(*mask_depth.shape) >= nc.pn_drop)
    mask = (mask_label & mask_depth).astype(np.uint8)
    img = np.array(img)[:, :, :3]
    img = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
    rmin, rmax, cmin, cmax = get_bbox(bbox_xywh)
    img_masked = img[:, rmin:rmax, cmin:cmax]
    target_r = np.resize(np.array(R), (3, 3)).astype(np.float32)
    target_t = np.array(t_mm).astype(np.float32)
    add_t = np.array([random.uniform(-0., 0.) for _ in range(3)], dtype=np.float32)  # RNG-order parity
    choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]
    if len(choose) == 0:
        raise RuntimeError('invalid frame: empty mask&depth inside crop')
    if len(choose) > num:
        choose = np.random.choice(choose, num, replace=False)
    else:
        choose = np.pad(choose, (0, num - len(choose)), mode='wrap')
    choose = np.array([choose])
    depth_masked = depth[rmin:rmax, cmin:cmax].flatten()[choose][0][:, np.newaxis].astype(np.float32)
    if depth_scale != 1.0:
        depth_masked = depth_masked * np.float32(depth_scale)
    xmap_masked = _XMAP[rmin:rmax, cmin:cmax].flatten()[choose][0][:, np.newaxis].astype(np.float32)
    ymap_masked = _YMAP[rmin:rmax, cmin:cmax].flatten()[choose][0][:, np.newaxis].astype(np.float32)
    _rng = np.random.RandomState((int(os.environ.get('PCPE_EVAL_SEED', '901')) + 1000003*index + 271828) % (2**32))
    _unique, _inverse = np.unique(choose[0], return_inverse=True)
    _once = os.environ.get('PCPE_UNIQUE_PIXEL', '1') == '1'
    _shape = (len(_unique), 1) if _once else depth_masked.shape
    _delta = np.zeros(_shape, np.float32)
    if nc.pn_type == 'gauss' and nc.pn_sigma > 0:
        _delta = _rng.normal(0., nc.pn_sigma, _shape).astype(np.float32)
    elif nc.pn_type == 'hetero':
        _sigma = np.exp(nc.pn_mu + nc.pn_s * _rng.randn(*_shape)).astype(np.float32)
        if nc.pn_clip > 0: _sigma = np.minimum(_sigma, nc.pn_clip)
        _delta = _sigma * _rng.randn(*_shape).astype(np.float32)
    depth_masked = depth_masked + (_delta[_inverse] if _once else _delta)
    if os.environ.get('PCPE_DEPTH_FLOOR', '0') == '1':
        depth_masked = np.maximum(depth_masked, 1.)
    cam_scale = 1.0
    pt2 = depth_masked / cam_scale
    pt0 = (ymap_masked - cx) * pt2 / fx
    pt1 = (xmap_masked - cy) * pt2 / fy
    cloud = np.concatenate((pt0, pt1, pt2), axis=1).astype(np.float32)
    cloud = cloud / 1000.0
    model_points = (pt_mm.astype(np.float32)) / 1000.0
    keep = min(500, len(model_points))
    if keep < len(model_points):
        drop = np.random.choice(len(model_points), len(model_points) - keep, replace=False)
        model_points = np.delete(model_points, drop, axis=0)
    target = np.dot(model_points, target_r.T) + (target_t / 1000.0)
    return (torch.from_numpy(cloud.astype(np.float32)),
            torch.LongTensor(choose.astype(np.int32)),
            _NORM(torch.from_numpy(img_masked.astype(np.float32))),
            torch.from_numpy(target.astype(np.float32)),
            torch.from_numpy(model_points.astype(np.float32)),
            torch.LongTensor([OBJLIST.index(obj)]))


class LMODataset(data.Dataset):
    """Instances = BOP19 test targets (test_targets_bop19.json) with visib_fract >= 0.1.
    bbox = BOP bbox_obj with LineMOD obj_bb convention (w+1, h+1); mask = mask_visib (GT);
    pose = scene_gt; K, depth_scale = scene_camera; model points = DenseFusion obj_XX.ply
    (verified vertex-identical to BOP lmo models)."""
    def __init__(self, root=LMO_ROOT, num=500, min_visib=0.1, scene=2):
        self.root = Path(root); self.num = num; self.nc = NoiseCfg()
        _seed = os.environ.get('PCPE_EVAL_SEED')
        if _seed is not None:
            np.random.seed(int(_seed)); random.seed(int(_seed))
        sd = self.root/f'test/{scene:06d}'
        sg = json.loads((sd/'scene_gt.json').read_text()); gi = json.loads((sd/'scene_gt_info.json').read_text())
        sc = json.loads((sd/'scene_camera.json').read_text())
        targets = json.loads((self.root/'test_targets_bop19.json').read_text())
        self.items = []; self.n_targets = len(targets); self.dropped_low_visib = []
        for tg in targets:
            assert tg['scene_id'] == scene
            im = str(tg['im_id']); cands = [j for j, a in enumerate(sg[im]) if a['obj_id'] == tg['obj_id']]
            assert len(cands) == tg['inst_count'] == 1, tg
            j = cands[0]; a = sg[im][j]; b = gi[im][j]; c = sc[im]
            if b['visib_fract'] < min_visib:
                self.dropped_low_visib.append((int(im), a['obj_id'], b['visib_fract'])); continue
            bb = b['bbox_obj']; Kc = c['cam_K']
            self.items.append(dict(im=int(im), gt_idx=j, obj=int(a['obj_id']), visib=float(b['visib_fract']),
                bbox=[bb[0], bb[1], bb[2] + 1, bb[3] + 1], R=a['cam_R_m2c'], t=a['cam_t_m2c'],
                K=(Kc[0], Kc[4], Kc[2], Kc[5]), depth_scale=float(c['depth_scale']),
                rgb=str(sd/f"rgb/{int(im):06d}.png"), depth=str(sd/f"depth/{int(im):06d}.png"),
                mask=str(sd/f"mask_visib/{int(im):06d}_{j:06d}.png")))
        self.pt = {o: ply_vtx(str(DF_MODELS/f'obj_{o:02d}.ply')) for o in sorted({x['obj'] for x in self.items})}
        # Validity pre-pass (deterministic, no RNG): empty mask&depth inside crop cannot be evaluated.
        self.valid = []
        for it in self.items:
            depth = np.array(Image.open(it['depth'])); label = np.array(Image.open(it['mask']))
            ml = (label[..., 0] == 255) if label.ndim == 3 else (label == 255)
            rmin, rmax, cmin, cmax = get_bbox(it['bbox'])
            self.valid.append(int(((ml & (depth != 0))[rmin:rmax, cmin:cmax]).sum()))
        self.length = len(self.items)

    def __len__(self): return self.length

    def __getitem__(self, index):
        it = self.items[index]
        img = Image.open(it['rgb']); depth = np.array(Image.open(it['depth'])); label = np.array(Image.open(it['mask']))
        return build_sample(index, img, depth, label, it['bbox'], it['R'], it['t'], it['obj'], it['K'],
                            self.pt[it['obj']], self.num, self.nc, it['depth_scale'])


class Subset(data.Dataset):
    """Evaluate only valid instances while keeping each instance's ORIGINAL index for seeding."""
    def __init__(self, d, idx): self.d, self.idx = d, list(idx)
    def __len__(self): return len(self.idx)
    def __getitem__(self, k): return self.d[self.idx[k]]
