import torch.utils.data as data
from PIL import Image
import os
import torch
import numpy as np
import torchvision.transforms as transforms
import random
import numpy.ma as ma
import yaml
import cv2


class PoseDataset(data.Dataset):
    def __init__(self, mode, num, add_noise, root, noise_trans, refine, test_stride: int = 1):
        # 物体清单（LineMOD子集）
        self.objlist = [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15]
        self.mode = mode

        self.list_rgb = []
        self.list_depth = []
        self.list_label = []
        self.list_obj = []
        self.list_rank = []
        self.meta = {}
        self.pt = {}
        self.root = root
        self.noise_trans = noise_trans   # 单位：米（cloud是米单位）
        self.refine = refine
        self.test_stride = max(1, int(test_stride))
        # [PCPE_SENSORS] test-time depth perturbation (env-controlled)
        self.pn_type = os.environ.get('PCPE_NOISE', 'none') if mode != 'train' else 'none'
        self.pn_sigma = float(os.environ.get('PCPE_SIGMA', '0'))
        self.pn_mu = float(os.environ.get('PCPE_LN_MU', '0'))
        self.pn_s = float(os.environ.get('PCPE_LN_S', '0'))
        self.pn_clip = float(os.environ.get('PCPE_LN_CLIP', '0'))  # mm; >0 truncates per-point sigma (supp. 2026-10-22)
        self.pn_drop = float(os.environ.get('PCPE_DROP', '0')) if mode != 'train' else 0.0
        _seed = os.environ.get('PCPE_EVAL_SEED')
        if _seed is not None and mode != 'train':
            np.random.seed(int(_seed)); random.seed(int(_seed))

        # ---------- 构建样本索引（修复 test 子集抽样的边界与偏置） ----------
        for item in self.objlist:
            split = 'train' if self.mode == 'train' else 'test'
            txt_path = f'{self.root}/data/{item:02d}/{split}.txt'
            if not os.path.exists(txt_path):
                # [REALWORLD_PATCH] skip objects not present in this sensor's dataset
                print(f"[dataset] skip obj {item:02d}: no {split}.txt")
                continue
            with open(txt_path, 'r') as f:
                line_id = 0
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if self.mode == 'test':
                        line_id += 1
                        # 仅抽取每10帧一条（按每个物体独立计数）
                        if line_id % self.test_stride != 0:
                            continue

                    self.list_rgb.append(f'{self.root}/data/{item:02d}/rgb/{line}.png')
                    self.list_depth.append(f'{self.root}/data/{item:02d}/depth/{line}.png')
                    if self.mode == 'eval':
                        self.list_label.append(f'{self.root}/segnet_results/{item:02d}_label/{line}_label.png')
                    else:
                        self.list_label.append(f'{self.root}/data/{item:02d}/mask/{line}.png')

                    self.list_obj.append(item)
                    self.list_rank.append(int(line))

            try:
                with open(f'{self.root}/data/{item:02d}/gt.yml', 'r') as meta_file:
                    self.meta[item] = yaml.safe_load(meta_file)
                self.pt[item] = ply_vtx(f'{self.root}/models/obj_{item:02d}.ply')
                print(f"Object {item} buffer loaded")
            except FileNotFoundError as e:
                print(f"[dataset] skip obj {item:02d}: {e}")
                # undo the list_* appends made for this obj
                removed = 0
                while self.list_obj and self.list_obj[-1] == item:
                    self.list_obj.pop(); self.list_rgb.pop(); self.list_depth.pop()
                    self.list_label.pop(); self.list_rank.pop()
                    removed += 1
                print(f"[dataset] rolled back {removed} entries for obj {item:02d}")

        self.length = len(self.list_rgb)

        # 相机内参 — [REALWORLD_PATCH] override via dataset_config.json if present
        import json as _json
        _cfg_path = f'{self.root}/dataset_config.json'
        if os.path.exists(_cfg_path):
            _cfg = _json.loads(open(_cfg_path).read())
            _K = _cfg.get('camera_K', None)
            if _K is not None:
                self.cam_fx = float(_K[0][0]); self.cam_fy = float(_K[1][1])
                self.cam_cx = float(_K[0][2]); self.cam_cy = float(_K[1][2])
                print(f"[dataset] intrinsics from {_cfg_path}: fx={self.cam_fx:.2f}")
            else:
                self.cam_cx = 325.26110; self.cam_cy = 242.04899
                self.cam_fx = 572.41140; self.cam_fy = 573.57043
        else:
            self.cam_cx = 325.26110
            self.cam_cy = 242.04899
            self.cam_fx = 572.41140
            self.cam_fy = 573.57043

        # 更高效的像素坐标网格（与原始语义一致：xmap=行索引(v)，ymap=列索引(u)）
        self.xmap, self.ymap = np.indices((480, 640))

        # 训练相关
        self.num = num
        self.add_noise = add_noise
        self.trancolor = transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])

        # 模型点采样规模（refine阶段可用更大点数）
        self.num_pt_mesh_large = 500
        self.num_pt_mesh_small = 500

        # 对称物体：使用“索引”而非“ID”
        self.symmetry_obj_ids = [10, 11]
        self.symmetry_obj_idx = [self.objlist.index(i) for i in self.symmetry_obj_ids if i in self.objlist]

        # 可选：对称等价旋转增强概率（0 代表关闭）
        self.sym_aug_prob = 0.0  # 如需开启，可设为 0.2

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.mode != 'train':
            _s = int(os.environ.get('PCPE_EVAL_SEED', '901')) + 1000003 * int(index)
            np.random.seed(_s % (2**32)); random.seed(_s)
        # 为了避免“空mask样本”污染梯度，这里做有限次重取
        for _ in range(10):
            img = Image.open(self.list_rgb[index])
            depth = np.array(Image.open(self.list_depth[index]))
            label = np.array(Image.open(self.list_label[index]))
            obj = self.list_obj[index]
            rank = self.list_rank[index]

            # gt.yml 里 obj==2 可能多目标，其他为 [0]
            if obj == 2:
                meta = None
                for rec in self.meta[obj][rank]:
                    if rec['obj_id'] == 2:
                        meta = rec
                        break
                if meta is None:
                    # 没找到就随机换一条
                    raise RuntimeError('invalid frame: silent resampling prohibited')
                    continue
            else:
                meta = self.meta[obj][rank][0]

            # 深度/标签生成mask（兼容单通道与三通道）
            mask_depth = (depth != 0)
            if self.mode == 'eval':
                if label.ndim == 3:
                    mask_label = (label[..., 0] == 255)
                else:
                    mask_label = (label == 255)
            else:
                if label.ndim == 3:
                    mask_label = (label[..., 0] == 255)
                else:
                    mask_label = (label == 255)

            if self.pn_drop > 0:
                # [PCPE_SENSORS] invalidate a random fraction of valid depth pixels (sensor dropout)
                mask_depth = mask_depth & (np.random.rand(*mask_depth.shape) >= self.pn_drop)
            mask = (mask_label & mask_depth).astype(np.uint8)

            # 颜色增强
            if self.add_noise:
                img = self.trancolor(img)

            # 归一化：确保在 [0,1] 再做 Normalize
            img = np.array(img)[:, :, :3]
            img = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0

            # 取bbox（eval 用分割盒，否则用GT盒）
            if self.mode == 'eval':
                rmin, rmax, cmin, cmax = get_bbox(mask_to_bbox(mask_label.astype(np.uint8)))
            else:
                rmin, rmax, cmin, cmax = get_bbox(meta['obj_bb'])

            img_masked = img[:, rmin:rmax, cmin:cmax]

            # 读取姿态（相机坐标系）
            target_r = np.resize(np.array(meta['cam_R_m2c']), (3, 3)).astype(np.float32)
            target_t = np.array(meta['cam_t_m2c']).astype(np.float32)  # 毫米 or 米？下方按米处理
            add_t = np.array([random.uniform(-self.noise_trans, self.noise_trans) for _ in range(3)],
                             dtype=np.float32)  # noise_trans单位=米

            # 点选择
            choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]
            if len(choose) == 0:
                # 换一条样本继续尝试
                raise RuntimeError('invalid frame: silent resampling prohibited')
                continue

            if len(choose) > self.num:
                choose = np.random.choice(choose, self.num, replace=False)
            else:
                # 不足则wrap到指定数量
                choose = np.pad(choose, (0, self.num - len(choose)), mode='wrap')
            choose = np.array([choose])

            # 反投影到点云（米）
            depth_masked = depth[rmin:rmax, cmin:cmax].flatten()[choose][0][:, np.newaxis].astype(np.float32)
            xmap_masked = self.xmap[rmin:rmax, cmin:cmax].flatten()[choose][0][:, np.newaxis].astype(np.float32)
            ymap_masked = self.ymap[rmin:rmax, cmin:cmax].flatten()[choose][0][:, np.newaxis].astype(np.float32)

            # Independent RNG: identical point/mesh samples across noise conditions.
            _rng = np.random.RandomState((int(os.environ.get('PCPE_EVAL_SEED', '901')) + 1000003*index + 271828) % (2**32))
            _unique, _inverse = np.unique(choose[0], return_inverse=True)
            _once = os.environ.get('PCPE_UNIQUE_PIXEL', '1') == '1'
            _shape = (len(_unique), 1) if _once else depth_masked.shape
            _delta = np.zeros(_shape, np.float32)
            if self.pn_type == 'gauss' and self.pn_sigma > 0:
                _delta = _rng.normal(0., self.pn_sigma, _shape).astype(np.float32)
            elif self.pn_type == 'hetero':
                _sigma = np.exp(self.pn_mu + self.pn_s * _rng.randn(*_shape)).astype(np.float32)
                if self.pn_clip > 0: _sigma = np.minimum(_sigma, self.pn_clip)
                _delta = _sigma * _rng.randn(*_shape).astype(np.float32)
            depth_masked = depth_masked + (_delta[_inverse] if _once else _delta)
            if os.environ.get('PCPE_DEPTH_FLOOR', '0') == '1':
                depth_masked = np.maximum(depth_masked, 1.)
            cam_scale = 1.0
            pt2 = depth_masked / cam_scale
            pt0 = (ymap_masked - self.cam_cx) * pt2 / self.cam_fx
            pt1 = (xmap_masked - self.cam_cy) * pt2 / self.cam_fy
            cloud = np.concatenate((pt0, pt1, pt2), axis=1).astype(np.float32)
            cloud = cloud / 1000.0  # 米

            if self.add_noise and self.noise_trans > 0:
                cloud = cloud + add_t  # add_t 是米

            # 模型点（米） + 采样（refine用大点数）
            model_points = (self.pt[obj].astype(np.float32)) / 1000.0
            n_mesh = self.get_num_points_mesh()
            keep = min(n_mesh, len(model_points))
            if keep < len(model_points):
                drop = np.random.choice(len(model_points), len(model_points) - keep, replace=False)
                model_points = np.delete(model_points, drop, axis=0)

            # （可选）对称等价旋转增强：仅在训练时、对称物体上启用
            if (self.mode == 'train' and self.sym_aug_prob > 0.0 and
                    self.objlist.index(obj) in self.symmetry_obj_idx and
                    random.random() < self.sym_aug_prob):
                # 例：绕Z轴180°；若坐标系不同请按实际对称轴调整
                R_sym = np.array([[-1, 0, 0],
                                  [ 0,-1, 0],
                                  [ 0, 0, 1]], dtype=np.float32)
                target_r = target_r @ R_sym

            # 目标点（米）
            target = np.dot(model_points, target_r.T)
            if self.add_noise and self.noise_trans > 0:
                target = target + (target_t / 1000.0 + add_t)
            else:
                target = target + (target_t / 1000.0)

            # 打包输出
            return (
                torch.from_numpy(cloud.astype(np.float32)),
                torch.LongTensor(choose.astype(np.int32)),
                self.norm(torch.from_numpy(img_masked.astype(np.float32))),
                torch.from_numpy(target.astype(np.float32)),
                torch.from_numpy(model_points.astype(np.float32)),
                torch.LongTensor([self.objlist.index(obj)])  # 注意：这里返回的是“索引”
            )

        # 若连续多次重取仍为空，抛出异常以便上层处理
        raise RuntimeError("Failed to fetch a valid sample after several retries.")

    def get_sym_list(self):
        # 返回 objlist 的“索引列表”，以便 Loss 用于 ADD-S
        return self.symmetry_obj_idx

    def get_num_points_mesh(self):
        return self.num_pt_mesh_large if self.refine else self.num_pt_mesh_small


# -------------------- 工具函数 --------------------

border_list = [-1, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600, 640, 680]
img_width = 480
img_length = 640


def mask_to_bbox(mask):
    """mask: uint8, True/1 代表目标区域"""
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    x = y = w = h = 0
    for contour in contours:
        tmp_x, tmp_y, tmp_w, tmp_h = cv2.boundingRect(contour)
        if tmp_w * tmp_h > w * h:
            x, y, w, h = tmp_x, tmp_y, tmp_w, tmp_h
    return [x, y, w, h]


def get_bbox(bbox):
    bbx = [bbox[1], bbox[1] + bbox[3], bbox[0], bbox[0] + bbox[2]]
    if bbx[0] < 0:
        bbx[0] = 0
    if bbx[1] >= 480:
        bbx[1] = 479
    if bbx[2] < 0:
        bbx[2] = 0
    if bbx[3] >= 640:
        bbx[3] = 639
    rmin, rmax, cmin, cmax = bbx[0], bbx[1], bbx[2], bbx[3]
    r_b = rmax - rmin
    for tt in range(len(border_list)):
        if r_b > border_list[tt] and r_b < border_list[tt + 1]:
            r_b = border_list[tt + 1]
            break
    c_b = cmax - cmin
    for tt in range(len(border_list)):
        if c_b > border_list[tt] and c_b < border_list[tt + 1]:
            c_b = border_list[tt + 1]
            break
    center = [int((rmin + rmax) / 2), int((cmin + cmax) / 2)]
    rmin = center[0] - int(r_b / 2)
    rmax = center[0] + int(r_b / 2)
    cmin = center[1] - int(c_b / 2)
    cmax = center[1] + int(c_b / 2)
    if rmin < 0:
        delt = -rmin
        rmin = 0
        rmax += delt
    if cmin < 0:
        delt = -cmin
        cmin = 0
        cmax += delt
    if rmax > 480:
        delt = rmax - 480
        rmax = 480
        rmin -= delt
    if cmax > 640:
        delt = cmax - 640
        cmax = 640
        cmin -= delt
    return rmin, rmax, cmin, cmax


def ply_vtx(path):
    with open(path, 'r') as f:
        assert f.readline().strip() == "ply"
        f.readline()
        f.readline()
        N = int(f.readline().split()[-1])
        while f.readline().strip() != "end_header":
            continue
        pts = []
        for _ in range(N):
            pts.append(np.float32(f.readline().split()[:3]))
    return np.array(pts)