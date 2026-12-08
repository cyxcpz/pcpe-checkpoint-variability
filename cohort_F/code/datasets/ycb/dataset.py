import os
import copy
import random
import time
import argparse

import numpy as np
import numpy.ma as ma
from PIL import Image
import scipy.io as scio
import scipy.misc

import torch
import torch.utils.data as data
import torchvision.transforms as transforms

from lib.transformations import (
    quaternion_from_euler,
    euler_matrix,
    random_quaternion,
    quaternion_matrix,
)

# ---------------------- 全局参数 ---------------------- #

border_list = [
    -1, 40, 80, 120, 160, 200, 240, 280,
    320, 360, 400, 440, 480, 520, 560,
    600, 640, 680,
]
img_width = 480
img_length = 640


def get_bbox(label):
    rows = np.any(label, axis=1)
    cols = np.any(label, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    rmax += 1
    cmax += 1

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
    if rmax > img_width:
        delt = rmax - img_width
        rmax = img_width
        rmin -= delt
    if cmax > img_length:
        delt = cmax - img_length
        cmax = img_length
        cmin -= delt

    return rmin, rmax, cmin, cmax


# ---------------------- 数据集类 ---------------------- #


class PoseDataset(data.Dataset):
    def __init__(self, mode, num_pt, add_noise, root, noise_trans, refine):
        if mode == "train":
            self.path = "datasets/ycb/dataset_config/train_data_list.txt"
        elif mode == "test":
            self.path = "datasets/ycb/dataset_config/test_data_list.txt"
        else:
            raise ValueError("mode must be 'train' or 'test'")

        self.num_pt = num_pt
        self.root = root
        self.add_noise = add_noise
        self.noise_trans = noise_trans

        # 读清洗好的列表，不再在这里做 exists 检查
        self.list = []
        self.real = []
        self.syn = []
        with open(self.path, "r") as input_file:
            for line in input_file:
                input_line = line.strip()
                if not input_line:
                    continue
                if input_line[:5] == "data/":
                    self.real.append(input_line)
                else:
                    self.syn.append(input_line)
                self.list.append(input_line)

        self.length = len(self.list)
        self.len_real = len(self.real)
        self.len_syn = len(self.syn)

        # 读取模型点云
        class_file = open("datasets/ycb/dataset_config/classes.txt")
        class_id = 1
        self.cld = {}
        while True:
            class_input = class_file.readline()
            if not class_input:
                break
            class_name = class_input.strip()
            if not class_name:
                continue

            model_path = "{0}/models/{1}/points.xyz".format(self.root, class_name)
            with open(model_path, "r") as f:
                pts = []
                while True:
                    l = f.readline()
                    if not l:
                        break
                    xs = l.strip().split(" ")
                    if len(xs) < 3:
                        continue
                    pts.append([float(xs[0]), float(xs[1]), float(xs[2])])
                self.cld[class_id] = np.array(pts, dtype=np.float32)

            class_id += 1
        class_file.close()

        # 相机参数
        self.cam_cx_1 = 312.9869
        self.cam_cy_1 = 241.3109
        self.cam_fx_1 = 1066.778
        self.cam_fy_1 = 1067.487

        self.cam_cx_2 = 323.7872
        self.cam_cy_2 = 279.6921
        self.cam_fx_2 = 1077.836
        self.cam_fy_2 = 1078.189

        # 像素坐标网格
        self.xmap = np.array([[j for i in range(640)] for j in range(480)])
        self.ymap = np.array([[i for i in range(640)] for j in range(480)])

        # 图像增强等
        self.trancolor = transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
        self.noise_img_loc = 0.0
        self.noise_img_scale = 7.0
        self.minimum_num_pt = 50
        self.norm = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        self.symmetry_obj_idx = [12, 15, 18, 19, 20]
        self.num_pt_mesh_small = 500
        self.num_pt_mesh_large = 2600
        self.refine = refine
        self.front_num = 2

        print(len(self.list))

    # ------- 辅助函数：按多种后缀查找文件路径 ------- #

    def _find_path(self, base_rel, suffixes):
        """
        base_rel: 例如 'data_syn/000123' 或 'data/0000/000001'
        suffixes: ['-color.png', '-color.jpg', ...]
        返回存在的第一个路径，否则抛 FileNotFoundError
        """
        for suf in suffixes:
            p = os.path.join(self.root, base_rel + suf)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(
            "Cannot find file for base '{}' with suffixes {}".format(
                base_rel, suffixes
            )
        )

    def _open_color_image(self, base_rel):
        """
        颜色图：兼容 png / PNG / jpg / JPG
        """
        path = self._find_path(
            base_rel, ["-color.png", "-color.PNG", "-color.jpg", "-color.JPG"]
        )
        return Image.open(path).convert("RGB")

    def _open_depth_image(self, base_rel):
        """
        深度图：兼容 -depth.png / -depth.PNG
        """
        path = self._find_path(base_rel, ["-depth.png", "-depth.PNG"])
        return Image.open(path)

    def _open_label_image(self, base_rel):
        """
        标签图：兼容 -label.png / -label.PNG
        """
        path = self._find_path(base_rel, ["-label.png", "-label.PNG"])
        return Image.open(path)

    def _load_meta(self, base_rel):
        """
        meta：兼容 -meta.mat / -meta.MAT
        """
        path = self._find_path(base_rel, ["-meta.mat", "-meta.MAT"])
        return scio.loadmat(path)

    # ---------------------- 取样本 ---------------------- #

    def __getitem__(self, index):
        """
        为了防止单个样本的 meta.mat 损坏导致整个训练崩掉：
        这里加了一层最多 5 次的重试机制：
        - 如果遇到 zlib.error / loadmat 失败，就换一条样本再试；
        - 5 次都失败才真正抛异常。
        """
        max_sample_retry = 5
        tried = 0

        while True:
            base = self.list[index]

            try:
                # ---------- 颜色 / 深度 / 标签 / meta 读取 ----------
                img = self._open_color_image(base)
                depth = np.array(self._open_depth_image(base))
                label = np.array(self._open_label_image(base))
                meta = self._load_meta(base)   # 这里内部会调用 scio.loadmat
                # --------------------------------------------------
            except Exception as e:
                print(f"[WARN] failed to load sample '{base}' (index {index}): {e}")
                tried += 1
                if tried >= max_sample_retry:
                    # 连续多次失败，说明数据严重有问题，直接抛错
                    raise RuntimeError(
                        f"Too many failed samples in __getitem__, last one: {base}"
                    ) from e
                # 换一条样本重试
                index = random.randint(0, self.length - 1)
                continue  # 重新 while

            # 能执行到这里，说明这一条样本四个文件都读成功了，后面逻辑和原来一模一样
            # ----------------- 相机内参选择 -----------------
            if base[:8] != "data_syn" and int(base[5:9]) >= 60:
                cam_cx = self.cam_cx_2
                cam_cy = self.cam_cy_2
                cam_fx = self.cam_fx_2
                cam_fy = self.cam_fy_2
            else:
                cam_cx = self.cam_cx_1
                cam_cy = self.cam_cy_1
                cam_fx = self.cam_fx_1
                cam_fy = self.cam_fy_1

            mask_back = ma.getmaskarray(ma.masked_equal(label, 0))

            # 是否叠加前景（合成）
            add_front = False
            if self.add_noise:
                for _ in range(5):
                    seed = random.choice(self.syn)
                    front_img = self._open_color_image(seed)
                    front = np.array(self.trancolor(front_img))
                    front = np.transpose(front, (2, 0, 1))

                    f_label = np.array(self._open_label_image(seed))
                    front_label = np.unique(f_label).tolist()[1:]
                    if len(front_label) < self.front_num:
                        continue
                    front_label = random.sample(front_label, self.front_num)
                    for f_i in front_label:
                        mk = ma.getmaskarray(ma.masked_not_equal(f_label, f_i))
                        if f_i == front_label[0]:
                            mask_front = mk
                        else:
                            mask_front = mask_front * mk
                    t_label = label * mask_front
                    if len(t_label.nonzero()[0]) > 1000:
                        label = t_label
                        add_front = True
                        break

            obj = meta["cls_indexes"].flatten().astype(np.int32)

            # --------- 这里是我们之前加 max_try 的那段 ---------
            max_try = 200
            mask = None
            for _ in range(max_try):
                idx = np.random.randint(0, len(obj))
                mask_depth = ma.getmaskarray(ma.masked_not_equal(depth, 0))
                mask_label = ma.getmaskarray(ma.masked_equal(label, obj[idx]))
                mask = mask_label * mask_depth
                if len(mask.nonzero()[0]) > self.minimum_num_pt:
                    break
            else:
                raise RuntimeError(
                    f"Failed to find enough points for sample {base} "
                    f"with minimum_num_pt={self.minimum_num_pt}"
                )
            # ------------------------------------------------

            if self.add_noise:
                img = self.trancolor(img)

            rmin, rmax, cmin, cmax = get_bbox(mask_label)
            img_crop = np.transpose(np.array(img)[:, :, :3], (2, 0, 1))[
                :, rmin:rmax, cmin:cmax
            ]

            # 合成数据：用真实 data 做背景
            if base[:8] == "data_syn":
                for _retry in range(10):
                    seed = random.choice(self.real)
                    try:
                        back_img = self._open_color_image(seed)
                        break
                    except FileNotFoundError:
                        continue
                else:
                    back_img = img  # fallback to current image
                back = np.array(self.trancolor(back_img))
                back = np.transpose(back, (2, 0, 1))[:, rmin:rmax, cmin:cmax]
                img_masked = back * mask_back[rmin:rmax, cmin:cmax] + img_crop
            else:
                img_masked = img_crop

            # 前景叠加
            if self.add_noise and add_front:
                img_masked = (
                    img_masked * mask_front[rmin:rmax, cmin:cmax]
                    + front[:, rmin:rmax, cmin:cmax]
                    * ~(mask_front[rmin:rmax, cmin:cmax])
                )

            # 合成数据再加一点高斯噪声
            if base[:8] == "data_syn":
                img_masked = img_masked + np.random.normal(
                    loc=0.0, scale=7.0, size=img_masked.shape
                )

            target_r = meta["poses"][:, :, idx][:, 0:3]
            target_t = np.array([meta["poses"][:, :, idx][:, 3:4].flatten()])
            add_t = np.array(
                [random.uniform(-self.noise_trans, self.noise_trans) for _ in range(3)]
            )

            choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]
            if len(choose) > self.num_pt:
                c_mask = np.zeros(len(choose), dtype=int)
                c_mask[: self.num_pt] = 1
                np.random.shuffle(c_mask)
                choose = choose[c_mask.nonzero()]
            else:
                choose = np.pad(
                    choose, (0, self.num_pt - len(choose)), mode="wrap"
                )

            depth_masked = (
                depth[rmin:rmax, cmin:cmax]
                .flatten()[choose][:, np.newaxis]
                .astype(np.float32)
            )
            xmap_masked = (
                self.xmap[rmin:rmax, cmin:cmax]
                .flatten()[choose][:, np.newaxis]
                .astype(np.float32)
            )
            ymap_masked = (
                self.ymap[rmin:rmax, cmin:cmax]
                .flatten()[choose][:, np.newaxis]
                .astype(np.float32)
            )
            choose = np.array([choose])

            cam_scale = meta["factor_depth"][0][0]
            pt2 = depth_masked / cam_scale
            pt0 = (ymap_masked - cam_cx) * pt2 / cam_fx
            pt1 = (xmap_masked - cam_cy) * pt2 / cam_fy
            cloud = np.concatenate((pt0, pt1, pt2), axis=1)
            if self.add_noise:
                cloud = np.add(cloud, add_t)

            # 从模型点云里随机删点
            dellist = [j for j in range(0, len(self.cld[obj[idx]]))]
            if self.refine:
                dellist = random.sample(
                    dellist, len(self.cld[obj[idx]]) - self.num_pt_mesh_large
                )
            else:
                dellist = random.sample(
                    dellist, len(self.cld[obj[idx]]) - self.num_pt_mesh_small
                )
            model_points = np.delete(self.cld[obj[idx]], dellist, axis=0)

            target = np.dot(model_points, target_r.T)
            if self.add_noise:
                target = np.add(target, target_t + add_t)
            else:
                target = np.add(target, target_t)

            # 一切正常，return；外面的 while 不再继续
            return (
                torch.from_numpy(cloud.astype(np.float32)),
                torch.LongTensor(choose.astype(np.int32)),
                self.norm(torch.from_numpy(img_masked.astype(np.float32))),
                torch.from_numpy(target.astype(np.float32)),
                torch.from_numpy(model_points.astype(np.float32)),
                torch.LongTensor([int(obj[idx]) - 1]),
            )

    def __len__(self):
        return self.length

    def get_sym_list(self):
        return self.symmetry_obj_idx

    def get_num_points_mesh(self):
        if self.refine:
            return self.num_pt_mesh_large
        else:
            return self.num_pt_mesh_small
