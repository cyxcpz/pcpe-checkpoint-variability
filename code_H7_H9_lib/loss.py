from torch.nn.modules.loss import _Loss
from torch.autograd import Variable
import torch
import time
import numpy as np
import torch.nn as nn
import random
import torch.backends.cudnn as cudnn
from lib.knn.__init__ import KNearestNeighbor


def loss_calculation(pred_r, pred_t, pred_c, target, model_points, idx, points, w, refine, num_point_mesh, sym_list):
    """
    稳健版：自适应对齐输入形状；批量安全；兼容对称物体。
    约定：KNearestNeighbor(1) 返回 1 基索引（与原生 CUDA 扩展一致）。
    """
    knn = KNearestNeighbor(1)

    # ---------- 基本维度 ----------
    # pred_c 通常是 (bs, num_p, 1) 或 (bs, num_p)
    if pred_c.dim() == 3 and pred_c.size(-1) == 1:
        bs, num_p = pred_c.size(0), pred_c.size(1)
    else:
        bs, num_p = pred_c.size(0), pred_c.size(1)

    # 以入口的 num_point_mesh 为主；不可信时再从张量推断
    M = int(num_point_mesh) if int(num_point_mesh) > 0 else None
    if M is None:
        # 尝试从 model_points/target 推断
        for t in (model_points, target):
            if t is None:
                continue
            if t.dim() >= 2 and t.size(-1) == 3:
                cand = t.size(-2)
                if cand not in (3,):  # 过滤 (..,3,3) 情况
                    M = int(cand)
                    break
        if M is None:
            raise ValueError("Cannot infer num_point_mesh from inputs; please pass a valid value.")

    # ---------- 工具：统一到 (bs*num_p, M, 3) ----------
    def to_bnm3(t):
        # 接受 (M,3)、(3,M)、(bs,M,3)、(bs,3,M)、(bs*num_p,M,3)、(bs,num_p,3)、(bs,num_p,M,3)
        if t.dim() == 2:
            if t.size(0) == M and t.size(1) == 3:     # (M,3)
                t = t.unsqueeze(0).unsqueeze(0).repeat(bs, num_p, 1, 1)
            elif t.size(0) == 3 and t.size(1) == M:   # (3,M)
                t = t.t().unsqueeze(0).unsqueeze(0).repeat(bs, num_p, 1, 1)
            else:
                raise ValueError(f"Unexpected 2D shape {t.shape} for M={M}")
            return t.view(bs*num_p, M, 3).contiguous()

        if t.dim() == 3:
            if t.shape == (bs*num_p, M, 3):
                return t.contiguous()
            if t.shape == (bs, M, 3):
                t = t.unsqueeze(1).repeat(1, num_p, 1, 1)        # -> (bs,num_p,M,3)
            elif t.shape == (bs, num_p, 3):
                t = t.unsqueeze(2).repeat(1, 1, M, 1)            # -> (bs,num_p,M,3)
            elif t.shape == (bs, 3, M):
                t = t.permute(0, 2, 1).unsqueeze(1).repeat(1, num_p, 1, 1)
            elif t.size(-1) == 3 and t.numel() == bs*num_p*M*3:
                t = t.view(bs, num_p, M, 3)
            else:
                raise ValueError(f"Unexpected 3D shape {t.shape} for M={M}")
            return t.view(bs*num_p, M, 3).contiguous()

        if t.dim() == 4:
            # 期望 (bs,num_p,M,3)
            if t.shape == (bs, num_p, M, 3):
                return t.view(bs*num_p, M, 3).contiguous()
            else:
                raise ValueError(f"Unexpected 4D shape {t.shape}, expect (bs,num_p,M,3)")
        raise ValueError(f"Unexpected dim {t.dim()} for shape {t.shape}")

    # ---------- 规范化四元数，并构造旋转矩阵 ----------
    pred_r = pred_r / (torch.norm(pred_r, dim=2, keepdim=True) + 1e-8)  # (bs,num_p,4)
    # 9 个元素按原版公式展开
    base = torch.cat((
        (1.0 - 2.0*(pred_r[:, :, 2]**2 + pred_r[:, :, 3]**2)).unsqueeze(-1),
        (2.0*pred_r[:, :, 1]*pred_r[:, :, 2] - 2.0*pred_r[:, :, 0]*pred_r[:, :, 3]).unsqueeze(-1),
        (2.0*pred_r[:, :, 0]*pred_r[:, :, 2] + 2.0*pred_r[:, :, 1]*pred_r[:, :, 3]).unsqueeze(-1),

        (2.0*pred_r[:, :, 1]*pred_r[:, :, 2] + 2.0*pred_r[:, :, 3]*pred_r[:, :, 0]).unsqueeze(-1),
        (1.0 - 2.0*(pred_r[:, :, 1]**2 + pred_r[:, :, 3]**2)).unsqueeze(-1),
        (-2.0*pred_r[:, :, 0]*pred_r[:, :, 1] + 2.0*pred_r[:, :, 2]*pred_r[:, :, 3]).unsqueeze(-1),

        (-2.0*pred_r[:, :, 0]*pred_r[:, :, 2] + 2.0*pred_r[:, :, 1]*pred_r[:, :, 3]).unsqueeze(-1),
        (2.0*pred_r[:, :, 0]*pred_r[:, :, 1] + 2.0*pred_r[:, :, 2]*pred_r[:, :, 3]).unsqueeze(-1),
        (1.0 - 2.0*(pred_r[:, :, 1]**2 + pred_r[:, :, 2]**2)).unsqueeze(-1)
    ), dim=2).view(bs*num_p, 3, 3)
    ori_base = base.clone()                                # (bs*num_p,3,3)
    base = base.transpose(2, 1).contiguous()               # (bs*num_p,3,3), 与原版一致

    # ---------- 统一形状 ----------
    model_points = to_bnm3(model_points)                   # (bs*num_p, M, 3)
    ori_target   = to_bnm3(target)                         # (bs*num_p, M, 3)
    points_b13   = points.view(bs*num_p, 1, 3).contiguous()
    pred_t_b13   = pred_t.view(bs*num_p, 1, 3).contiguous()
    pred_c_vec   = pred_c.view(bs, num_p).contiguous()     # (bs,num_p)

    # 预测的 3D 点（(R*X)+t + 输入点）
    pred = torch.bmm(model_points, base) + (points_b13 + pred_t_b13)  # (bs*num_p, M, 3)

    # ---------- 对称物体：KNN 匹配（1 基索引） ----------
    target = ori_target.clone()

    # 对称只在 coarse 阶段做；逐样本处理，避免 batch>1 时把不同样本混在一起
    if not refine:
        idx_b = idx.to(pred.device).view(-1).long()  # (bs,)
        sym_mask = torch.zeros(bs, device=pred.device, dtype=torch.bool)
        for s in sym_list:
            sym_mask |= (idx_b == int(s))

        if sym_mask.any():
            # 便于索引： (bs, num_p, M, 3)
            target_bnpm3 = target.view(bs, num_p, M, 3)
            pred_bnpm3   = pred.view(bs, num_p, M, 3)

            for i in torch.where(sym_mask)[0].tolist():
                tgt_i = target_bnpm3[i, 0]                          # (M,3)，重复的取第 0 份即可
                tgt_3m = tgt_i.transpose(1, 0).contiguous()         # (3,M)
                pred_i = pred_bnpm3[i]                              # (num_p,M,3)
                pred_3m = pred_i.permute(2, 0, 1).contiguous().view(3, -1)  # (3,num_p*M)

                inds = knn(pred_3m.unsqueeze(0), tgt_3m.unsqueeze(0))        # (1,num_p*M)，1-基索引
                matched = torch.index_select(tgt_3m, 1, inds.view(-1) - 1)   # (3,num_p*M)
                matched = matched.view(3, num_p, M).permute(1, 2, 0).contiguous()  # (num_p,M,3)

                target_bnpm3[i] = matched

            target = target_bnpm3.view(bs * num_p, M, 3).contiguous()

    # ---------- 损失 ----------
    res = torch.norm(pred - target, dim=2)  # (bs*num_p, M)
    dis = torch.sqrt(res * res + 1e-6).mean(dim=1)  # (bs*num_p,)
    loss = (dis.view(bs, num_p) * pred_c_vec - w * torch.log(pred_c_vec + 1e-8)).mean()

    # ---------- 选每个 batch 最可信的点（批量安全） ----------
    pred_c = pred_c.view(bs, num_p)  # (bs, num_p)
    dis_bnp = dis.view(bs, num_p)  # (bs, num_p)

    how_max, which_max = torch.max(pred_c, dim=1)  # (bs,), (bs,)
    batch_idx = torch.arange(bs, device=pred_c.device)

    # 组装 t 与 R（按各自 batch 的 which_max 选择）
    ori_t_bnp3 = (pred_t + points).view(bs, num_p, 3)  # (bs, num_p, 3)
    ori_base_bnp = ori_base.view(bs, num_p, 3, 3)  # (bs, num_p, 3, 3)

    t_sel = ori_t_bnp3[batch_idx, which_max, :]  # (bs, 3)
    R_sel = ori_base_bnp[batch_idx, which_max, :, :]  # (bs, 3, 3)

    # new_points: (bs, num_p, 3) —— 作为 Refiner 的点云输入（批量安全）
    points_bnp3 = points.view(bs, num_p, 3)
    new_points = torch.bmm(points_bnp3 - t_sel.unsqueeze(1), R_sel).contiguous()  # (bs, num_p, 3)

    # new_target: (bs, M, 3) —— 每个样本取其 target 的第 0 份（重复内容），再变换到 Refine 坐标系
    target_bm3 = ori_target.view(bs, num_p, M, 3)[:, 0, :, :].contiguous()        # (bs, M, 3)
    new_target = torch.bmm(target_bm3 - t_sel.unsqueeze(1), R_sel).contiguous()   # (bs, M, 3)

    dis_sel = dis_bnp[batch_idx, which_max]                                       # (bs,)
    return loss, dis_sel.mean(), new_points.detach(), new_target.detach()


class Loss(_Loss):

    def __init__(self, num_points_mesh, sym_list):
        super(Loss, self).__init__(True)
        self.num_pt_mesh = num_points_mesh
        self.sym_list = sym_list

    def forward(self, pred_r, pred_t, pred_c, target, model_points, idx, points, w, refine):

        return loss_calculation(pred_r, pred_t, pred_c, target, model_points, idx, points, w, refine, self.num_pt_mesh, self.sym_list)