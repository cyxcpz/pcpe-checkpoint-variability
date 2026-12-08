import argparse
import os
import random
import math
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.autograd import Variable
from PIL import Image
import numpy as np
import pdb
import torch.nn.functional as F
from lib.pspnet import PSPNet
from lib.fusion.gcte_lite import GCTELite


psp_models = {
    'resnet18':  lambda: PSPNet(sizes=(1, 2, 3, 6), psp_size=512,  deep_features_size=256, backend='resnet18'),
    'resnet34':  lambda: PSPNet(sizes=(1, 2, 3, 6), psp_size=512,  deep_features_size=256, backend='resnet34'),
    'resnet50':  lambda: PSPNet(sizes=(1, 2, 3, 6), psp_size=2048, deep_features_size=1024, backend='resnet50'),
    'resnet101': lambda: PSPNet(sizes=(1, 2, 3, 6), psp_size=2048, deep_features_size=1024, backend='resnet101'),
    'resnet152': lambda: PSPNet(sizes=(1, 2, 3, 6), psp_size=2048, deep_features_size=1024, backend='resnet152')
}

class ModifiedResnet(nn.Module):
    def __init__(self, usegpu=True):
        super(ModifiedResnet, self).__init__()
        self.model = psp_models['resnet18'.lower()]()
        self.model = nn.DataParallel(self.model)

    def forward(self, x):
        x = self.model(x)
        return x


class PoseNetFeat(nn.Module):
    def __init__(self, num_points):
        super(PoseNetFeat, self).__init__()
        self.conv1 = torch.nn.Conv1d(3, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)

        self.e_conv1 = torch.nn.Conv1d(32, 64, 1)
        self.e_conv2 = torch.nn.Conv1d(64, 128, 1)

        self.conv5 = torch.nn.Conv1d(256, 512, 1)
        self.conv6 = torch.nn.Conv1d(512, 1024, 1)

        self.ap1 = torch.nn.AvgPool1d(num_points)
        self.num_points = num_points

    def forward(self, x, emb):
        x = F.relu(self.conv1(x))
        emb = F.relu(self.e_conv1(emb))
        pointfeat_1 = torch.cat((x, emb), dim=1)

        x = F.relu(self.conv2(x))
        emb = F.relu(self.e_conv2(emb))
        pointfeat_2 = torch.cat((x, emb), dim=1)

        x = F.relu(self.conv5(pointfeat_2))
        x = F.relu(self.conv6(x))

        ap_x = self.ap1(x)
        ap_x = ap_x.view(-1, 1024, 1).repeat(1, 1, self.num_points)
        return torch.cat([pointfeat_1, pointfeat_2, ap_x], 1)


def init_pose_heads(mod: nn.Module):
    for name, m in mod.named_modules():
        if isinstance(m, nn.Conv1d) and ('conv' in name):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class PoseNet(nn.Module):
    def __init__(
            self,
            num_points,
            num_obj,
            use_grpe: bool = False,
            grpe_beta: float = 0.20,
            grpe_mode: str = 'delta_norm',
            use_gcte: bool = True,
            use_pcpe: bool = True,
            pcpe_scale: float = 1.0,
            gamma_mode: str = 'learnable',
            gamma_value: float = 0.20,
            branch_mode: str = 'mixed',
            cross_attn_mode: str = 'bidir',
            post_fuse_mode: str = 'gate',
            gcte_dropout: float = 0.2,
            gcte_pcpe_fourier_dim: int = 4,
            gcte_pe_scale: float = 0.15,
            freeze_gcte_grad: bool = False,
    ):
        super(PoseNet, self).__init__()
        self.num_points = num_points
        self.cnn = ModifiedResnet()
        self.pre_ln = nn.LayerNorm(35)

        self.use_gcte = bool(use_gcte)
        self.use_pcpe = bool(use_pcpe)
        self.pcpe_scale = float(pcpe_scale)
        self.gamma_mode = str(gamma_mode)
        self.gamma_value = float(gamma_value)
        self.branch_mode = str(branch_mode)
        self.cross_attn_mode = str(cross_attn_mode)
        self.post_fuse_mode = str(post_fuse_mode)
        self.freeze_gcte_grad = bool(freeze_gcte_grad)

        valid_gamma = {'learnable', 'fixed'}
        valid_branch = {'mixed', 'base_only', 'gcte_only'}
        if self.gamma_mode not in valid_gamma:
            raise ValueError(f'Unknown gamma_mode: {self.gamma_mode}')
        if self.branch_mode not in valid_branch:
            raise ValueError(f'Unknown branch_mode: {self.branch_mode}')
        if (not self.use_gcte) and self.branch_mode in {'mixed', 'gcte_only'}:
            raise ValueError('branch_mode requires use_gcte=True')

        if self.use_gcte:
            self.gcte = GCTELite(
                in_ch=35,
                d_model=256,
                n_heads=4,
                dropout=float(gcte_dropout),
                use_pcpe=self.use_pcpe,
                pcpe_scale=self.pcpe_scale,
                pcpe_fourier_dim=int(gcte_pcpe_fourier_dim),
                pe_scale=float(gcte_pe_scale),
                use_grpe=use_grpe,
                grpe_beta=float(grpe_beta),
                grpe_mode=str(grpe_mode),
                cross_attn_mode=self.cross_attn_mode,
                post_fuse_mode=self.post_fuse_mode,
            )
        else:
            self.gcte = None

        self.res_adapter = nn.Linear(35, 256)
        if self.gamma_mode == 'learnable':
            gamma_init = min(max(float(gamma_value), 1e-4), 1.0 - 1e-4)
            init_logit = math.log(gamma_init / (1.0 - gamma_init))
            self.gcte_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        else:
            self.register_parameter('gcte_logit', None)
        self.post_ln = nn.LayerNorm(256)

        self.conv1_r = torch.nn.Conv1d(256, 640, 1)
        self.conv1_t = torch.nn.Conv1d(256, 640, 1)
        self.conv1_c = torch.nn.Conv1d(256, 640, 1)

        self.conv2_r = torch.nn.Conv1d(640, 256, 1)
        self.conv2_t = torch.nn.Conv1d(640, 256, 1)
        self.conv2_c = torch.nn.Conv1d(640, 256, 1)

        self.conv3_r = torch.nn.Conv1d(256, 128, 1)
        self.conv3_t = torch.nn.Conv1d(256, 128, 1)
        self.conv3_c = torch.nn.Conv1d(256, 128, 1)

        self.conv4_r = torch.nn.Conv1d(128, num_obj * 4, 1)
        self.conv4_t = torch.nn.Conv1d(128, num_obj * 3, 1)
        self.conv4_c = torch.nn.Conv1d(128, num_obj * 1, 1)

        self.num_obj = num_obj
        init_pose_heads(self)
        self._embed_proj = None
        self.expected_emb_dim = 32

    def _current_gamma(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        if self.gamma_mode == 'learnable':
            return torch.sigmoid(self.gcte_logit)
        return ref_tensor.new_tensor(self.gamma_value)

    def forward(self, img, x, choose, obj):
        out_img = self.cnn(img)
        bs, di, _, _ = out_img.size()

        emb = out_img.view(bs, di, -1)
        choose = choose.repeat(1, di, 1)
        emb = torch.gather(emb, 2, choose).contiguous()

        if (self._embed_proj is None) or (self._embed_proj.in_features != di):
            proj = nn.Linear(di, self.expected_emb_dim, bias=False)
            proj.to(out_img.device, dtype=out_img.dtype)
            self._embed_proj = proj

        x_rgb = self._embed_proj(emb.transpose(1, 2).contiguous())
        x_geo = x if x.size(-1) == 3 else x.transpose(2, 1).contiguous()
        x_cat = torch.cat([x_rgb, x_geo], dim=-1)
        x_cat = self.pre_ln(x_cat)

        x_base = self.res_adapter(x_cat)
        if self.branch_mode == 'base_only':
            mixed = self.post_ln(x_base)
        else:
            assert self.gcte is not None
            gcte_out = self.gcte(x_cat, xyz=x_geo)
            if self.freeze_gcte_grad:
                gcte_out = gcte_out.detach()

            if self.branch_mode == 'gcte_only':
                mixed = self.post_ln(gcte_out)
            else:
                gamma = self._current_gamma(x_base)
                mixed = self.post_ln(gamma * gcte_out + (1.0 - gamma) * x_base)

        fused = mixed.transpose(2, 1).contiguous()

        rx = F.relu(self.conv1_r(fused)); rx = F.relu(self.conv2_r(rx)); rx = F.relu(self.conv3_r(rx))
        tx = F.relu(self.conv1_t(fused)); tx = F.relu(self.conv2_t(tx)); tx = (F.leaky_relu(self.conv3_t(tx), 0.01) if os.environ.get("PCPE_T3ACT")=="leaky" else F.relu(self.conv3_t(tx)))
        cx = F.relu(self.conv1_c(fused)); cx = F.relu(self.conv2_c(cx)); cx = F.relu(self.conv3_c(cx))

        rx = self.conv4_r(rx).view(bs, self.num_obj, 4, self.num_points)
        tx = self.conv4_t(tx).view(bs, self.num_obj, 3, self.num_points)
        cx = torch.sigmoid(self.conv4_c(cx)).view(bs, self.num_obj, 1, self.num_points)

        obj_idx = obj.view(bs, 1, 1, 1).long()
        out_rx = rx.gather(1, obj_idx.expand(bs, 1, 4, self.num_points)).squeeze(1)
        out_tx = tx.gather(1, obj_idx.expand(bs, 1, 3, self.num_points)).squeeze(1)
        out_cx = cx.gather(1, obj_idx.expand(bs, 1, 1, self.num_points)).squeeze(1)

        out_rx = out_rx.transpose(2, 1).contiguous()
        out_tx = out_tx.transpose(2, 1).contiguous()
        out_cx = out_cx.transpose(2, 1).contiguous()

        emb_ref = x_rgb.transpose(1, 2).contiguous()
        assert emb_ref.dim() == 3 and emb_ref.size(1) == 32 and emb_ref.size(2) == self.num_points, \
            f'emb_ref must be [B,32,N], got {tuple(emb_ref.shape)}'

        return out_rx, out_tx, out_cx, emb_ref.detach()


class PoseRefineNetFeat(nn.Module):
    def __init__(self, num_points):
        super(PoseRefineNetFeat, self).__init__()
        self.conv1 = torch.nn.Conv1d(3, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)

        self.e_conv1 = torch.nn.Conv1d(32, 64, 1)
        self.e_conv2 = torch.nn.Conv1d(64, 128, 1)

        self.conv5 = torch.nn.Conv1d(384, 512, 1)
        self.conv6 = torch.nn.Conv1d(512, 1024, 1)

        self.ap1 = torch.nn.AvgPool1d(num_points)
        self.num_points = num_points

    def forward(self, x, emb):
        x = F.relu(self.conv1(x))
        emb = F.relu(self.e_conv1(emb))
        pointfeat_1 = torch.cat([x, emb], dim=1)

        x = F.relu(self.conv2(x))
        emb = F.relu(self.e_conv2(emb))
        pointfeat_2 = torch.cat([x, emb], dim=1)

        pointfeat_3 = torch.cat([pointfeat_1, pointfeat_2], dim=1)

        x = F.relu(self.conv5(pointfeat_3))
        x = F.relu(self.conv6(x))

        ap_x = self.ap1(x)
        ap_x = ap_x.view(-1, 1024)
        return ap_x


class PoseRefineNet(nn.Module):
    def __init__(self, num_points, num_obj):
        super(PoseRefineNet, self).__init__()
        self.num_points = num_points
        self.feat = PoseRefineNetFeat(num_points)

        self.conv1_r = torch.nn.Linear(1024, 512)
        self.conv1_t = torch.nn.Linear(1024, 512)

        self.conv2_r = torch.nn.Linear(512, 128)
        self.conv2_t = torch.nn.Linear(512, 128)

        self.conv3_r = torch.nn.Linear(128, num_obj * 4)
        self.conv3_t = torch.nn.Linear(128, num_obj * 3)

        self.num_obj = num_obj

    def forward(self, x, emb, obj):
        bs = x.size()[0]

        x = x.transpose(2, 1).contiguous()
        ap_x = self.feat(x, emb)

        rx = F.relu(self.conv1_r(ap_x)); tx = F.relu(self.conv1_t(ap_x))
        rx = F.relu(self.conv2_r(rx));   tx = F.relu(self.conv2_t(tx))

        rx = self.conv3_r(rx).view(bs, self.num_obj, 4)
        tx = self.conv3_t(tx).view(bs, self.num_obj, 3)

        b = 0
        out_rx = torch.index_select(rx[b], 0, obj[b])
        out_tx = torch.index_select(tx[b], 0, obj[b])
        return out_rx, out_tx