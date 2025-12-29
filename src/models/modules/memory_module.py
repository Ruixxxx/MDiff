
from __future__ import absolute_import, print_function
import torch
from torch import nn
import math
from torch.nn.parameter import Parameter
from torch.nn import functional as F
import numpy as np

def check_for_nan_inf(tensor, name="Tensor"):
    """
    检查张量中是否包含 NaN 或 Inf，如果有，则抛出 ValueError。
    参数:
        tensor: 要检查的张量
        name: 张量的名称（用于错误提示）
    """
    if torch.isnan(tensor).any():
        raise ValueError(f"{name} contains NaN values!")
    if torch.isinf(tensor).any():
        raise ValueError(f"{name} contains Inf values!")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values!")


#
class MemoryUnit(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres=0.0025):
        super(MemoryUnit, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim # 1 or C
        self.weight = Parameter(torch.Tensor(self.mem_dim, self.fea_dim))  # M x C
        self.bias = None
        self.shrink_thres= shrink_thres
        # self.hard_sparse_shrink_opt = nn.Hardshrink(lambd=shrink_thres)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input):
        input = torch.clamp(input, min=-1e3, max=1e3)
        self.weight.data = torch.clamp(self.weight.data, min=-1e3, max=1e3)
        # print("Input stats - min:", input.min().item(), "max:", input.max().item())
        if torch.isnan(input).any():
            raise ValueError("Input contains NaN!")
        if torch.isinf(input).any():
            raise ValueError("Input contains Inf!")

        # print("Weight stats - min:", self.weight.min().item(), "max:", self.weight.max().item())
        if torch.isnan(self.weight).any():
            raise ValueError("Weight contains NaN!")
        if torch.isinf(self.weight).any():
            raise ValueError("Weight contains Inf!")

        att_weight = F.linear(input, self.weight)  # Fea x Mem^T, (TxC) x (CxM) = TxM
        #
        check_for_nan_inf(att_weight, name="att_weight_before_softmax")

        att_weight = F.softmax(att_weight, dim=1)  # TxM
        #
        check_for_nan_inf(att_weight, name="att_weight_after_softmax")

        # ReLU based shrinkage, hard shrinkage for positive value
        if(self.shrink_thres>0):
            att_weight = hard_shrink_relu(att_weight, lambd=self.shrink_thres)
            # att_weight = F.softshrink(att_weight, lambd=self.shrink_thres)
            # normalize???
            att_weight = F.normalize(att_weight, p=1, dim=1, eps=1e-8)
            # att_weight = F.softmax(att_weight, dim=1)
            # att_weight = self.hard_sparse_shrink_opt(att_weight)
        mem_trans = self.weight.permute(1, 0)  # Mem^T, MxC
        output = F.linear(att_weight, mem_trans)  # AttWeight x Mem^T^T = AW x Mem, (TxM) x (MxC) = TxC
        #
        check_for_nan_inf(att_weight, name="memory")
        return {'output': output, 'att': att_weight}  # output, att_weight

    def extra_repr(self):
        return 'mem_dim={}, fea_dim={}'.format(
            self.mem_dim, self.fea_dim is not None
        )


# NxCxHxW -> (NxHxW)xC -> addressing Mem, (NxHxW)xC -> NxCxHxW
class MemModule(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres=0.0025, device='cuda'):
        super(MemModule, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.memory = MemoryUnit(self.mem_dim, self.fea_dim, self.shrink_thres)
        self.affinity_type = 'cosine'

    def forward(self, input):
        original_input = input # B, L, C
        # input = self.affinity_matrix(input).unsqueeze(1) # B, L, L > B, 1, L, L
        input = original_input.permute(0, 2, 1) # B, C, L

        s = input.data.shape
        l = len(s)

        if l == 3:
            x = input.permute(0, 2, 1)
        elif l == 4:
            x = input.permute(0, 2, 3, 1)
        elif l == 5:
            x = input.permute(0, 2, 3, 4, 1)
        else:
            x = []
            print('wrong feature map size')
        x = x.contiguous()
        x = x.view(-1, s[1])
        #
        y_and = self.memory(x)
        #
        y = y_and['output']
        att = y_and['att']

        if l == 3:
            y = y.view(s[0], s[2], s[1])
            y = y.permute(0, 2, 1)
            att = att.view(s[0], s[2], self.mem_dim)
            att = att.permute(0, 2, 1)
        elif l == 4:
            y = y.view(s[0], s[2], s[3], s[1])
            y = y.permute(0, 3, 1, 2)
            att = att.view(s[0], s[2], s[3], self.mem_dim)
            att = att.permute(0, 3, 1, 2)
        elif l == 5:
            y = y.view(s[0], s[2], s[3], s[4], s[1])
            y = y.permute(0, 4, 1, 2, 3)
            att = att.view(s[0], s[2], s[3], s[4], self.mem_dim)
            att = att.permute(0, 4, 1, 2, 3)
        else:
            y = x
            att = att
            print('wrong feature map size')
        # y = y.squeeze(1)
        # output = torch.bmm(y, original_input)
        output = y.permute(0, 2, 1)

        # # wt att
        # output = self.affinity_matrix(output)
        # output = torch.bmm(output, original_input)
        return output
        # return {'output': y, 'att': att}

    def affinity_matrix(self, feat):
        if self.affinity_type == 'cosine':
            feat = torch.nan_to_num(feat, nan=0.0, posinf=1e10, neginf=-1e10)
            # Step 1: 检查输入是否包含 NaN 或 Inf
            if torch.isnan(feat).any():
                raise ValueError("Input features contain NaN!")
            if torch.isinf(feat).any():
                raise ValueError("Input features contain Inf!")

            # Step 2: 检查是否存在全零向量
            norms = feat.norm(p=2, dim=-1)
            zero_mask = (norms == 0)

            if zero_mask.any():
                print("Warning: Zero vectors found in input features!")
                device = feat.device  # 获取 feat 的设备信息
                feat[zero_mask] = torch.randn_like(feat[zero_mask], device=device) * 1e-8

            # Step 3: 检查特征值范围
            if feat.max() > 1e3 or feat.min() < -1e3:
                print("Warning: Feature values are out of range!")
                feat = torch.clamp(feat, min=-1e3, max=1e3)  # 裁剪特征值范围

            feat_norm = F.normalize(feat, p=2, dim=-1, eps=1e-8)  # Normalize along feature dimension
            #
            check_for_nan_inf(feat_norm, name="feat_norm")

            affinity = torch.bmm(feat_norm, feat_norm.transpose(1, 2))  # (B, L, L)

            #
            check_for_nan_inf(affinity, name="affinity_matrix")
            return affinity

# relu based hard shrinkage function, only works for positive values
def hard_shrink_relu(input, lambd=0, epsilon=1e-12):
    output = (F.relu(input-lambd) * input) / (torch.abs(input - lambd) + epsilon)
    return output
