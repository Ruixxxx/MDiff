# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn

from timm.models.vision_transformer import PatchEmbed, Block
from timm.models.layers import Mlp, DropPath

from src.utils.pos_embed import get_2d_sincos_pos_embed

import math
from inspect import isfunction
from torch import nn, einsum
from einops import rearrange, repeat

from abc import abstractmethod

from src.models.LDM.modules.diffusionmodules.util import (
    checkpoint,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)

from .OpenAI_Unet import (
    convert_module_to_f16,
    convert_module_to_f32,
    AttentionPool2d,
    TimestepBlock,
    TimestepEmbedSequential,
    Upsample,
    TransposedUpsample,
    Downsample,
    ResBlock,
    AttentionBlock,
    count_flops_attn,
    QKVAttentionLegacy,
    QKVAttention,
)

from src.models.LDM.modules.attention import SpatialTransformer

#
from src.models.modules.memory_module import MemModule


def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma

class CrossAttention(nn.Module):
    def __init__(self, dim, context_dim=None, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0., num_mem_kv=0):
    # def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0., num_mem_kv=0):
        super().__init__()

        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        context_dim = default(context_dim, dim)

        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.num_mem_kv = num_mem_kv
        # if num_mem_kv > 0: # memory key and value
        #     self.mem_k = nn.Parameter(torch.randn(num_heads, num_mem_kv, head_dim))
        #     self.mem_v = nn.Parameter(torch.randn(num_heads, num_mem_kv, head_dim))
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(proj_drop)
        )

    def forward(self, x, context=None, mask=None):
        h = self.num_heads
        b = x.shape[0]
        # print(context.shape)
        q = self.to_q(x)
        context = default(context, x)
        # print(context.shape)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        # if self.num_mem_kv > 0:
        #     mem_k, mem_v = map(lambda t: repeat(t, 'h n d -> (b h) n d', b = b), (self.mem_k, self.mem_v))
        #     k = torch.cat((mem_k, k), dim = -2)
        #     v = torch.cat((mem_v, v), dim = -2)
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        # if exists(mask):
        #     mask = rearrange(mask, 'b ... -> b (...)')
        #     max_neg_value = -torch.finfo(sim.dtype).max
        #     mask = repeat(mask, 'b j -> (b h) () j', h=h)
        #     sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)

class Block2(nn.Module):

    def __init__(
            self, dim, encode_dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., init_values=None,
            drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, num_patches=0.):
        super().__init__()
        self.norm3_1 = norm_layer(dim)
        self.norm3_2 = norm_layer(encode_dim)
        self.crs_attn = CrossAttention(dim, encode_dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.ls3 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path3 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.learned_embed = nn.Embedding(num_patches, dim)
        self.norm4_1 = norm_layer(dim)
        self.norm4_2 = norm_layer(dim)
        self.crs_attn4 = CrossAttention(dim, dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.ls4 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path4 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # self.norm1 = norm_layer(dim)
        # self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        # # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        # self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, cond):
        x = x + self.drop_path3(self.ls3(self.crs_attn(self.norm3_1(x), self.norm3_2(cond))))
        # x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x)))) # commented不在decoder中使用自注意力
        bs = x.shape[0]
        query = self.learned_embed.weight
        query = torch.cat([query.unsqueeze(0)] * bs, dim=0)
        x = x + self.drop_path4(self.ls4(self.crs_attn4(self.norm4_1(query), self.norm4_2(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

class MaskedAutoencoderViT(nn.Module):
    """ Masked Autoencoder with VisionTransformer backbone
    """

    def __init__(self, img_size, in_chans=3, model_channels=64, out_chans=1,
                 embed_dim=1024, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, norm_pix_loss=False, cfg=None,
                 num_res_blocks=3,
                 attention_resolutions=(3, 6, 12),
                 dropout=0,
                 channel_mult=(1, 2, 4, 8),
                 conv_resample=True,
                 dims=2,
                 num_classes = None, use_checkpoint = False, use_fp16 = True, num_head_channels = -1, num_heads_upsample = -1,
                 use_scale_shift_norm = False, resblock_updown = False,
                 use_new_attention_order=False,
                 use_spatial_transformer=False,  # custom transformer support
                 transformer_depth=1,  # custom transformer support
                 context_dim=None,  # custom transformer support
                 legacy=True,
                 num_mem_kv=0
        ):
        super().__init__()
        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.image_size = img_size
        self.in_channels = in_chans
        self.model_channels = model_channels
        self.out_channels = out_chans
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.num_mem_kv = num_mem_kv

        # --------------------------------------------------------------------------
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        ch = input_ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_chans, model_channels, 3, padding=1)
                )
            ]
        )
        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        # num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=dim_head,
                            use_new_attention_order=use_new_attention_order,
                        ) if not use_spatial_transformer else SpatialTransformer(
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                            num_mem_kv=self.num_mem_kv
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        if num_head_channels == -1:
            dim_head = ch // num_heads
        else:
            num_heads = ch // num_head_channels
            dim_head = num_head_channels
        if legacy:
            # num_heads = 1
            dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=dim_head,
                use_new_attention_order=use_new_attention_order,
            ) if not use_spatial_transformer else SpatialTransformer(
                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim, num_mem_kv=self.num_mem_kv
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=int(model_channels * mult),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(model_channels * mult)
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        # num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=dim_head,
                            use_new_attention_order=use_new_attention_order,
                        ) if not use_spatial_transformer else SpatialTransformer(
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                            num_mem_kv=self.num_mem_kv
                        )
                    )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, input_ch, out_chans, 3, padding=1)),
        )
        # --------------------------------------------------------------------------
        # self.t_embedder = TimestepEmbedder(decoder_embed_dim)
        # MAE encoder specifics
        # self.patch_size = cfg.get('patch_size', 16)
        self.patch_size = int(cfg.get('grid_size', 16) / 4)
        # self.patch_embed = PatchEmbed(img_size, self.patch_size, in_chans, embed_dim)
        # num_patches = self.patch_embed.num_patches

        # self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim),
        #                               requires_grad=False)  # fixed sin-cos embedding

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # Momery
        # self.mem_rep = MemModule(mem_dim=2000, fea_dim=1, shrink_thres=0.0025)
        self.mem_rep = MemModule(mem_dim=500, fea_dim=embed_dim, shrink_thres=0.0025)

        # MAE decoder specifics
        self.emb_dim = embed_dim
        self.encoder_emb = PatchEmbed((int(img_size[0] / 4), int(img_size[1] / 4)), self.patch_size, int(channel_mult[2] * model_channels), embed_dim)
        # self.decoder_emb = PatchEmbed(image_size, self.patch_size, channels, decoder_embed_dim)
        num_patches = self.encoder_emb.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
        # self.decoder_emb = PatchEmbed(img_size, self.patch_size, in_chans, decoder_embed_dim)
        self.decoder_emb = PatchEmbed((int(img_size[0]/4), int(img_size[1]/4)), self.patch_size, int(channel_mult[2] * model_channels), decoder_embed_dim)
        # self.decoder_emb = PatchEmbed((int(img_size[0] / 4), int(img_size[1] / 4)), self.patch_size, embed_dim, decoder_embed_dim)
        # num_patches = self.decoder_emb.num_patches
        # Will use fixed sin-cos embedding:
        # self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim), requires_grad=False)
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim), requires_grad=False)
        # self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        # self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        #
        # self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim),
        #                                       requires_grad=False)  # fixed sin-cos embedding

        self.decoder_blocks = nn.ModuleList([
            Block2(decoder_embed_dim, embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer, num_patches=num_patches)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        # self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_size ** 2 * in_chans, bias=True)  # decoder to patch
        # self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_size ** 2 * int(channel_mult[2] * model_channels), bias=True)  # decoder to patch
        # self.decoder_pred2 = nn.Conv2d(int(channel_mult[2] * model_channels), embed_dim, 3,1,1)  # decoder to patch
        # --------------------------------------------------------------------------
        self.decoder_up1 = nn.Sequential(
            normalization(decoder_embed_dim),
            nn.SiLU(),
            Upsample(decoder_embed_dim, True, dims=2, out_channels=int(channel_mult[2] * model_channels)))
        self.decoder_up2 = nn.Sequential(
            normalization(int(channel_mult[2] * model_channels)),
            nn.SiLU(),
            Upsample(int(channel_mult[2] * model_channels), True, dims=2, out_channels=int(channel_mult[2] * model_channels)))

        # self.div_channel = conv_nd(dims, channel_mult[2] * model_channels * 2, channel_mult[2] * model_channels, 3, padding=1)

        self.norm_pix_loss = norm_pix_loss

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.constant_(module.bias, 0)
                    nn.init.constant_(module.weight, 1.0)

        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.encoder_emb.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.encoder_emb.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.encoder_emb.proj.bias, 0)

        # Initialize (and freeze) decoder_pos_embed by sin-cos embedding:
        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], int(self.decoder_emb.num_patches ** 0.5))
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.decoder_emb.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.decoder_emb.proj.bias, 0)

        # # Initialize timestep embedding MLP:
        # nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        # nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # # Zero-out output layers:
        # nn.init.constant_(self.decoder_pred.weight, 0)
        # nn.init.constant_(self.decoder_pred.bias, 0)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.decoder_emb.patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 256, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 256))
        return x

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 *3)
        imgs: (N, 3, H, W)
        """
        p = self.decoder_emb.patch_size[0]
        h = w = int(x.shape[1] ** .5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, 256))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], 256, h * p, h * p))
        return imgs

    def random_masking(self, x, mask_ratio):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward(self, x, timesteps, ids_shuffle, ids_restore, len_keep, cond=None, context=None):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param cond: an [N] Tensor of labels, if class-conditional.
        :param context: conditioning plugged in via crossattn
        :return: an [N x C x ...] Tensor of outputs.
        """
        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        # i = 0
        h = x
        for module in self.input_blocks:
            h = module(h, emb)
            hs.append(h)

        h = self.forward_trans(h, emb, ids_shuffle, ids_restore, len_keep) + h
        h = self.middle_block(h, emb)
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, emb)
        h = h
        return self.out(h)

    def forward_trans(self, x_noise, emb, ids_shuffle, ids_restore, len_keep, cond=None):
        latent = []
        # t = self.t_embedder(t)  # (N, D)
        # t = emb

        # predictor projection
        # x_noise = self.decoder_pred2(x_noise)
        # h = cond
        # x_noise = self.decoder_emb(x_noise) + self.decoder_pos_embed
        cond = self.encoder_emb(x_noise) + self.pos_embed
        N, L, D = cond.shape  # batch, length, dim
        ids_keep = ids_shuffle[:, :len_keep]
        cond = torch.gather(cond, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # 增加memory模块
        cond = self.mem_rep(cond)
        #

        h = cond
        i = 0
        for module in self.blocks:
            h = module(h)
            # small and base
            if i != 0 and i != 3 and i != 6 and i != 9:
                latent.append(h)
            i = i + 1
        # h = self.norm(h)
        # print(x_noise.shape)
        # print(t.shape)
        # exit()
        x_noise = self.decoder_emb(x_noise) + self.decoder_pos_embed
        # h = x_noise + t.unsqueeze(1)
        h = x_noise
        for module in self.decoder_blocks:
            h = module(h, latent.pop())
        h = h
        h = self.decoder_norm(h)

        # predictor projection
        # h = self.decoder_pred(h)
        # h = self.unpatchify(h)
        h = h.permute(0, 2, 1)
        H = W = int(h.shape[2] ** .5)
        h = h.contiguous().view(h.shape[0], h.shape[1], H, W)

        h = self.decoder_up1(h)
        h = self.decoder_up2(h)
        return h

    def forward_encoder(self, cond):
        latent = []
        # t = self.t_embedder(t)  # (N, D)

        h = cond
        i = 0
        for module in self.blocks:
            h = module(h)
            if i != 1 and i != 3 and i != 5 and i != 7:
                latent.append(h)
            i = i + 1
        return latent

    def forward_decoder1(self, x_noise, t, latent):
        t = self.t_embedder(t)
        x_noise = self.decoder_emb(x_noise) + self.decoder_pos_embed
        h = x_noise + t.unsqueeze(1)
        i = 0
        for module in self.decoder_blocks:
            # h = torch.cat([x_noise, latent.pop()], dim=1)
            h = module(h, latent[len(latent) - i - 1])
            i = i + 1
        h = h
        h = self.decoder_norm(h)
        return h

    def forward_decoder2(self, x_noise, t, latent):
        t = self.t_embedder(t)
        x_noise = self.decoder_emb(x_noise) + self.decoder_pos_embed
        h = x_noise + t.unsqueeze(1)
        i = 0
        for module in self.decoder_blocks:
            # h = torch.cat([x_noise, latent.pop()], dim=1)
            h = module(h, latent[len(latent) - i - 1])
            i = i + 1
        h = h
        h = self.decoder_norm(h)

        # predictor projection
        h = self.decoder_pred(h)
        return h

# def mae_vit_base_patch16_dec512d8b(**kwargs):
#     model = MaskedAutoencoderViT(
#         patch_size=16, embed_dim=768, depth=12, num_heads=12,
#         decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
#         mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
#     return model
#
#
# def mae_vit_large_patch16_dec512d8b(**kwargs):
#     model = MaskedAutoencoderViT(
#         patch_size=16, embed_dim=1024, depth=24, num_heads=16,
#         decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
#         mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
#     return model
#
#
# def mae_vit_huge_patch14_dec512d8b(**kwargs):
#     model = MaskedAutoencoderViT(
#         patch_size=14, embed_dim=1280, depth=32, num_heads=16,
#         decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
#         mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
#     return model
#
#
# # set recommended archs
# mae_vit_base_patch16 = mae_vit_base_patch16_dec512d8b  # decoder: 512 dim, 8 blocks
# mae_vit_large_patch16 = mae_vit_large_patch16_dec512d8b  # decoder: 512 dim, 8 blocks
# mae_vit_huge_patch14 = mae_vit_huge_patch14_dec512d8b  # decoder: 512 dim, 8 blocks
