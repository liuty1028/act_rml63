"""Patch features compatible with Meta's DINOv3 ViT-S/16 checkpoint."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


PATCH_SIZE = 16
FEATURE_DIM = 384
HEADS = 6
HEAD_DIM = FEATURE_DIM // HEADS
REGISTER_COUNT = 4
PREFIX_COUNT = 1 + REGISTER_COUNT
WEIGHTS_PAGE = 'https://github.com/facebookresearch/dinov3#pretrained-models'


class AxialRoPE(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('periods', 100 ** (torch.arange(HEAD_DIM // 4, dtype=torch.float32) / (HEAD_DIM // 4)))

    def forward(self, rows, columns):
        y = (torch.arange(rows, device=self.periods.device, dtype=torch.float32) + 0.5) / rows
        x = (torch.arange(columns, device=self.periods.device, dtype=torch.float32) + 0.5) / columns
        positions = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=-1).flatten(0, 1)
        angles = (2 * math.pi * (2 * positions - 1)[..., None] / self.periods.float()).flatten(1)
        angles = angles.repeat(1, 2)
        return angles.sin(), angles.cos()


def rotate_patches(values, sin, cos):
    prefix, patches = values.split((PREFIX_COUNT, sin.shape[0]), dim=-2)
    patches = patches.float()
    first, second = patches.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat((prefix, (patches * cos + rotated * sin).to(values.dtype)), dim=-2)


class QKVProjection(nn.Linear):
    def __init__(self):
        super().__init__(FEATURE_DIM, 3 * FEATURE_DIM)
        mask = torch.ones_like(self.bias)
        mask[FEATURE_DIM:2 * FEATURE_DIM] = 0
        self.register_buffer('bias_mask', mask)

    def forward(self, tokens):
        return F.linear(tokens, self.weight, self.bias * self.bias_mask)


class PatchAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = QKVProjection()
        self.proj = nn.Linear(FEATURE_DIM, FEATURE_DIM)

    def forward(self, tokens, sin, cos):
        batch, length, _ = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind()
        attended = F.scaled_dot_product_attention(rotate_patches(query, sin, cos),
                                                   rotate_patches(key, sin, cos), value)
        return self.proj(attended.transpose(1, 2).reshape(batch, length, FEATURE_DIM))


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((FEATURE_DIM,), 1e-5))

    def forward(self, features):
        return features * self.gamma


class DinoBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(FEATURE_DIM)
        self.attn = PatchAttention()
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(FEATURE_DIM)
        self.mlp = nn.Sequential()
        self.mlp.add_module('fc1', nn.Linear(FEATURE_DIM, 4 * FEATURE_DIM))
        self.mlp.add_module('activation', nn.GELU())
        self.mlp.add_module('fc2', nn.Linear(4 * FEATURE_DIM, FEATURE_DIM))
        self.ls2 = LayerScale()

    def forward(self, tokens, sin, cos):
        tokens = tokens + self.ls1(self.attn(self.norm1(tokens), sin, cos))
        return tokens + self.ls2(self.mlp(self.norm2(tokens)))


class DinoV3Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Sequential()
        self.patch_embed.add_module('proj', nn.Conv2d(3, FEATURE_DIM, PATCH_SIZE, stride=PATCH_SIZE))
        self.cls_token = nn.Parameter(torch.empty(1, 1, FEATURE_DIM))
        self.storage_tokens = nn.Parameter(torch.empty(1, REGISTER_COUNT, FEATURE_DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, FEATURE_DIM))
        self.rope_embed = AxialRoPE()
        self.blocks = nn.ModuleList(DinoBlock() for _ in range(12))
        self.norm = nn.LayerNorm(FEATURE_DIM)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.storage_tokens, std=0.02)

    def load_official_weights(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(f'Missing DINOv3 ViT-S/16 weights: {path}. Request access at {WEIGHTS_PAGE}')
        weights = torch.load(path, weights_only=True, map_location='cpu')
        try:
            self.load_state_dict(weights, strict=True)
        except (RuntimeError, TypeError) as error:
            raise ValueError(f'Expected the official DINOv3 ViT-S/16 LVD-1689M checkpoint: {path}') from error

    def forward(self, images):
        patches = self.patch_embed(images)
        batch, _, rows, columns = patches.shape
        prefix = torch.cat((self.cls_token + 0 * self.mask_token, self.storage_tokens), dim=1)
        tokens = torch.cat((prefix.expand(batch, -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
        sin, cos = self.rope_embed(rows, columns)
        for block in self.blocks:
            tokens = block(tokens, sin, cos)
        spatial = self.norm(tokens)[:, PREFIX_COUNT:]
        return spatial.transpose(1, 2).reshape(batch, FEATURE_DIM, rows, columns)
