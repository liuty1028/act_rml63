"""ViT-S/14 patch inference compatible with the official DINOv2 weights."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


DINOV2_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'
PATCH_SIZE = 14
FEATURE_DIM = 384
PRETRAINED_GRID = 37


class DinoBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(FEATURE_DIM, eps=1e-6)
        self.attention = nn.MultiheadAttention(FEATURE_DIM, 6, batch_first=True)
        self.scale1 = nn.Parameter(torch.ones(FEATURE_DIM))
        self.norm2 = nn.LayerNorm(FEATURE_DIM, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(FEATURE_DIM, 4 * FEATURE_DIM), nn.GELU(),
                                 nn.Linear(4 * FEATURE_DIM, FEATURE_DIM))
        self.scale2 = nn.Parameter(torch.ones(FEATURE_DIM))

    def forward(self, tokens):
        query = self.norm1(tokens)
        attended = self.attention(query, query, query, need_weights=False)[0]
        tokens = tokens + self.scale1 * attended
        return tokens + self.scale2 * self.ffn(self.norm2(tokens))


class DinoV2Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_projection = nn.Conv2d(3, FEATURE_DIM, PATCH_SIZE, stride=PATCH_SIZE)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, FEATURE_DIM))
        self.pos_embed = nn.Parameter(torch.empty(1, 1 + PRETRAINED_GRID**2, FEATURE_DIM))
        self.blocks = nn.Sequential(*(DinoBlock() for _ in range(12)))
        self.norm = nn.LayerNorm(FEATURE_DIM, eps=1e-6)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def load_official_weights(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(f'Missing DINOv2 ViT-S/14 weights: {path}. Download {DINOV2_URL}')
        key_map = {
            'patch_embed.proj.weight': 'patch_projection.weight',
            'patch_embed.proj.bias': 'patch_projection.bias',
            'cls_token': 'cls_token', 'pos_embed': 'pos_embed',
            'norm.weight': 'norm.weight', 'norm.bias': 'norm.bias',
        }
        block_keys = {
            'norm1.weight': 'norm1.weight', 'norm1.bias': 'norm1.bias',
            'attn.qkv.weight': 'attention.in_proj_weight', 'attn.qkv.bias': 'attention.in_proj_bias',
            'attn.proj.weight': 'attention.out_proj.weight', 'attn.proj.bias': 'attention.out_proj.bias',
            'ls1.gamma': 'scale1', 'ls2.gamma': 'scale2',
            'norm2.weight': 'norm2.weight', 'norm2.bias': 'norm2.bias',
            'mlp.fc1.weight': 'ffn.0.weight', 'mlp.fc1.bias': 'ffn.0.bias',
            'mlp.fc2.weight': 'ffn.2.weight', 'mlp.fc2.bias': 'ffn.2.bias',
        }
        key_map.update({f'blocks.{index}.{source}': f'blocks.{index}.{target}'
                        for index in range(len(self.blocks)) for source, target in block_keys.items()})
        official = torch.load(path, weights_only=True, map_location='cpu')
        # The official mask token is only used with masked image inputs.
        if not isinstance(official, dict) or set(official) - {'mask_token'} != set(key_map):
            raise ValueError(f'Expected the official no-register DINOv2 ViT-S/14 state dictionary: {path}')
        self.load_state_dict({target: official[source] for source, target in key_map.items()}, strict=True)

    def forward(self, images):
        patches = self.patch_projection(images)
        batch, _, rows, columns = patches.shape
        positions = self.pos_embed
        if (rows, columns) != (PRETRAINED_GRID, PRETRAINED_GRID):
            spatial = positions[:, 1:].reshape(1, PRETRAINED_GRID, PRETRAINED_GRID, FEATURE_DIM)
            # Match the offset used for positional interpolation by the official ViT-S/14 release.
            spatial = F.interpolate(spatial.permute(0, 3, 1, 2).float(), mode='bicubic',
                                    scale_factor=((rows + 0.1) / PRETRAINED_GRID,
                                                  (columns + 0.1) / PRETRAINED_GRID),
                                    align_corners=False)
            positions = torch.cat((positions[:, :1], spatial.flatten(2).transpose(1, 2)), dim=1)
        tokens = torch.cat((self.cls_token.expand(batch, -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
        tokens = self.norm(self.blocks(tokens + positions.to(tokens.dtype)))
        return tokens[:, 1:].transpose(1, 2).reshape(batch, FEATURE_DIM, rows, columns)
