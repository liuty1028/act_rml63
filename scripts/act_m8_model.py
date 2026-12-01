"""RML63 ACT with DINO, wrist-scale attention and sparse decoder FFNs."""
from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACT, ACTSinusoidalPositionEmbedding2d
from lerobot.utils.constants import ACTION, OBS_STATE

from act_study_model import (
    ACTStudyConfig, ACTStudyPolicy, RGB_KEYS, StudyACT, depth_model_input, masked_mean, spatial_tokens,
)
from m8_dinov2 import DinoV2Small, PATCH_SIZE as V2_PATCH_SIZE
from m8_dinov3 import DinoV3Small, FEATURE_DIM, PATCH_SIZE as V3_PATCH_SIZE
from rml63_depth import DEPTH_KEY


FIXED_KEY, WRIST_KEY = RGB_KEYS
BACKBONES = {'dinov2_vits14': (DinoV2Small, V2_PATCH_SIZE), 'dinov3_vits16': (DinoV3Small, V3_PATCH_SIZE)}


@PreTrainedConfig.register_subclass('rml63_act_m8')
@dataclass
class ACTM8Config(ACTStudyConfig):
    chunk_size: int = 50
    n_action_steps: int = 4
    vision_backbone: str = 'dinov3_vits16'
    pretrained_backbone_weights: str | None = None
    use_depth: bool = True
    use_refiner: bool = True
    refinement_steps: int = 2
    input_mode: str = 'rgb2d'
    image_height: int = 384
    image_width: int = 512
    freeze_backbone: bool = True
    use_multiscale: bool = True
    wrist_pool_stride: int = 2
    use_moe: bool = True
    moe_experts: int = 4
    moe_top_k: int = 2
    moe_balance_weight: float = 0.01

    def __post_init__(self):
        PreTrainedConfig.__post_init__(self)
        self.validate_study_options()
        if self.vision_backbone not in BACKBONES or self.pretrained_backbone_weights is not None:
            raise ValueError('M8 needs dinov3_vits16 or dinov2_vits14 and a matching DINO weights setting')
        if self.n_obs_steps != 1 or not 0 < self.n_action_steps <= self.chunk_size:
            raise ValueError('M8 expects one observation and an execution prefix within the action chunk')
        if self.input_mode not in ('rgb2', 'rgb2d') or self.use_depth != (self.input_mode == 'rgb2d'):
            raise ValueError('M8 input_mode must be rgb2 or rgb2d and agree with use_depth')
        patch_size = BACKBONES[self.vision_backbone][1]
        if any(type(size) is not int or size < patch_size or size % patch_size
               for size in (self.image_height, self.image_width)):
            raise ValueError(f'M8 image dimensions must be positive multiples of {patch_size}')
        if any(type(value) is not bool for value in (self.freeze_backbone, self.use_multiscale, self.use_moe)):
            raise ValueError('M8 backbone, multiscale and MoE switches must be booleans')
        if type(self.wrist_pool_stride) is not int or self.wrist_pool_stride < 2:
            raise ValueError('M8 wrist_pool_stride must be an integer of at least two')
        if (type(self.moe_experts) is not int or type(self.moe_top_k) is not int
                or not 1 <= self.moe_top_k < self.moe_experts):
            raise ValueError('M8 requires 1 <= moe_top_k < moe_experts')
        if not math.isfinite(self.moe_balance_weight) or self.moe_balance_weight < 0:
            raise ValueError('M8 moe_balance_weight must be finite and nonnegative')


def depth_patch_statistics(depth, minimum, maximum, grid):
    """Summarize valid pixels in the original registered area of each RGB patch."""
    rows, columns = grid
    values, mask = depth_model_input(depth, minimum, maximum).unbind(dim=1)
    height, width = values.shape[-2:]
    if height < rows or width < columns:
        raise ValueError('Registered depth must cover the wrist patch grid')
    y_edges = torch.arange(rows + 1, device=depth.device) * height // rows
    x_edges = torch.arange(columns + 1, device=depth.device) * width // columns
    y = y_edges[:-1, None] + torch.arange(math.ceil(height / rows), device=depth.device)
    x = x_edges[:-1, None] + torch.arange(math.ceil(width / columns), device=depth.device)
    area = (y[:, None, :, None] < y_edges[1:, None, None, None])
    area = area & (x[None, :, None, :] < x_edges[None, 1:, None, None])
    coords = (y[:, None, :, None].clamp_max(height - 1), x[None, :, None, :].clamp_max(width - 1))
    valid = (mask[:, coords[0], coords[1]].bool() & area).flatten(-2)
    distances = values[:, coords[0], coords[1]].flatten(-2)
    ordered = distances.masked_fill(~valid, torch.inf).sort(dim=-1).values
    count = valid.sum(dim=-1)
    last = (count - 1).clamp_min(0)
    rank = last[..., None] * depth.new_tensor((0.5, 0.25), dtype=torch.float32)
    lower = ordered.gather(-1, rank.floor().long())
    upper = ordered.gather(-1, rank.ceil().long())
    observed = count[..., None] > 0
    percentiles = torch.lerp(torch.where(observed, lower, 0), torch.where(observed, upper, 0), rank.frac())
    coverage = count / area.sum(dim=(-2, -1))
    return torch.cat((percentiles, coverage[..., None]), dim=-1)


def feedforward(config):
    return nn.Sequential(nn.Linear(config.dim_model, config.dim_feedforward), nn.ReLU(),
                         nn.Dropout(config.dropout), nn.Linear(config.dim_feedforward, config.dim_model))


class SparseFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = nn.Linear(config.dim_model, config.moe_experts)
        self.experts = nn.ModuleList(feedforward(config) for _ in range(config.moe_experts))
        self.top_k = config.moe_top_k

    def forward(self, tokens, is_pad):
        shape = tokens.shape
        tokens = tokens.flatten(0, 1)
        logits = self.router(tokens).float()
        selected_logits, selected = logits.topk(self.top_k, dim=-1)
        probabilities = logits.softmax(dim=-1)
        weights = (probabilities.gather(1, selected) if self.top_k == 1 else selected_logits.softmax(dim=-1))
        result = torch.zeros_like(tokens)
        for expert_index, expert in enumerate(self.experts):
            rows, slots = torch.where(selected == expert_index)
            expert_output = expert(tokens.index_select(0, rows))
            weighted = expert_output * weights[rows, slots, None].to(expert_output.dtype)
            result.index_add_(0, rows, weighted.to(result.dtype))

        balance = logits.new_zeros(())
        if is_pad is not None:
            valid = (~is_pad.transpose(0, 1)).reshape(-1, 1)
            denominator = valid.sum().clamp_min(1)
            hard = F.one_hot(selected, num_classes=len(self.experts)).float().mean(dim=1)
            frequency = (hard * valid).sum(dim=0) / denominator
            probability = (probabilities * valid).sum(dim=0) / denominator
            balance = len(self.experts) * (frequency * probability).sum()
        return result.reshape(shape), balance


class M8DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attentions = nn.ModuleList(
            nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)
            for _ in range(2 + config.use_multiscale)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(config.dim_model) for _ in range(len(self.attentions) + 1))
        self.ffn = SparseFFN(config) if config.use_moe else feedforward(config)
        self.dropout = nn.Dropout(config.dropout)
        self.pre_norm = config.pre_norm

    def attention(self, index, tokens, query_pos, memory=None, memory_pos=None):
        norm = self.norms[index]
        query = norm(tokens) if self.pre_norm else tokens
        if memory is None:
            memory, memory_pos = query, query_pos
        update = self.attentions[index](query + query_pos, memory + memory_pos, memory, need_weights=False)[0]
        output = tokens + self.dropout(update)
        return output if self.pre_norm else norm(output)

    def forward(self, tokens, query_pos, memory, memory_pos, wrist, wrist_pos, is_pad):
        tokens = self.attention(0, tokens, query_pos)
        tokens = self.attention(1, tokens, query_pos, memory, memory_pos)
        if wrist is not None:
            tokens = self.attention(2, tokens, query_pos, wrist, wrist_pos)
        norm = self.norms[-1]
        values = norm(tokens) if self.pre_norm else tokens
        if isinstance(self.ffn, SparseFFN):
            update, balance = self.ffn(values, is_pad)
        else:
            update, balance = self.ffn(values), values.new_zeros(())
        output = tokens + self.dropout(update)
        return (output if self.pre_norm else norm(output)), balance


class M8Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(M8DecoderLayer(config) for _ in range(config.n_decoder_layers))
        self.norm = nn.LayerNorm(config.dim_model)

    def forward(self, tokens, query_pos, memory, memory_pos, wrist, wrist_pos, is_pad):
        balance = tokens.new_zeros((), dtype=torch.float32)
        for layer in self.layers:
            tokens, loss = layer(tokens, query_pos, memory, memory_pos, wrist, wrist_pos, is_pad)
            balance = balance + loss
        return self.norm(tokens), balance / len(self.layers)


class OutputOnlyAttention(nn.MultiheadAttention):
    """Default to SDPA because ACT uses the attention output alone."""

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        return super().forward(query, key, value, key_padding_mask=key_padding_mask,
                               need_weights=need_weights, attn_mask=attn_mask,
                               average_attn_weights=average_attn_weights, is_causal=is_causal)


class M8ACT(StudyACT):
    def __init__(self, config):
        # Reuse LeRobot's policy and CVAE encoder without constructing its ResNet.
        ACT.__init__(self, replace(config, input_features={OBS_STATE: config.robot_state_feature}))
        self.config = config
        if config.vision_backbone == 'dinov3_vits16':
            for layer in self.encoder.layers:
                layer.self_attn = OutputOnlyAttention(config.dim_model, config.n_heads, dropout=config.dropout)
        self.backbone = BACKBONES[config.vision_backbone][0]()
        self.encoder_img_feat_input_proj = nn.Conv2d(FEATURE_DIM, config.dim_model, 1)
        self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)
        self.camera_pos = nn.Embedding(2, config.dim_model)
        self.decoder = M8Decoder(config)
        if config.use_depth:
            self.depth_projection = nn.Sequential(nn.Linear(3, config.dim_model), nn.SiLU(),
                                                  nn.Linear(config.dim_model, config.dim_model))
        self._reset_parameters()
        if config.freeze_backbone:
            self.backbone.eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze_backbone:
            self.backbone.eval()
        return self

    def encode_observation(self, batch):
        wrist_rgb = batch[WRIST_KEY]
        fixed_rgb = batch[FIXED_KEY]
        images = F.interpolate(torch.cat((fixed_rgb, wrist_rgb)),
                               size=(self.config.image_height, self.config.image_width),
                               mode='bilinear', align_corners=False, antialias=True)
        grids = self.encoder_img_feat_input_proj(self.backbone(images))
        fixed, wrist = grids.chunk(2, dim=0)
        if self.config.use_depth:
            raw = batch[DEPTH_KEY]
            if raw.shape[0] != wrist_rgb.shape[0] or raw.shape[-2:] != wrist_rgb.shape[-2:]:
                raise ValueError('Expected depth registered to the original wrist RGB pixels')
            stats = depth_patch_statistics(raw, self.config.depth_min_m, self.config.depth_max_m, wrist.shape[-2:])
            depth_delta = self.depth_projection(stats) * stats[..., -1:].to(wrist.dtype)
            wrist = wrist + depth_delta.permute(0, 3, 1, 2).to(wrist.dtype)
        state = self.encoder_robot_state_input_proj(batch[OBS_STATE])
        condition = torch.cat((state, fixed.mean(dim=(-2, -1)), wrist.mean(dim=(-2, -1))), dim=-1)

        def positions(grid, camera):
            camera_position = self.camera_pos.weight[camera].to(grid.dtype)
            return spatial_tokens(self.encoder_cam_feat_pos_embed(grid)).to(grid.dtype) + camera_position

        local, local_pos = None, None
        if self.config.use_multiscale:
            local, local_pos = spatial_tokens(wrist), positions(wrist, 1)
            stride = self.config.wrist_pool_stride
            wrist = F.avg_pool2d(wrist, stride, stride, ceil_mode=True)
        tokens = torch.cat((state.unsqueeze(0), spatial_tokens(fixed), spatial_tokens(wrist)))
        state_pos = self.encoder_1d_feature_pos_embed.weight[1].view(1, 1, -1).to(state.dtype)
        pos = torch.cat((state_pos, positions(fixed, 0), positions(wrist, 1)))
        return tokens, pos, condition, local, local_pos

    def decode_with_routing(self, observation, latent, is_pad=None):
        tokens, positions, _, wrist, wrist_pos = observation
        latent_token = self.encoder_latent_input_proj(latent).unsqueeze(0)
        latent_pos = self.encoder_1d_feature_pos_embed.weight[0].view(1, 1, -1).to(positions.dtype)
        positions = torch.cat((latent_pos, positions))
        memory = self.encoder(torch.cat((latent_token, tokens)), pos_embed=positions)
        queries = memory.new_zeros((self.config.chunk_size, *memory.shape[1:]))
        query_pos = self.decoder_pos_embed.weight.unsqueeze(1).to(queries.dtype)
        decoded, balance = self.decoder(queries, query_pos, memory, positions, wrist, wrist_pos, is_pad)
        return self.action_head(decoded.transpose(0, 1)), balance

    def decode(self, observation, latent):
        return self.decode_with_routing(observation, latent)[0]


class ACTM8Policy(ACTStudyPolicy):
    config_class = ACTM8Config
    name = 'rml63_act_m8'
    model_class = M8ACT

    def refiner_condition_dim(self, config):
        return 3 * config.dim_model

    def act_loss(self, batch, observation, *, include_grad=True):
        with torch.set_grad_enabled(torch.is_grad_enabled() and include_grad):
            if self.config.use_vae:
                latent, kl = self.model.posterior(batch)
            else:
                state = batch[OBS_STATE]
                latent, kl = state.new_zeros((state.shape[0], self.config.latent_dim)), state.new_zeros(())
            padding = batch['action_is_pad']
            predicted, balance = self.model.decode_with_routing(observation, latent, padding)
            l1 = masked_mean((predicted - batch[ACTION]).abs(), padding)
            loss = l1 + self.config.kl_weight * kl + self.config.moe_balance_weight * balance
            return predicted, {'act': loss, 'l1': l1, 'kl': kl, 'moe_balance': balance}
