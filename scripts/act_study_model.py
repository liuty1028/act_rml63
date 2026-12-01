"""LeRobot ACT extensions for the RML63 depth and flow-matching ablations."""
from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACT, ACTPolicy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from rml63_depth import DEPTH_KEY, depth_model_input as physical_depth_input

RGB_KEYS = ('observation.images.fixed', 'observation.images.wrist')
ACTION_NAMES = (*[f'joint_{i}_deg' for i in range(1, 7)], 'gripper_raw')
ARM_DIM = 6


@PreTrainedConfig.register_subclass('rml63_act_study')
@dataclass
class ACTStudyConfig(ACTConfig):
    use_depth: bool = False
    depth_min_m: float = 0.15
    depth_max_m: float = 1.50
    use_refiner: bool = False
    refinement_steps: int = 0
    refiner_lr: float = 1e-4
    refiner_hidden_dim: int = 128

    def __post_init__(self):
        super().__post_init__()
        self.validate_study_options()

    def validate_study_options(self):
        if not (0 < self.depth_min_m < self.depth_max_m < math.inf):
            raise ValueError('Expected a finite, positive, increasing depth range in meters')
        if self.temporal_ensemble_coeff is not None:
            raise ValueError('The study uses fixed-prefix replanning')
        if self.refinement_steps < 0 or (self.refinement_steps and not self.use_refiner):
            raise ValueError('Positive refinement steps require a refiner')
        if self.refiner_hidden_dim < 1:
            raise ValueError('Refiner hidden dimension must be positive')

    def validate_features(self):
        super().validate_features()
        if (tuple(self.image_features) != RGB_KEYS or self.robot_state_feature is None
                or self.robot_state_feature.shape != (7,) or self.action_feature is None
                or self.action_feature.shape != (7,)):
            raise ValueError('Expected ordered fixed/wrist RGB, 7-D state and 7-D action')


def depth_model_input(depth, minimum_m, maximum_m):
    """Match the converter's distance and mask contract for meter-valued depth."""
    if depth.ndim != 4 or depth.shape[1] != 1:
        raise ValueError('Expected physical depth [B,1,H,W] in meters')
    return physical_depth_input(depth, minimum_m=minimum_m, maximum_m=maximum_m)


def spatial_tokens(grid):
    return grid.flatten(2).permute(2, 0, 1)


@contextmanager
def evaluation_mode(module):
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


class StudyACT(ACT):
    """Use LeRobot ACT layers with separate observation and latent passes."""

    def __init__(self, config):
        super().__init__(config)
        if config.use_depth:
            layers = []
            for channels_in, channels_out in ((2, 32), (32, 64), (64, 128)):
                layers.extend((nn.Conv2d(channels_in, channels_out, 3, stride=2, padding=1),
                               nn.GroupNorm(8, channels_out), nn.SiLU()))
            self.depth_encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 4)),
                                               nn.Conv2d(128, config.dim_model, 1))
            self.depth_embedding = nn.Parameter(torch.zeros(config.dim_model))

    def encode_observation(self, batch):
        state = self.encoder_robot_state_input_proj(batch[OBS_STATE])
        tokens = [state.unsqueeze(0)]
        positions = [self.encoder_1d_feature_pos_embed.weight[1].view(1, 1, -1)]
        pools = [state]
        for key in RGB_KEYS:
            grid = self.backbone(batch[key])['feature_map']
            positions.append(spatial_tokens(self.encoder_cam_feat_pos_embed(grid)).to(grid.dtype))
            features = spatial_tokens(self.encoder_img_feat_input_proj(grid))
            tokens.append(features)
            pools.append(features.mean(dim=0))
        if self.config.use_depth:
            depth = depth_model_input(batch[DEPTH_KEY], self.config.depth_min_m, self.config.depth_max_m)
            grid = self.depth_encoder(depth)
            positions.append(spatial_tokens(self.encoder_cam_feat_pos_embed(grid)).to(grid.dtype))
            features = spatial_tokens(grid) + self.depth_embedding.to(grid.dtype)
            tokens.append(features)
            pools.append(features.mean(dim=0))
        return torch.cat(tokens), torch.cat(positions), torch.cat(pools, dim=-1)

    def posterior(self, batch):
        state = batch[OBS_STATE]
        cls = self.vae_encoder_cls_embed.weight.expand(state.shape[0], 1, -1)
        state_token = self.vae_encoder_robot_state_input_proj(state).unsqueeze(1)
        action_token = self.vae_encoder_action_input_proj(batch[ACTION])
        tokens = torch.cat((cls, state_token, action_token), dim=1)
        mask = F.pad(batch['action_is_pad'], (2, 0), value=False)
        pooled = self.vae_encoder(tokens.transpose(0, 1), self.vae_encoder_pos_enc.transpose(0, 1),
                                  key_padding_mask=mask)[0]
        mean, log_variance = self.vae_encoder_latent_output_proj(pooled).chunk(2, dim=-1)
        latent = mean + (0.5 * log_variance).exp() * torch.randn_like(mean)
        mean, log_variance = mean.float(), log_variance.float()
        kl = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).sum(dim=-1).mean()
        return latent, kl

    def decode(self, observation, latent):
        tokens, positions, _ = observation
        latent_token = self.encoder_latent_input_proj(latent).unsqueeze(0)
        latent_pos = self.encoder_1d_feature_pos_embed.weight[0].view(1, 1, -1)
        tokens = torch.cat((latent_token, tokens))
        positions = torch.cat((latent_pos, positions))
        memory = self.encoder(tokens, pos_embed=positions)
        queries = memory.new_zeros((self.config.chunk_size, *memory.shape[1:]))
        decoded = self.decoder(queries, memory, encoder_pos_embed=positions,
                               decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1))
        return self.action_head(decoded.transpose(0, 1))

    def proposal(self, observation):
        latent = observation[0].new_zeros((observation[0].shape[1], self.config.latent_dim))
        # Eval mode turns off transformer dropout and still permits gradients in joint training.
        with evaluation_mode(self):
            return self.decode(observation, latent)


class CausalBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3)
        self.norm = nn.LayerNorm(channels)

    def forward(self, values):
        filtered = self.conv(F.pad(values.transpose(1, 2), (2, 0))).transpose(1, 2)
        return values + F.silu(self.norm(filtered))


class FlowRefiner(nn.Module):
    def __init__(self, condition_dim, hidden=128):
        super().__init__()
        self.condition = nn.Linear(condition_dim, hidden)
        self.time = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 16))
        self.input = nn.Linear(ARM_DIM + 7 + 16 + hidden, hidden)
        self.blocks = nn.Sequential(*(CausalBlock(hidden) for _ in range(3)))
        self.output = nn.Linear(hidden, ARM_DIM)

    def forward(self, candidate, proposal, condition, time):
        condition = self.condition(condition).unsqueeze(1).expand(-1, proposal.shape[1], -1)
        time = self.time(time.reshape(-1, 1)).unsqueeze(1).expand(-1, proposal.shape[1], -1)
        values = self.input(torch.cat((candidate, proposal, condition, time), dim=-1))
        return self.output(self.blocks(values))


def masked_mean(values, is_pad):
    valid = ~is_pad.unsqueeze(-1)
    return values.masked_fill(~valid, 0).sum() / (valid.sum() * values.shape[-1]).clamp_min(1)


def flow_matching_loss(refiner, proposal, target, condition, is_pad, time):
    proposal = proposal.float()
    start = proposal[..., :ARM_DIM]
    velocity = target[..., :ARM_DIM] - start
    candidate = start + time[:, None, None] * velocity
    predicted = refiner(candidate, proposal, condition, time)
    return masked_mean((predicted.float() - velocity).square(), is_pad)


def integrate_flow(refiner, proposal, condition, steps):
    if steps == 0:
        return proposal
    arm = proposal[..., :ARM_DIM]
    for step in range(steps):
        time = proposal.new_full((proposal.shape[0],), step / steps)
        arm = arm + refiner(arm, proposal, condition, time).float() / steps
    return torch.cat((arm, proposal[..., ARM_DIM:]), dim=-1)


class ACTStudyPolicy(ACTPolicy):
    config_class = ACTStudyConfig
    name = 'rml63_act_study'
    model_class = StudyACT

    def __init__(self, config, **kwargs):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.model = self.model_class(config)
        self.refiner = None
        if config.use_refiner:
            self.refiner = FlowRefiner(self.refiner_condition_dim(config), hidden=config.refiner_hidden_dim)
        self.reset()

    def refiner_condition_dim(self, config):
        return config.dim_model * (4 if config.use_depth else 3)

    def loss_terms(self, batch, *, warmup=False, include_flow=True):
        if warmup:
            if self.refiner is None:
                raise ValueError('Warmup requires a refiner')
            with torch.no_grad():
                observation = self.model.encode_observation(batch)
                proposal = self.model.proposal(observation)
            _, terms = self.act_loss(batch, observation, include_grad=False)
        else:
            observation = self.model.encode_observation(batch)
            _, terms = self.act_loss(batch, observation)
            if self.refiner is not None and include_flow:
                proposal = self.model.proposal(observation)
        if self.refiner is not None and include_flow:
            time = torch.rand(proposal.shape[0], device=proposal.device, dtype=torch.float32)
            terms['flow'] = flow_matching_loss(self.refiner, proposal, batch[ACTION], observation[2],
                                               batch['action_is_pad'], time)
        return terms

    def act_loss(self, batch, observation, *, include_grad=True):
        with torch.set_grad_enabled(torch.is_grad_enabled() and include_grad):
            if self.config.use_vae:
                latent, kl = self.model.posterior(batch)
                predicted = self.model.decode(observation, latent)
            else:
                predicted = self.model.proposal(observation)
                kl = predicted.new_zeros(())
            l1 = masked_mean((predicted - batch[ACTION]).abs(), batch['action_is_pad'])
            return predicted, {'act': l1 + self.config.kl_weight * kl, 'l1': l1, 'kl': kl}

    def forward(self, batch):
        terms = self.loss_terms(batch)
        loss = terms['act'] + terms.get('flow', 0)
        return loss, {key: value.detach().item() for key, value in terms.items()}

    @torch.no_grad()
    def predict_action_chunk(self, batch, *, refinement_steps=None):
        self.eval()
        steps = self.config.refinement_steps if refinement_steps is None else refinement_steps
        if type(steps) is not int or steps < 0 or (steps and self.refiner is None):
            raise ValueError('Refinement steps must be nonnegative and require a refiner when positive')
        observation = self.model.encode_observation(batch)
        proposal = self.model.proposal(observation).float()
        return integrate_flow(self.refiner, proposal, observation[2], steps)
