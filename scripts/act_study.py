#!/usr/bin/env python3
"""Train and replay RML63 ACT policies on local LeRobot data."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features

from act_m8_model import ACTM8Config, ACTM8Policy
from act_study_model import ACTION_NAMES, ARM_DIM, DEPTH_KEY, RGB_KEYS, ACTStudyConfig, ACTStudyPolicy
from dataset_utils import validate_split
from project_config import (
    ACT_HYPERPARAMETERS, DEFAULT_STUDY_CONFIG, M8_MODEL_FIELDS, STUDY_TRAINING_DEFAULTS, load_study_config,
    resolve_path, validate_device,
)
from rml63_depth import ALIGNMENT_VERSION

def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_payload(root, expected):
    payload = sorted(path.relative_to(root).as_posix()
                     for folder in ('data', 'videos', 'images')
                     for path in (root / folder).rglob('*') if path.is_file())
    require(payload, 'Dataset has no payload')
    if expected is not None:
        require(set(payload) == set(expected), 'Prepared dataset payload file list changed')
    metadata = sorted(path.relative_to(root).as_posix() for path in (root / 'meta').rglob('*.parquet'))
    digest = hashlib.sha256()
    for relative in payload + metadata:
        content = file_hash(root / relative)
        if expected is not None and relative in expected:
            require(content == expected[relative], f'Prepared dataset payload changed: {relative}')
        digest.update(f'{relative}\0{content}\n'.encode())
    return digest.hexdigest()


def model_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_settings(args):
    settings, modes = load_study_config(args.config)
    options = modes['run' if args.operation == 'train' else 'replay']
    explicit_parent = getattr(args, 'parent_checkpoint', None)
    for name, value in options.items():
        if name not in ('device', 'precision') and getattr(args, name, None) is None:
            setattr(args, name, value)
    if args.operation == 'train':
        if args.resume and explicit_parent is None:
            args.parent_checkpoint = None
        require(args.output is not None, 'Set run.output or pass --output')
    else:
        require(args.checkpoint is not None and args.report is not None, 'Set replay.checkpoint and replay.report')
    for key in ('dataset', 'split_file', 'device'):
        value = getattr(args, key, None) or options.get(key)
        if value is not None:
            settings[key] = str(value)
    has_refiner = settings['group'] == 'm8' or bool(settings.get('parent_group'))
    steps = settings['refinement_steps']
    require(type(steps) is int and (steps > 0 if has_refiner else steps == 0), 'Invalid default number of refinement steps')
    for key in ('chunk_size', 'execution_steps', 'batch_size', 'steps', 'warmup_steps', 'save_every'):
        require(type(settings[key]) is int and settings[key] > 0, f'{key} must be a positive integer')
    require(settings['execution_steps'] <= settings['chunk_size'], 'Execution steps exceed the prediction horizon')
    validate_device(settings['device'])
    precision = (args.precision or options.get('precision')
                 or ('no' if settings['device'] == 'cpu' else settings['mixed_precision']))
    require(precision in {'no', 'bf16'}, 'Precision must be bf16 or no')
    settings['mixed_precision'] = precision
    if args.operation == 'train' and getattr(args, 'batch_size', None) is not None:
        require(args.batch_size > 0, '--batch-size must be positive')
        settings['batch_size'] = args.batch_size
    for key in ('act_lr', 'backbone_lr', 'refiner_lr', 'grad_clip_norm', 'kl_weight'):
        value = settings[key]
        require(type(value) in (int, float) and math.isfinite(value) and (value >= 0 if key == 'kl_weight' else value > 0),
                f'Invalid {key}')
    require(type(settings['refiner_hidden_dim']) is int and settings['refiner_hidden_dim'] > 0,
            'refiner_hidden_dim must be a positive integer')
    return settings


def configure_device(settings):
    device = torch.device(settings['device'])
    if device.type == 'cpu':
        require(settings['mixed_precision'] == 'no', 'Use --precision no on CPU')
        torch.set_num_threads(4)
        return
    require(torch.cuda.is_available(), 'CUDA requested but no CUDA device is visible in this process')
    index = device.index if device.index is not None else torch.cuda.current_device()
    require(index < torch.cuda.device_count(), f'CUDA device index {index} is unavailable')
    torch.cuda.set_device(index)
    if settings['mixed_precision'] == 'bf16':
        require(torch.cuda.is_bf16_supported(including_emulation=False), 'Native CUDA BF16 is unavailable; use --precision no')
    torch.set_float32_matmul_precision('high')


def autocast(settings):
    if settings['mixed_precision'] == 'bf16':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def open_data(settings, selection='train', episode=None):
    root = resolve_path(settings['dataset'])
    info = read_json(root / 'meta/info.json')
    conversion = read_json(root / 'conversion_report.json')
    require(conversion.get('alignment_version') == ALIGNMENT_VERSION,
            'Reconvert the RGB-D data using the observation-ready action alignment')
    split_path = settings['split_file']
    expected_payload = None
    if split_path:
        split_path = resolve_path(split_path)
        split = read_json(split_path)
        train, test = validate_split(split)
        require((split_path.parent / split['dataset_root']).resolve() == root, 'Split points to a different dataset root')
        require(split['repo_id'] == settings['repo_id'], 'Split repo ID differs from the study configuration')
        require(split['total_episodes'] == info['total_episodes'] and split['total_frames'] == info['total_frames'],
                'Split counts differ from the dataset metadata')
        require(split['train_stats_sha256'] == file_hash(root / 'meta/stats.json'), 'Training statistics have changed')
        expected_payload = split.get('payload_sha256')
        require(isinstance(expected_payload, dict) and expected_payload,
                'Prepared split must include payload hashes')
        validation = split.get('validation_episode_indices', [])
        require(isinstance(validation, list) and all(type(index) is int for index in validation)
                and len(validation) == len(set(validation)) and set(validation) < set(test),
                'Validation indices must be a unique proper subset of the held-out episode indices')
        episodes = {'train': train, 'validation': validation,
                    'test': [index for index in test if index not in validation]}[selection]
        scope = 'training episodes only'
    else:
        require(info['total_episodes'] == 1 and selection == 'train',
                'Single-episode smoke mode requires one episode. Use a prepared split for other datasets')
        episodes = [0]
        scope = 'single-episode smoke only'
    features = info['features']
    for key in RGB_KEYS:
        feature = features.get(key, {})
        require(feature.get('dtype') in {'video', 'image'} and feature.get('shape', [0])[-1] == 3
                and not feature.get('info', {}).get('is_depth_map'), f'Missing RGB camera {key}')
    for key in (ACTION, OBS_STATE):
        feature = features.get(key, {})
        require(feature.get('shape') == [7] and tuple(feature.get('names', [])) == ACTION_NAMES,
                f'{key} must contain the ordered six degree-valued joints and raw gripper')
    # M0–M3 use the same RGB-D backing data; M8 also accepts a pure RGB dataset in rgb2 mode.
    if settings['group'] != 'm8' or settings['use_depth']:
        depth = features.get(DEPTH_KEY, {})
        require(depth.get('dtype') in {'image', 'video'} and depth.get('shape', [0])[-1] == 1
                and depth.get('info', {}).get('is_depth_map') is True, f'Missing physical depth field {DEPTH_KEY}')
    identity = {
        'repo_id': settings['repo_id'], 'info_sha256': file_hash(root / 'meta/info.json'),
        'stats_sha256': file_hash(root / 'meta/stats.json'), 'normalization_scope': scope,
        'split_sha256': file_hash(split_path) if split_path else None,
        'payload_sha256': verify_payload(root, expected_payload),
        'alignment_version': ALIGNMENT_VERSION,
    }
    manifest = root / 'source_manifest.json'
    identity['source_manifest_sha256'] = file_hash(manifest)
    if episode is not None:
        require(episode in episodes, f'Episode {episode} is outside the {selection} selection')
        episodes = [episode]
    dataset = LeRobotDataset(settings['repo_id'], root=root, episodes=episodes,
                             video_backend=settings['video_backend'], depth_output_unit='m',
                             delta_timestamps={ACTION: [i / info['fps'] for i in range(settings['chunk_size'])]})
    return dataset, identity


def make_config(settings, dataset):
    features = dataset_to_policy_features(dataset.meta.features)
    kwargs = {name: settings[name] for name in (*ACT_HYPERPARAMETERS, 'device', 'chunk_size', 'vision_backbone',
                                                 'pretrained_backbone_weights', 'kl_weight')}
    kwargs.update(input_features={key: features[key] for key in (*RGB_KEYS, OBS_STATE)},
                  output_features={ACTION: features[ACTION]}, n_action_steps=settings['execution_steps'],
                  optimizer_lr=settings['act_lr'], optimizer_lr_backbone=settings['backbone_lr'], push_to_hub=False)
    m8 = settings['group'] == 'm8'
    cls = ACTM8Config if m8 else ACTStudyConfig
    model_options = {key: settings[key] for key in M8_MODEL_FIELDS} if m8 else {}
    return cls(**kwargs, **model_options, use_depth=settings['use_depth'], depth_min_m=settings['depth_min_m'],
               depth_max_m=settings['depth_max_m'], use_refiner=m8 or bool(settings.get('parent_group')),
               refinement_steps=settings['refinement_steps'], refiner_lr=settings['refiner_lr'],
               refiner_hidden_dim=settings['refiner_hidden_dim'])


def processor_stats(dataset):
    stats = deepcopy({key: dataset.meta.stats[key] for key in (*RGB_KEYS, OBS_STATE, ACTION)})
    for key in RGB_KEYS:
        stats[key].update({name: np.asarray(values, dtype=np.float32) for name, values in IMAGENET_STATS.items()})
    return stats


def policy_class(config):
    if isinstance(config, ACTM8Config):
        return ACTM8Policy
    return ACTStudyPolicy if isinstance(config, ACTStudyConfig) else ACTPolicy


def restore_policy(checkpoint, device):
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    config.device = device
    config.pretrained_backbone_weights = None
    policy = policy_class(config).from_pretrained(checkpoint, config=config, local_files_only=True, strict=True)
    requested = torch.device(device)
    loaded = next(policy.parameters()).device
    require(loaded.type == requested.type and (requested.index is None or loaded.index == requested.index),
            f'Checkpoint loaded on {loaded}, expected {requested}')
    pre, post = make_pre_post_processors(
        config, pretrained_path=checkpoint,
        preprocessor_overrides={'device_processor': {'device': device}, 'normalizer_processor': {'device': device}},
        postprocessor_overrides={'device_processor': {'device': 'cpu'}},
    )
    return policy, pre, post


def compare_settings(saved, current):
    # Paths are allowed to move when their dataset and split fingerprints agree.
    # The checkpoint already contains the initialized backbone and its provenance.
    ignored = {'dataset', 'split_file', 'dinov2_weights', 'dinov3_weights', 'steps', 'save_every'}
    for key in current.keys() - ignored:
        default = 'no' if key == 'mixed_precision' else STUDY_TRAINING_DEFAULTS.get(key)
        require(current[key] == saved.get(key, default),
                f'Resume configuration differs at {key}')


def initialize_parent(policy, parent_path, settings, identity):
    parent = read_json(parent_path.parent / 'study_state.json')
    require(parent['group'] == settings['parent_group'] and parent['phase'] == 'base' and parent['phase_complete'],
            f'Initialize from a completed {settings["parent_group"]} base checkpoint')
    require(parent['dataset'] == identity, 'Parent must use the same data and normalization statistics')
    architecture = ('use_depth', 'chunk_size', 'execution_steps', 'vision_backbone', 'depth_min_m', 'depth_max_m',
                    'pre_norm', 'dim_model', 'n_heads', 'dim_feedforward', 'n_encoder_layers', 'n_decoder_layers',
                    'use_vae', 'latent_dim', 'n_vae_encoder_layers')
    for key in architecture:
        require(settings[key] == parent['settings'].get(key, STUDY_TRAINING_DEFAULTS.get(key)),
                f'Parent architecture differs at {key}')
    parent_policy, _, _ = restore_policy(parent_path, settings['device'])
    policy.model.load_state_dict(parent_policy.model.state_dict(), strict=True)
    return {'group': parent['group'], 'sha256': file_hash(parent_path / 'model.safetensors'),
            'checkpoint': str(parent_path)}


def phase_optimizer(policy, settings, phase):
    policy.zero_grad(set_to_none=True)
    policy.train()
    frozen = phase == 'warmup'
    policy.model.requires_grad_(not frozen)
    policy.model.train(not frozen)
    groups = []
    refiner = getattr(policy, 'refiner', None)
    if getattr(policy.config, 'freeze_backbone', False):
        policy.model.backbone.eval().requires_grad_(False)
    if not frozen:
        if refiner is None:
            groups.extend(policy.get_optim_params())
        else:
            groups.append({'params': [p for name, p in policy.model.named_parameters()
                                      if p.requires_grad and not name.startswith('backbone.')]})
            backbone = [p for p in policy.model.backbone.parameters() if p.requires_grad]
            if backbone:
                groups.append({'params': backbone, 'lr': settings['backbone_lr']})
    if refiner is not None:
        refiner.requires_grad_(phase != 'base')
        if phase != 'base':
            groups.append({'params': refiner.parameters(), 'lr': settings['refiner_lr']})
    return torch.optim.AdamW(groups, lr=settings['act_lr'], weight_decay=policy.config.optimizer_weight_decay,
                             fused=policy.config.device.startswith('cuda'))


def check_gradient(loss, parameter, label):
    gradient, = torch.autograd.grad(loss, parameter, retain_graph=True)
    require(bool(torch.isfinite(gradient).all() and gradient.abs().sum() > 0), f'Invalid {label} gradient')


def save_checkpoint(output, policy, pre, post, optimizer, sampler, state):
    destination = output / f'{state["phase"]}-{state["step"]:06d}'
    with tempfile.TemporaryDirectory(prefix='.checkpoint-', dir=output) as temporary:
        staging = Path(temporary) / 'checkpoint'
        model_dir = staging / 'pretrained_model'
        policy.save_pretrained(model_dir)
        pre.save_pretrained(model_dir)
        post.save_pretrained(model_dir)
        write_json(staging / 'study_state.json', state)
        torch.save({'optimizer': optimizer.state_dict(), 'sampler': sampler.get_state(),
                    'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state_all() if policy.config.device.startswith('cuda') else []},
                   staging / 'training_state.pt')
        require(not destination.exists(), f'Checkpoint already exists: {destination}')
        staging.rename(destination)
    return destination / 'pretrained_model'


def train(args, settings):
    dataset, identity = open_data(settings)
    output = resolve_path(args.output)
    torch.manual_seed(settings['seed'])
    sampler = torch.Generator().manual_seed(settings['seed'])
    resume = resolve_path(args.resume) if args.resume else None
    previous = None
    previous_weights = None
    phase_scales = None
    warmup_sums = {'act': 0.0, 'flow': 0.0}
    parent = None
    m8 = settings['group'] == 'm8'
    has_parent = bool(settings.get('parent_group'))
    has_refiner = m8 or has_parent
    backbone_sha256 = None
    require(not (resume and args.parent_checkpoint), 'Choose resume or parent initialization')
    require(not m8 or args.parent_checkpoint is None, 'M8 trains its own base before flow matching')
    if resume:
        previous = read_json(resume.parent / 'study_state.json')
        require(previous['group'] == settings['group'] and previous['dataset'] == identity,
                'Resume requires the same group and dataset')
        compare_settings(previous['settings'], settings)
        backbone_sha256 = previous.get('backbone_sha256')
        policy, pre, post = restore_policy(resume, settings['device'])
        previous_weights = torch.load(resume.parent / 'training_state.pt', map_location='cpu', weights_only=True)
        sampler.set_state(previous_weights['sampler'])
        torch.set_rng_state(previous_weights['torch_rng'])
        if previous_weights['cuda_rng']:
            torch.cuda.set_rng_state_all(previous_weights['cuda_rng'])
        phase_scales, warmup_sums, parent = previous['loss_scales'], previous['warmup_sums'], previous['parent']
    else:
        config = make_config(settings, dataset)
        policy = policy_class(config)(config)
        if m8:
            weights_key = 'dinov3_weights' if config.vision_backbone == 'dinov3_vits16' else 'dinov2_weights'
            if settings[weights_key] is not None:
                weights = resolve_path(settings[weights_key])
                policy.model.backbone.load_official_weights(weights)
                backbone_sha256 = file_hash(weights)
            else:
                print(f'M8 is using randomly initialized {config.vision_backbone} weights', flush=True)
        policy.to(settings['device'])
        pre, post = make_act_pre_post_processors(config, dataset_stats=processor_stats(dataset))
        require(bool(args.parent_checkpoint) == has_parent, 'An M2/M3 run needs its M0/M1 parent checkpoint')
        if has_parent:
            parent = initialize_parent(policy, resolve_path(args.parent_checkpoint), settings, identity)
        torch.manual_seed(settings['seed'])
    phases = ['base', 'warmup', 'joint'] if m8 else (['warmup', 'joint'] if has_refiner else ['base'])
    if previous:
        require(previous['phase'] in phases, 'Resume phase does not belong to this group')
        phases = phases[phases.index(previous['phase']):]
    targets = {'base': settings.get('base_steps', settings['steps']),
               'warmup': settings['warmup_steps'], 'joint': settings['steps']}
    if args.steps is not None:
        require(args.steps > 0, '--steps must be positive')
        targets[phases[-1]] = args.steps
    if previous:
        require(previous['step'] < targets[phases[0]] or
                (len(phases) > 1 and previous['step'] == targets[phases[0]]),
                'Requested stage target must advance the checkpoint')
    output.mkdir(parents=True, exist_ok=False)
    for phase in phases:
        optimizer = phase_optimizer(policy, settings, phase)
        if settings['device'].startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(settings['device'])
        start = 0
        if previous and previous['phase'] == phase:
            start = previous['step']
            optimizer.load_state_dict(previous_weights['optimizer'])
        if phase == 'joint':
            require(phase_scales is not None and all(math.isfinite(x) and x > 0 for x in phase_scales.values()),
                    'Joint training needs positive loss scales from warmup')
        frozen_hash = model_hash(policy.model) if phase == 'warmup' else None
        for step in range(start + 1, targets[phase] + 1):
            indices = torch.randint(len(dataset), (settings['batch_size'],), generator=sampler).tolist()
            examples = [dataset[index] for index in indices]
            if m8:
                keys = (*RGB_KEYS, OBS_STATE, ACTION, 'action_is_pad')
                if settings['use_depth']:
                    keys = (*keys, DEPTH_KEY)
                examples = [{key: example[key] for key in keys} for example in examples]
            batch = pre(default_collate(examples))
            optimizer.zero_grad(set_to_none=True)
            with autocast(settings):
                terms = policy.loss_terms(batch, warmup=phase == 'warmup', include_flow=phase != 'base')
            metrics = {key: value.detach().item() for key, value in terms.items()}
            if phase == 'warmup':
                total = terms['flow']
                for key in warmup_sums:
                    warmup_sums[key] += metrics[key]
                phase_scales = {key: max(value / step, 1e-6) for key, value in warmup_sums.items()}
            elif phase == 'joint':
                if step == 1:
                    check_gradient(terms['flow'], policy.model.action_head.weight, 'flow to ACT proposal')
                    if settings['use_depth'] and not m8:
                        check_gradient(terms['flow'], policy.model.depth_encoder[0].weight, 'flow to depth')
                total = terms['act'] / phase_scales['act'] + terms['flow'] / phase_scales['flow']
            else:
                if step == 1 and settings['use_depth'] and not m8:
                    check_gradient(terms['act'], policy.model.depth_encoder[0].weight, 'ACT depth')
                total = terms['act']
            require(bool(torch.isfinite(total)), f'Non-finite loss in {phase} at step {step}')
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), settings['grad_clip_norm'],
                                                       error_if_nonfinite=True)
            optimizer.step()
            require(not frozen_hash or all(p.grad is None for p in policy.model.parameters()),
                    'Proposal network received gradients during warmup')
            record = {'group': settings['group'], 'phase': phase, 'step': step, 'sample_indices': indices,
                      'loss': total.item(), 'grad_norm': grad_norm.item(), **metrics}
            if settings['device'].startswith('cuda'):
                record['cuda_peak_allocated_mib'] = torch.cuda.max_memory_allocated(settings['device']) / (1024 ** 2)
            print(json.dumps(record, allow_nan=False), flush=True)
            with (output / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            if step == targets[phase] or step % settings['save_every'] == 0:
                require(not frozen_hash or model_hash(policy.model) == frozen_hash, 'Frozen ACT state changed')
                state = {'group': settings['group'], 'phase': phase, 'step': step, 'target_steps': targets[phase],
                         'phase_complete': step == targets[phase],
                         'dataset': identity, 'settings': settings, 'parent': parent, 'loss_scales': phase_scales,
                         'warmup_sums': warmup_sums}
                if m8:
                    state['backbone_sha256'] = backbone_sha256
                checkpoint = save_checkpoint(output, policy, pre, post, optimizer, sampler, state)
                print(json.dumps({'checkpoint': str(checkpoint), 'phase': phase, 'step': step}), flush=True)


class ActionQueue:
    """Execute the same fixed prefix for every policy, then replan on a new frame."""

    def __init__(self, execution_steps):
        self.execution_steps = execution_steps
        self.actions = deque()

    def reset(self):
        self.actions.clear()

    def fill(self, chunk):
        if self.actions or not 0 < self.execution_steps <= chunk.shape[0]:
            raise ValueError('Can only enqueue an available prefix into an empty queue')
        self.actions.extend(chunk[:self.execution_steps])

    def next(self):
        return self.actions.popleft()


@torch.inference_mode()
def replay(args, settings):
    checkpoint = resolve_path(args.checkpoint)
    saved = read_json(checkpoint.parent / 'study_state.json')
    require(saved['group'] == settings['group'], 'Checkpoint does not match the selected study group')
    m8 = settings['group'] == 'm8'
    if m8:
        require(saved['settings']['input_mode'] == settings['input_mode'],
                'M8 checkpoint input mode differs from the selected YAML')
    phase = 'joint' if m8 or settings.get('parent_group') else 'base'
    require(saved['phase_complete'] and saved['phase'] == phase,
            'Replay requires a completed base or joint training phase')
    config = saved['settings'] | {key: settings[key] for key in ('device', 'dataset', 'split_file', 'video_backend',
                                                                'mixed_precision')}
    dataset, identity = open_data(config, selection=args.split, episode=args.episode)
    require(identity == saved['dataset'], 'Replay expects the checkpoint dataset and normalization statistics')
    require(args.start_frame >= 0 and args.frames > 0 and args.start_frame + args.frames <= len(dataset),
            'Requested frames must fit inside the selected episode')
    policy, pre, post = restore_policy(checkpoint, config['device'])
    if m8:
        require(isinstance(policy.config, ACTM8Config) and policy.config.input_mode == config['input_mode'],
                'M8 checkpoint input mode disagrees with its training metadata')
        require(policy.config.chunk_size == config['chunk_size'],
                'M8 checkpoint action horizon disagrees with its training metadata')
    on_cuda = config['device'].startswith('cuda')
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(config['device'])
    horizon, execution = policy.config.chunk_size, policy.config.n_action_steps
    if args.execution_steps is not None:
        execution = args.execution_steps
    require(0 < execution <= horizon, 'Replay execution_steps must fit inside the checkpoint horizon')
    default_steps = config['refinement_steps']
    steps = default_steps if args.refinement_steps is None else args.refinement_steps
    refiner = getattr(policy, 'refiner', None)
    require(steps >= 0 and (not steps or refiner is not None), 'Positive refinement steps require a refiner')
    require(not args.compare_zero or (steps > 0 and refiner is not None), 'Zero comparison needs fixed positive refinement')
    queue = ActionQueue(execution)
    zero_queue = ActionQueue(execution)
    queue.reset()
    zero_queue.reset()
    calls = 0
    active_proposal = None

    def count_refinement(_module, inputs):
        nonlocal calls, active_proposal
        calls += 1
        active_proposal = inputs[1]

    handle = refiner.register_forward_pre_hook(count_refinement) if refiner is not None else None
    replans, commands = [], []
    prefix_sum = torch.zeros(7, dtype=torch.float64)
    full_sum = torch.zeros_like(prefix_sum)
    zero_prefix_sum = torch.zeros_like(prefix_sum)
    zero_full_sum = torch.zeros_like(prefix_sum)
    hold_prefix_sum = torch.zeros(ARM_DIM, dtype=torch.float64)
    hold_full_sum = torch.zeros_like(hold_prefix_sum)
    motion_prefix_sum = torch.zeros_like(hold_prefix_sum)
    motion_hold_sum = torch.zeros_like(hold_prefix_sum)
    motion_zero_sum = torch.zeros_like(hold_prefix_sum)
    prefix_count = full_count = 0
    motion_count = 0
    motion_threshold_deg = args.motion_threshold_deg
    require(math.isfinite(motion_threshold_deg) and motion_threshold_deg > 0,
            '--motion-threshold-deg must be finite and positive')
    first_state = max(args.start_frame - 1, 0)
    last_state = args.start_frame + args.frames
    state_rows = dataset.select_columns([OBS_STATE])[first_state:last_state][OBS_STATE]
    states = torch.stack([torch.as_tensor(row) for row in state_rows])
    motion = torch.zeros(len(states), dtype=torch.bool)
    motion[1:] = states[:, :ARM_DIM].diff(dim=0).abs().amax(dim=1) >= motion_threshold_deg
    previous = None
    try:
        for index in range(args.start_frame, args.start_frame + args.frames):
            replan = not queue.actions
            if replan:
                example = dataset[index]
                target, pad = example[ACTION], example['action_is_pad']
                keys = (*RGB_KEYS, OBS_STATE, DEPTH_KEY) if config['use_depth'] else (*RGB_KEYS, OBS_STATE)
                if on_cuda:
                    torch.cuda.synchronize(config['device'])
                started = time.perf_counter()
                batch = pre(default_collate([{key: example[key] for key in keys}]))
                before = calls
                with autocast(config):
                    if refiner is not None:
                        norm = policy.predict_action_chunk(batch, refinement_steps=steps)
                    else:
                        norm = policy.predict_action_chunk(batch)
                chunk = post(norm.float()).cpu()[0]
                if on_cuda:
                    torch.cuda.synchronize(config['device'])
                elapsed_ms = (time.perf_counter() - started) * 1000
                require(calls - before == steps, f'At frame {index}, refiner call count differs from {steps}')
                require(chunk.shape == (horizon, 7) and bool(torch.isfinite(chunk).all()), 'Invalid action chunk')
                valid = ~pad
                executed = min(execution, args.start_frame + args.frames - index)
                partial = valid[:executed]
                moving = partial & motion[index - first_state:index - first_state + executed]
                errors = (chunk - target).abs().double()
                hold_errors = (example[OBS_STATE][:ARM_DIM] - target[:, :ARM_DIM]).abs().double()
                full_sum += errors[valid].sum(dim=0)
                prefix_sum += errors[:executed][partial].sum(dim=0)
                hold_full_sum += hold_errors[valid].sum(dim=0)
                hold_prefix_sum += hold_errors[:executed][partial].sum(dim=0)
                motion_prefix_sum += errors[:executed, :ARM_DIM][moving].sum(dim=0)
                motion_hold_sum += hold_errors[:executed][moving].sum(dim=0)
                full_count += int(valid.sum())
                prefix_count += int(partial.sum())
                motion_count += int(moving.sum())
                queue.fill(chunk)
                replans.append({'frame': index, 'refiner_calls': calls - before, 'available_target_steps': int(valid.sum()),
                                'observation_to_chunk_ms': elapsed_ms})
                if args.compare_zero:
                    before = calls
                    with autocast(config):
                        zero_norm = policy.predict_action_chunk(batch, refinement_steps=0)
                    require(calls == before, 'Zero-step branch called the refiner')
                    require(torch.equal(zero_norm, active_proposal), 'Fixed and zero-step branches used different proposals')
                    require(torch.equal(norm[..., ARM_DIM:], zero_norm[..., ARM_DIM:]), 'Refinement changed the gripper')
                    zero = post(zero_norm.float()).cpu()[0]
                    require(torch.equal(chunk[..., ARM_DIM:], zero[..., ARM_DIM:]), 'Postprocessing changed gripper parity')
                    zero_errors = (zero - target).abs().double()
                    zero_full_sum += zero_errors[valid].sum(dim=0)
                    zero_prefix_sum += zero_errors[:executed][partial].sum(dim=0)
                    motion_zero_sum += zero_errors[:executed, :ARM_DIM][moving].sum(dim=0)
                    zero_queue.fill(zero)
                    replans[-1]['max_joint_correction_deg'] = float((chunk[:, :ARM_DIM] - zero[:, :ARM_DIM]).abs().max())
            action = queue.next()
            command = {'frame': index, 'replan': replan, 'action': action.tolist()}
            if replan and previous is not None:
                command['max_boundary_jump_deg'] = float((action[:ARM_DIM] - previous[:ARM_DIM]).abs().max())
            if args.compare_zero:
                command['zero_action'] = zero_queue.next().tolist()
            previous = action
            commands.append(command)
    finally:
        if handle is not None:
            handle.remove()
    require(full_count and prefix_count, 'No valid target actions were found')
    times = [entry['observation_to_chunk_ms'] for entry in replans]
    report = {'group': config['group'], 'checkpoint': str(checkpoint), 'checkpoint_sha256': file_hash(checkpoint / 'model.safetensors'),
              'dataset': identity, 'split': args.split, 'episode': args.episode, 'device': config['device'],
              'mixed_precision': config['mixed_precision'],
              'fps': dataset.fps, 'prediction_steps': horizon, 'execution_steps': execution,
              'action_names': list(ACTION_NAMES), 'refinement_steps': steps, 'refiner_calls': calls,
              'prefix_mae': (prefix_sum / prefix_count).tolist(), 'chunk_mae': (full_sum / full_count).tolist(),
              'prefix_valid_steps': prefix_count, 'chunk_valid_steps': full_count,
              'hold_joint_baseline': {'prefix_mae': (hold_prefix_sum / prefix_count).tolist(),
                                      'chunk_mae': (hold_full_sum / full_count).tolist()},
              'moving_prefix': {'joint_delta_threshold_deg': motion_threshold_deg, 'valid_steps': motion_count,
                                'mae_deg': (motion_prefix_sum / motion_count).tolist() if motion_count else None,
                                'hold_mae_deg': (motion_hold_sum / motion_count).tolist() if motion_count else None},
              'replan_p50_ms': float(np.percentile(times, 50)), 'replan_p95_ms': float(np.percentile(times, 95)),
              'commands': commands, 'replans': replans}
    if m8:
        report.update({key: config[key] for key in ('input_mode', 'use_multiscale', 'use_moe')})
        report['backbone_sha256'] = saved.get('backbone_sha256')
    if on_cuda:
        report['cuda_device_name'] = torch.cuda.get_device_name(config['device'])
        report['cuda_peak_allocated_mib'] = torch.cuda.max_memory_allocated(config['device']) / (1024 ** 2)
    if args.compare_zero:
        report['zero_refinement'] = {'refiner_calls': 0, 'proposal_equal': True, 'gripper_equal': True,
                                     'prefix_mae': (zero_prefix_sum / prefix_count).tolist(),
                                     'chunk_mae': (zero_full_sum / full_count).tolist()}
        report['moving_prefix']['zero_mae_deg'] = (
            (motion_zero_sum / motion_count).tolist() if motion_count else None)
    output = resolve_path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key not in {'commands', 'replans'}},
                     ensure_ascii=False, allow_nan=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    training = commands.add_parser('train', help='Train one group from its own preset')
    inference = commands.add_parser('replay', help='Replay a checkpoint on recorded observations without a robot')
    for command in (training, inference):
        command.add_argument('--config', type=Path, default=DEFAULT_STUDY_CONFIG,
                             help='Group YAML preset (default: configs/act_study/m3.yaml)')
        command.add_argument('--dataset', type=Path)
        command.add_argument('--split-file', type=Path)
        command.add_argument('--device')
        command.add_argument('--precision', choices=('bf16', 'no'))
    training.add_argument('--output', type=Path)
    training.add_argument('--parent-checkpoint', type=Path)
    training.add_argument('--resume', type=Path)
    training.add_argument('--steps', type=int, help='Override the final phase step target')
    training.add_argument('--batch-size', type=int, help='Override this group’s YAML microbatch size')
    inference.add_argument('--checkpoint', type=Path)
    inference.add_argument('--report', type=Path)
    inference.add_argument('--split', choices=('train', 'validation', 'test'))
    inference.add_argument('--episode', type=int)
    inference.add_argument('--start-frame', type=int)
    inference.add_argument('--frames', type=int)
    inference.add_argument('--execution-steps', type=int)
    inference.add_argument('--refinement-steps', type=int)
    inference.add_argument('--compare-zero', action=argparse.BooleanOptionalAction)
    inference.add_argument('--motion-threshold-deg', type=float,
                           help='Minimum measured per-frame joint change for the moving-prefix metrics')
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args)
        configure_device(settings)
        if args.operation == 'train':
            train(args, settings)
        else:
            replay(args, settings)
    except (KeyError, FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
