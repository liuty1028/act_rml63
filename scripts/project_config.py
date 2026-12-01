"""Shared, strict YAML configuration for the local ACT training project."""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/train.yaml'
DEFAULT_STUDY_CONFIG = ROOT / 'configs/act_study/m3.yaml'
ACT_HYPERPARAMETERS = {
    'dim_model': 512, 'n_heads': 8, 'dim_feedforward': 3200, 'n_encoder_layers': 4,
    'n_decoder_layers': 1, 'use_vae': True, 'latent_dim': 32, 'n_vae_encoder_layers': 4,
    'pre_norm': False, 'dropout': 0.1, 'optimizer_weight_decay': 0.0001,
}
ROBOT_DEFAULTS = {
    'checkpoint': None, 'device': None, 'precision': None, 'robot_ip': '192.168.1.18',
    'robot_port': 8080, 'camera_serial': '048522075838', 'fixed_camera_serial': None,
    'width': 640, 'height': 480, 'fps': 30, 'inference_mode': 'replan', 'replan_action_steps': None,
    'refinement_steps': None, 'hybrid_phase1_seconds': 5.0, 'hybrid_phase1_action_steps': 20,
    'hybrid_phase2_action_steps': 3, 'temporal_ensemble_coeff': 0.01, 'max_joint_step_deg': 1.0,
    'max_loop_ms': 100.0, 'initial_speed': 10, 'gripper_mode': 'hold', 'gripper_confirm_frames': 3,
    'gripper_position_map': None,
}
STUDY_GROUPS = {'m0': (False, None), 'm1': (True, None), 'm2': (False, 'm0'), 'm3': (True, 'm1')}
M8_TRAINING_DEFAULTS = {
    'vision_backbone': 'dinov3_vits16', 'pretrained_backbone_weights': None, 'input_mode': 'rgb2d',
    'dinov3_weights': 'weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    'dinov2_weights': None,
    'base_steps': 3, 'image_height': 384, 'image_width': 512, 'freeze_backbone': True,
    'use_multiscale': True, 'wrist_pool_stride': 2, 'use_moe': True, 'moe_experts': 4, 'moe_top_k': 2,
    'moe_balance_weight': 0.01,
}
M8_MODEL_FIELDS = ('input_mode', 'image_height', 'image_width', 'freeze_backbone', 'use_multiscale',
                   'wrist_pool_stride', 'use_moe', 'moe_experts', 'moe_top_k', 'moe_balance_weight')
STUDY_TRAINING_DEFAULTS = {
    **ACT_HYPERPARAMETERS, 'vision_backbone': 'resnet18', 'kl_weight': 10.0,
    'grad_clip_norm': 10.0, 'refiner_hidden_dim': 128,
}
STUDY_RUN_DEFAULTS = {'output': None, 'parent_checkpoint': None, 'resume': None}
STUDY_REPLAY_DEFAULTS = {
    'checkpoint': None, 'report': None, 'device': None, 'precision': None, 'split': 'train',
    'episode': 0, 'start_frame': 0, 'frames': 12, 'execution_steps': None, 'refinement_steps': None,
    'compare_zero': False, 'motion_threshold_deg': 0.1,
}
STUDY_FIELDS = set(STUDY_TRAINING_DEFAULTS) | set('''
    group use_depth parent_group refinement_steps dataset repo_id split_file video_backend device
    mixed_precision seed batch_size steps warmup_steps save_every chunk_size execution_steps
    pretrained_backbone_weights depth_min_m depth_max_m act_lr backbone_lr refiner_lr
'''.split())
SCHEMA = {
    'dataset': 'source root split_file repo_id train_ratio seed video_backend link_payload',
    'policy': ('type device vision_backbone pretrained_backbone_weights chunk_size n_action_steps '
               'optimizer_lr optimizer_lr_backbone kl_weight ' + ' '.join(ACT_HYPERPARAMETERS)),
    'training': 'run_name output_root output_dir steps batch_size num_workers prefetch_factor mixed_precision seed resume_config',
    'logging': 'every_steps', 'checkpoint': 'every_steps',
    'plot': 'enabled formats dpi smoothing_window',
    'monitor': 'interval_seconds temperature_limit_c min_host_free_mib',
    'evaluation': 'enabled samples_per_episode batch_size num_workers all_frames checkpoint report split device precision',
    'benchmark': 'enabled report_dir batches warmup steps headroom_gib',
    'robot_inference': ' '.join(ROBOT_DEFAULTS),
}


def resolve_path(value: str | Path) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return (path if path.is_absolute() else ROOT / path).resolve()


def _merge(base: dict, overrides: dict, prefix: str = '') -> dict:
    if not isinstance(overrides, dict):
        raise ValueError(f'{prefix or "Configuration"} must be a mapping')
    result = deepcopy(base)
    for key, value in overrides.items():
        location = f'{prefix}.{key}' if prefix else str(key)
        if key not in base:
            raise ValueError(f'Unknown configuration key: {location}')
        if isinstance(base[key], dict) and isinstance(value, dict):
            result[key] = _merge(base[key], value, location)
        else:
            result[key] = value
    return result


def _number(value, name: str, *, integer: bool = False, minimum: float = 0, inclusive: bool = False):
    valid = isinstance(value, int if integer else (int, float)) and not isinstance(value, bool)
    if not valid or not math.isfinite(value) or (value < minimum if inclusive else value <= minimum):
        comparison = '>=' if inclusive else '>'
        raise ValueError(f'{name} must be a finite {"integer" if integer else "number"} {comparison} {minimum}')


def read_yaml(path: Path) -> dict:
    try:
        value = yaml.safe_load(path.read_text(encoding='utf-8'))
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid YAML in {path}: {exc}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'Expected a YAML mapping in {path}')
    return value


def _optional_strings(options, *fields):
    for field in fields:
        value = options[field]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f'{field} must be null or a nonempty string')


def validate_device(device):
    if not isinstance(device, str) or not re.fullmatch(r'cpu|cuda(?::\d+)?', device):
        raise ValueError('Device must be cpu, cuda, or cuda:<GPU index>')
    return device


def validate_act_hyperparameters(policy):
    for key in ('dim_model', 'n_heads', 'dim_feedforward', 'n_encoder_layers',
                'n_decoder_layers', 'latent_dim', 'n_vae_encoder_layers'):
        _number(policy[key], key, integer=True)
    if policy['dim_model'] % policy['n_heads'] or policy['dim_model'] % 4:
        raise ValueError('dim_model must be divisible by n_heads and by 4')
    for key in ('use_vae', 'pre_norm'):
        if not isinstance(policy[key], bool):
            raise ValueError(f'{key} must be true or false')
    _number(policy['dropout'], 'dropout', inclusive=True)
    if policy['dropout'] > 1:
        raise ValueError('dropout must be at most 1')
    _number(policy['optimizer_weight_decay'], 'optimizer_weight_decay', inclusive=True)


def validate_robot_options(options):
    _optional_strings(options, 'checkpoint', 'camera_serial', 'fixed_camera_serial', 'robot_ip')
    if options['device'] is not None:
        validate_device(options['device'])
    if options['precision'] not in (None, 'no', 'bf16', 'fp16'):
        raise ValueError('robot_inference.precision must be null, "no", bf16, or fp16')
    if options['inference_mode'] not in ('replan', 'chunk', 'temporal', 'hybrid'):
        raise ValueError('Unknown robot inference_mode')
    if options['gripper_mode'] not in ('hold', 'policy'):
        raise ValueError('Unknown robot gripper_mode')
    for key in ('robot_port', 'width', 'height', 'fps', 'hybrid_phase1_action_steps',
                'hybrid_phase2_action_steps', 'initial_speed', 'gripper_confirm_frames'):
        _number(options[key], f'robot_inference.{key}', integer=True)
    for key in ('hybrid_phase1_seconds', 'max_joint_step_deg', 'max_loop_ms'):
        _number(options[key], f'robot_inference.{key}')
    for key in ('replan_action_steps', 'refinement_steps'):
        if options[key] is not None:
            _number(options[key], f'robot_inference.{key}', integer=True, inclusive=key == 'refinement_steps')
    coeff = options['temporal_ensemble_coeff']
    if isinstance(coeff, bool) or not isinstance(coeff, (int, float)) or not math.isfinite(coeff):
        raise ValueError('robot_inference.temporal_ensemble_coeff must be finite')
    mapping = options['gripper_position_map']
    if mapping is not None and (
        not isinstance(mapping, dict) or any(type(key) is not int for key in mapping)
        or set(mapping) != {0, 1, 2} or any(type(pos) is not int or not 1 <= pos <= 1000 for pos in mapping.values())
        or len(set(mapping.values())) != 3
    ):
        raise ValueError('gripper_position_map needs distinct SDK positions in 1..1000 for labels 0, 1 and 2')


def read_model_yaml(path: str | Path) -> dict:
    path = resolve_path(path)
    settings = read_yaml(path)
    if 'base' in settings:
        base = read_yaml(path.parent / settings.pop('base'))
        settings = base | settings
    return settings


def load_study_config(path: str | Path) -> tuple[dict, dict]:
    settings = read_model_yaml(path)
    modes = {}
    for name, defaults in (('run', STUDY_RUN_DEFAULTS), ('replay', STUDY_REPLAY_DEFAULTS),
                           ('robot_inference', ROBOT_DEFAULTS)):
        modes[name] = _merge(defaults, settings.pop(name, {}), f'{name}.')
    group = settings.get('group')
    if not isinstance(group, str) or group not in (*STUDY_GROUPS, 'm8'):
        raise ValueError('Expected ACT study group m0, m1, m2, m3, or m8')
    fields = STUDY_FIELDS
    defaults = STUDY_TRAINING_DEFAULTS
    if group == 'm8':
        fields = fields | M8_TRAINING_DEFAULTS.keys()
        defaults = defaults | M8_TRAINING_DEFAULTS
        mode = settings.get('input_mode', defaults['input_mode'])
        if mode not in ('rgb2', 'rgb2d'):
            raise ValueError('M8 input_mode must be rgb2 or rgb2d')
        depth, parent = mode == 'rgb2d', None
        settings.setdefault('use_depth', depth)
        _number(settings.get('base_steps', defaults['base_steps']), 'base_steps', integer=True)
        if settings.get('vision_backbone', defaults['vision_backbone']) == 'dinov2_vits14':
            defaults.update(dinov2_weights='.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth',
                            dinov3_weights=None, image_height=252, image_width=336)
        for key in ('dinov2_weights', 'dinov3_weights'):
            _optional_strings({key: settings.get(key, defaults[key])}, key)
        if modes['run']['parent_checkpoint'] is not None:
            raise ValueError('M8 initializes flow matching from its own base stage')
    else:
        depth, parent = STUDY_GROUPS[group]
    settings = defaults | settings
    unknown = settings.keys() - fields
    missing = fields - {'parent_group'} - settings.keys()
    if unknown or missing:
        raise ValueError(f'Invalid ACT study configuration keys: unknown={unknown}, missing={missing}')
    if settings['use_depth'] is not depth or settings.get('parent_group') != parent:
        raise ValueError('Group depth or parent differs from the configured model design')
    validate_act_hyperparameters(settings)
    _optional_strings(modes['run'], *STUDY_RUN_DEFAULTS)
    replay = modes['replay']
    _optional_strings(replay, 'checkpoint', 'report')
    if replay['device'] is not None:
        validate_device(replay['device'])
    if replay['precision'] not in (None, 'no', 'bf16') or replay['split'] not in ('train', 'validation', 'test'):
        raise ValueError('Invalid replay precision or split')
    for key in ('episode', 'start_frame', 'frames'):
        _number(replay[key], f'replay.{key}', integer=True, inclusive=key != 'frames')
    for key in ('execution_steps', 'refinement_steps'):
        if replay[key] is not None:
            _number(replay[key], f'replay.{key}', integer=True, inclusive=key == 'refinement_steps')
    if not isinstance(replay['compare_zero'], bool):
        raise ValueError('replay.compare_zero must be true or false')
    _number(replay['motion_threshold_deg'], 'replay.motion_threshold_deg')
    validate_robot_options(modes['robot_inference'])
    return settings, modes


def evaluation_runtime(config):
    evaluation = config['evaluation']
    device = evaluation['device'] or config['policy']['device']
    device = 'cuda' if device == 'cuda:0' else device
    precision = evaluation['precision'] or (
        'bf16' if device == 'cuda' and config['training']['mixed_precision'] == 'bf16' else 'fp32')
    return device, precision


def training_checkpoint(config):
    training = config['training']
    if training['resume_config']:
        saved = json.loads(resolve_path(training['resume_config']).read_text(encoding='utf-8'))
        return resolve_path(saved['output_dir']) / 'checkpoints/last/pretrained_model'
    output = resolve_path(training['output_dir']) if training['output_dir'] else (
        resolve_path(training['output_root']) / training['run_name'])
    return output / 'checkpoints/last/pretrained_model'


def validate_config(config: dict) -> dict:
    expected = set(SCHEMA) | {'schema_version'}
    if set(config) != expected:
        raise ValueError(f'Configuration keys differ: unknown={set(config)-expected}, missing={expected-set(config)}')
    for section, names in SCHEMA.items():
        if not isinstance(config[section], dict):
            raise ValueError(f'{section} must be a mapping')
        expected_fields = set(names.split())
        if set(config[section]) != expected_fields:
            raise ValueError(f'Invalid keys in {section}: unknown={set(config[section])-expected_fields}, '
                             f'missing={expected_fields-set(config[section])}')
    if config['schema_version'] != 1:
        raise ValueError('Only schema_version: 1 is supported')
    ds, policy, train = config['dataset'], config['policy'], config['training']
    for section, fields in (('dataset', ('source', 'root', 'split_file', 'repo_id', 'video_backend')),
                            ('training', ('run_name', 'output_root')),
                            ('benchmark', ('report_dir',))):
        for field in fields:
            if not isinstance(config[section][field], str) or not config[section][field].strip():
                raise ValueError(f'{section}.{field} must be a nonempty string')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', train['run_name']):
        raise ValueError('training.run_name may contain only letters, digits, underscore, dot and hyphen')
    if train['run_name'] in {'.', '..'}:
        raise ValueError('training.run_name must name a run, not a directory traversal')
    for field in ('output_dir', 'resume_config'):
        value = train[field]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f'training.{field} must be null or a nonempty path string')
    _number(ds['train_ratio'], 'dataset.train_ratio')
    if ds['train_ratio'] >= 1:
        raise ValueError('dataset.train_ratio must be between 0 and 1')
    if not isinstance(ds['link_payload'], bool):
        raise ValueError('dataset.link_payload must be true or false')
    for section, field in (('dataset', 'seed'), ('training', 'seed'), ('training', 'num_workers'),
                           ('evaluation', 'num_workers')):
        _number(config[section][field], f'{section}.{field}', integer=True, inclusive=True)
    for section, field in (('training', 'steps'), ('training', 'prefetch_factor'),
                           ('logging', 'every_steps'), ('checkpoint', 'every_steps'),
                           ('policy', 'chunk_size'), ('policy', 'n_action_steps'),
                           ('plot', 'dpi'), ('plot', 'smoothing_window'),
                           ('evaluation', 'samples_per_episode'), ('evaluation', 'batch_size'),
                           ('benchmark', 'warmup'), ('benchmark', 'steps')):
        _number(config[section][field], f'{section}.{field}', integer=True)
    if train['batch_size'] != 'auto':
        _number(train['batch_size'], 'training.batch_size', integer=True)
    if train['mixed_precision'] not in {'bf16', 'fp16', 'no'}:
        raise ValueError('training.mixed_precision must be bf16, fp16, or "no" (quoted in YAML)')
    if policy['type'] != 'act' or policy['device'] not in {'cuda', 'cuda:0'}:
        raise ValueError('This project supports ACT on a single CUDA GPU (cuda or cuda:0)')
    if policy['n_action_steps'] > policy['chunk_size']:
        raise ValueError('policy.n_action_steps must not exceed policy.chunk_size')
    if not isinstance(policy['vision_backbone'], str) or not policy['vision_backbone']:
        raise ValueError('policy.vision_backbone must be a model name')
    weights = policy['pretrained_backbone_weights']
    if weights is not None and not isinstance(weights, str):
        raise ValueError('policy.pretrained_backbone_weights must be null or a torchvision weights name')
    for field in ('optimizer_lr', 'optimizer_lr_backbone'):
        _number(policy[field], f'policy.{field}')
    _number(policy['kl_weight'], 'policy.kl_weight', inclusive=True)
    validate_act_hyperparameters(policy)
    evaluation = config['evaluation']
    _optional_strings(evaluation, 'checkpoint', 'report')
    if (evaluation['split'] not in ('train', 'test') or evaluation['precision'] not in (None, 'bf16', 'fp32')
            or evaluation['device'] not in (None, 'cpu', 'cuda', 'cuda:0')):
        raise ValueError('Invalid evaluation split, device, or precision')
    validate_robot_options(config['robot_inference'])
    for section, field in (('monitor', 'interval_seconds'), ('monitor', 'temperature_limit_c'),
                           ('monitor', 'min_host_free_mib'), ('benchmark', 'headroom_gib')):
        _number(config[section][field], f'{section}.{field}')
    for section, field in (('plot', 'enabled'), ('evaluation', 'enabled'),
                           ('evaluation', 'all_frames'), ('benchmark', 'enabled')):
        if not isinstance(config[section][field], bool):
            raise ValueError(f'{section}.{field} must be true or false')
    formats = config['plot']['formats']
    if not isinstance(formats, list) or not formats or any(x not in {'png', 'pdf', 'svg'} for x in formats):
        raise ValueError('plot.formats must be a nonempty list drawn from png, pdf, svg')
    if len(set(formats)) != len(formats):
        raise ValueError('plot.formats must not contain duplicates')
    batches = config['benchmark']['batches']
    if not isinstance(batches, list) or not batches:
        raise ValueError('benchmark.batches must be a nonempty list')
    for batch in batches:
        _number(batch, 'benchmark.batches item', integer=True)
    return config


def load_config(path: str | Path | None = None) -> dict:
    """Load defaults, then merge an optional partial override, rejecting typos."""
    defaults = read_yaml(DEFAULT_CONFIG)
    chosen = DEFAULT_CONFIG if path is None else resolve_path(path)
    if chosen == DEFAULT_CONFIG.resolve():
        result = deepcopy(defaults)
    else:
        overrides = read_yaml(chosen)
        result = _merge(defaults, overrides)
    return validate_config(result)


def dump_config(config: dict, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')
