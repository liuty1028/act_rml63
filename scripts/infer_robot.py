#!/usr/bin/env python3
"""Run a live ACT policy with a RealSense camera and RealMan RML63 arm.

Without --execute, this connects to the arm for observations but sends no motion
or gripper commands.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

from project_config import (
    DEFAULT_STUDY_CONFIG, load_config, load_study_config, read_model_yaml, resolve_path, training_checkpoint, validate_device,
)
from rml63_depth import (
    ALIGNMENT_VERSION, AVAILABILITY_NS, DEPTH_KEY, DEPTH_TOLERANCE_NS, FIXED_TOLERANCE_NS,
    HEIGHT, WIDTH, WristDepthRegistration,
)


ROOT = Path(__file__).resolve().parents[1]
CAMERA_KEY = 'observation.images.camera'
FIXED_KEY = 'observation.images.fixed'
WRIST_KEY = 'observation.images.wrist'
STATE_KEY = 'observation.state'
INITIAL_JOINTS_DEG = [99.0, 8.0, -153.0, 3.0, 58.0, 0.0]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def parse_gripper_map(value: str | None) -> dict[int, int] | None:
    if value is None:
        return None
    result: dict[int, int] = {}
    for item in value.split(','):
        try:
            raw, position = item.split('=', 1)
            label, target = int(raw.strip()), int(position.strip())
        except (ValueError, TypeError) as exc:
            raise argparse.ArgumentTypeError('Use 0=position,1=position,2=position') from exc
        if label in result:
            raise argparse.ArgumentTypeError(f'Duplicate gripper label: {label}')
        if label not in (0, 1, 2) or not 1 <= target <= 1000:
            raise argparse.ArgumentTypeError('Labels must be 0, 1, 2 and gripper positions 1..1000')
        result[label] = target
    if set(result) != {0, 1, 2}:
        raise argparse.ArgumentTypeError('Specify all gripper labels: 0=position,1=position,2=position')
    if len(set(result.values())) != 3:
        raise argparse.ArgumentTypeError('Map each gripper label to a distinct calibrated position')
    return result


def nearest_gripper_label(actpos: float, mapping: dict[int, int]) -> int:
    return min(mapping, key=lambda label: abs(mapping[label] - actpos))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_STUDY_CONFIG,
                        help='Original ACT or M0–M3 YAML preset (default: configs/act_study/m3.yaml)')
    parser.add_argument('--checkpoint', type=Path,
                        help='Checkpoint pretrained_model directory (must include model and processors)')
    parser.add_argument('--robot-ip')
    parser.add_argument('--robot-port', type=int)
    parser.add_argument('--camera-serial')
    parser.add_argument('--fixed-camera-serial', help='Fixed RealSense serial for an ACT study checkpoint')
    parser.add_argument('--device')
    parser.add_argument('--precision', choices=('bf16', 'fp16', 'no'))
    parser.add_argument('--refinement-steps', type=int, help='Override Euler steps for a study checkpoint')
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--fps', type=int,
                        help='Observation and command rate; trained data is 30 FPS')
    parser.add_argument('--inference-mode', choices=('replan', 'chunk', 'temporal', 'hybrid'),
                        help='replan predicts periodically; chunk executes a chunk; temporal blends predictions; hybrid changes replan interval after a delay')
    parser.add_argument('--replan-action-steps', type=int,
                        help='Actions before replanning (study checkpoint value, or 10 for legacy ACT)')
    parser.add_argument('--hybrid-phase1-seconds', type=float,
                        help='Duration of hybrid phase 1 in seconds')
    parser.add_argument('--hybrid-phase1-action-steps', type=int,
                        help='Actions per prediction during hybrid phase 1')
    parser.add_argument('--hybrid-phase2-action-steps', type=int,
                        help='Actions per prediction during hybrid phase 2')
    parser.add_argument('--temporal-ensemble-coeff', type=float,
                        help='Temporal ensemble decay coefficient; larger values favor older overlapping predictions')
    parser.add_argument('--max-joint-step-deg', type=float,
                        help='Per-command target change clamp relative to measured joints')
    parser.add_argument('--max-loop-ms', type=float,
                        help='Abort before sending an action if camera/state/inference cycle exceeds this time')
    parser.add_argument('--initial-speed', type=int,
                        help='Planned-move speed percentage for the startup pose (1..100)')
    parser.add_argument('--gripper-position-map', type=parse_gripper_map,
                        help='Map legacy ACT gripper labels 0/1/2 to calibrated SDK positions 1..1000')
    parser.add_argument('--gripper-mode', choices=('hold', 'policy'),
                        help='hold closes at startup and sends no later gripper commands; policy follows action[6]')
    parser.add_argument('--gripper-confirm-frames', type=int,
                        help='Require this many consecutive predictions before changing gripper position')
    parser.add_argument('--execute', action='store_true',
                        help='Send joint and gripper commands; default is prediction-only dry run')
    args = parser.parse_args(argv)
    try:
        if 'group' in read_model_yaml(resolve_path(args.config)):
            settings, modes = load_study_config(args.config)
            options = modes['robot_inference']
            options['device'] = options['device'] or settings['device']
            args.expected_group = settings['group']
            args.expected_input_mode = settings.get('input_mode')
        else:
            config = load_config(args.config)
            options = config['robot_inference']
            options['device'] = options['device'] or config['policy']['device']
            if args.checkpoint is None and options['checkpoint'] is None:
                options['checkpoint'] = str(training_checkpoint(config))
            args.expected_group = 'act'
            args.expected_input_mode = None
        if args.checkpoint is None and options['checkpoint'] is not None:
            args.checkpoint = resolve_path(options['checkpoint'])
        for field, value in options.items():
            if getattr(args, field) is None and field != 'checkpoint':
                setattr(args, field, value)
        require(args.checkpoint is not None, 'Set robot_inference.checkpoint or pass --checkpoint')
        validate_device(args.device)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    return args


def load_policy(checkpoint: Path, temporal_ensemble_coeff: float, device='cuda', requested_precision=None):
    import torch
    from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
    from act_study import restore_policy

    checkpoint = checkpoint.expanduser().resolve()
    require(checkpoint.is_dir(), f'Checkpoint directory does not exist: {checkpoint}')
    for filename in ('model.safetensors', 'config.json',
                     'policy_preprocessor.json', 'policy_postprocessor.json'):
        require((checkpoint / filename).is_file(), f'Incomplete checkpoint; missing {checkpoint / filename}')
    target = torch.device(validate_device(device))
    if target.type == 'cuda':
        require(torch.cuda.is_available(), 'CUDA is unavailable')
        if target.index is not None:
            require(target.index < torch.cuda.device_count(), f'CUDA device index {target.index} is unavailable')
            torch.cuda.set_device(target.index)
    else:
        require(requested_precision in (None, 'no'), 'CPU inference requires precision "no"')
    torch.set_num_threads(4)
    policy, preprocessor, postprocessor = restore_policy(checkpoint, device)
    policy.eval()
    config = policy.config
    state_file = checkpoint.parent / 'study_state.json'
    study = json.loads(state_file.read_text()) if state_file.is_file() else None
    legacy_file = checkpoint / 'train_config.json'
    if study is None:
        require(legacy_file.is_file(), f'Missing {legacy_file} or {state_file}')
        training = json.loads(legacy_file.read_text())
        precision = training.get('accelerator', {}).get('mixed_precision', 'no')
    else:
        precision = study['settings'].get('mixed_precision', 'no')
        phases = {'joint'} if study['group'] == 'm8' else {'base', 'joint'}
        require(study['phase_complete'] and study['phase'] in phases,
                'Use a completed M8 joint checkpoint or a completed base or joint checkpoint for M0–M3')
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(requested_precision or precision)
    if target.type == 'cpu':
        dtype = None
    elif dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        require(requested_precision != 'bf16', 'CUDA BF16 is unavailable on the selected GPU')
        dtype = None
    ensembler = ACTTemporalEnsembler(temporal_ensemble_coeff, config.chunk_size)
    return torch, policy, preprocessor, postprocessor, config, dtype, ensembler, study


def predict(torch, policy, preprocessor, postprocessor, dtype, images, joints, gripper_raw, refinement_steps=None):
    import numpy as np

    observation = {}
    for key, array in images.items():
        tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0).float()
        observation[key] = tensor if key == DEPTH_KEY else tensor.div_(255.0)
    observation[STATE_KEY] = torch.tensor([list(joints) + [float(gripper_raw)]], dtype=torch.float32)
    options = {} if refinement_steps is None else {'refinement_steps': refinement_steps}
    with torch.inference_mode():
        processed = preprocessor(observation)
        with torch.autocast(torch.device(policy.config.device).type, dtype=dtype, enabled=dtype is not None):
            normalized = policy.predict_action_chunk(processed, **options)
        actions = postprocessor(normalized.float()).detach().cpu().numpy()
    expected_shape = (1, policy.config.chunk_size, 7)
    require(actions.shape == expected_shape, f'Expected action shape {expected_shape}, got {actions.shape}')
    require(bool(np.isfinite(actions).all()), 'Policy produced non-finite actions')
    return actions[0]


class LiveCameras:
    def __init__(self, rs, args, study, use_depth, *, require_depth_pair=None):
        self.rs, self.args = rs, args
        self.study, self.use_depth = study, use_depth
        self.require_depth_pair = use_depth or (study if require_depth_pair is None else require_depth_pair)
        self.resources = ExitStack()
        self.fixed_frame = None
        self.registration = None

    def start(self, serial, depth=False):
        rs, args = self.rs, self.args
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        if depth:
            config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        if self.study:
            for sensor in config.resolve(rs.pipeline_wrapper(pipeline)).get_device().query_sensors():
                if (sensor.supports(rs.option.global_time_enabled)
                        and not sensor.is_option_read_only(rs.option.global_time_enabled)):
                    sensor.set_option(rs.option.global_time_enabled, 1)
        profile = pipeline.start(config)
        self.resources.callback(pipeline.stop)
        return pipeline, profile

    def open(self):
        try:
            self.wrist, profile = self.start(self.args.camera_serial, depth=self.require_depth_pair)
            if self.study:
                self.fixed, _ = self.start(self.args.fixed_camera_serial)
            if self.use_depth:
                self.registration = self.depth_registration(profile)
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        self.resources.close()

    def depth_registration(self, profile):
        color = profile.get_stream(self.rs.stream.color).as_video_stream_profile()
        depth = profile.get_stream(self.rs.stream.depth).as_video_stream_profile()
        streams = {}
        for name, stream in (('rgb', color), ('depth', depth)):
            intrinsics = stream.get_intrinsics()
            streams[name] = {'intrinsics': {key: getattr(intrinsics, key) for key in
                                            ('height', 'width', 'fx', 'fy', 'ppx', 'ppy', 'coeffs')}}
        extrinsics = depth.get_extrinsics_to(color)
        return WristDepthRegistration({
            'streams': streams,
            'depth_scale_m': profile.get_device().first_depth_sensor().get_depth_scale(),
            'depth_to_rgb_extrinsics': {'rotation': extrinsics.rotation, 'translation_m': extrinsics.translation},
        })

    def timestamp_ns(self, frame):
        require(frame, 'RealSense frame missing')
        require(frame.get_frame_timestamp_domain() in {
            self.rs.timestamp_domain.global_time, self.rs.timestamp_domain.system_time
        }, 'RealSense frames need a common host clock for study inference')
        return round(frame.get_timestamp() * 1_000_000)

    def read(self):
        import numpy as np

        def rgb(frame):
            require(frame, 'RealSense RGB frame missing')
            return np.ascontiguousarray(np.asanyarray(frame.get_data())[:, :, ::-1])

        frames = self.wrist.wait_for_frames(timeout_ms=max(1000, 3000 // self.args.fps))
        wrist = frames.get_color_frame()
        if not self.study:
            return {CAMERA_KEY: rgb(wrist)}, None
        stamp = self.timestamp_ns(wrist)
        host_now = time.time_ns()
        remaining = stamp + AVAILABILITY_NS - host_now
        require(0 <= remaining <= AVAILABILITY_NS, 'Wrist frame missed the observation deadline')
        deadline = time.monotonic_ns() + remaining
        if self.require_depth_pair:
            depth = frames.get_depth_frame()
            require(abs(self.timestamp_ns(depth) - stamp) <= DEPTH_TOLERANCE_NS,
                    'Wrist RGB and depth timestamps differ by more than 1 ms')

        candidates = []
        if self.fixed_frame is not None:
            candidates.append(self.fixed_frame)
        while not candidates or self.timestamp_ns(candidates[-1]) < stamp:
            remaining_ms = (deadline - time.monotonic_ns()) // 1_000_000
            if remaining_ms <= 0:
                break
            success, frames = self.fixed.try_wait_for_frames(int(remaining_ms))
            if not success:
                break
            self.fixed_frame = frames.get_color_frame()
            if self.fixed_frame:
                candidates.append(self.fixed_frame)
        fixed = min(candidates, key=lambda frame: (abs(self.timestamp_ns(frame) - stamp), self.timestamp_ns(frame)),
                    default=None)
        require(fixed and abs(self.timestamp_ns(fixed) - stamp) <= FIXED_TOLERANCE_NS,
                'No fixed RGB frame within 20 ms of the wrist timestamp')
        require(time.monotonic_ns() <= deadline, 'The matched camera observations missed the decision deadline')
        images = {FIXED_KEY: rgb(fixed), WRIST_KEY: rgb(wrist)}
        if self.registration is not None:
            raw = np.asanyarray(depth.get_data())
            require(raw.any(), 'Wrist depth frame has no measurements')
            images[DEPTH_KEY] = self.registration.register_mm(raw).astype(np.float32) / 1000
        return images, deadline


def read_gripper_observation(robot, study, mapping):
    if not study and mapping is None:
        return 1.0
    code, state = robot.rm_get_gripper_state()
    require(code == 0 and 'actpos' in state, f'Could not read gripper position (API error {code})')
    actpos = float(state['actpos'])
    require(math.isfinite(actpos), 'Gripper reported a non-finite position')
    return actpos if study else float(nearest_gripper_label(actpos, mapping))


def read_arm_state(robot):
    import numpy as np

    code, state = robot.rm_get_current_arm_state()
    require(code == 0, f'Could not read arm state (API error {code})')
    joints = state.get('joint')
    require(isinstance(joints, (list, tuple)) and len(joints) >= 6,
            f'Expected six joint positions in arm state, got keys={list(state)}')
    joints = [float(value) for value in joints[:6]]
    require(bool(np.isfinite(joints).all()), 'Arm reported non-finite joint positions')
    return joints, state


def move_to_start_and_wait(robot, joint_min, joint_max, speed: int) -> None:
    import numpy as np

    start = np.asarray(INITIAL_JOINTS_DEG, dtype=float)
    require(np.all(start >= np.asarray(joint_min[:6], dtype=float))
            and np.all(start <= np.asarray(joint_max[:6], dtype=float)),
            f'Start pose {INITIAL_JOINTS_DEG} is outside the arm limits')
    print(f'Moving to startup pose at low planned speed: {INITIAL_JOINTS_DEG} deg', flush=True)
    code = robot.rm_movej(INITIAL_JOINTS_DEG, speed, 0, 0, 1)
    require(code == 0, f'Could not move to startup pose (API error {code})')
    print('Closing gripper to position 1 (closed)', flush=True)
    code = robot.rm_set_gripper_position(1, block=True, timeout=30)
    require(code == 0, f'Could not close gripper to startup position (API error {code})')
    while True:
        try:
            answer = input('初始姿态已到位。确认环境安全后输入 OK 开始推理：')
        except EOFError as exc:
            raise RuntimeError('No confirmation input received; inference will not start') from exc
        if answer.strip().casefold() == 'ok':
            return
        print('未确认；请输入 OK（大小写均可）继续，或按 Ctrl+C 退出。', flush=True)


def run(args: argparse.Namespace) -> None:
    import numpy as np
    require(args.fps > 0 and args.width > 0 and args.height > 0, 'Camera dimensions and FPS must be positive')
    require(math.isfinite(args.max_joint_step_deg) and args.max_joint_step_deg > 0,
            '--max-joint-step-deg must be positive')
    require(math.isfinite(args.max_loop_ms) and args.max_loop_ms > 0,
            '--max-loop-ms must be positive')
    require(args.gripper_confirm_frames > 0, '--gripper-confirm-frames must be positive')
    require(math.isfinite(args.hybrid_phase1_seconds) and args.hybrid_phase1_seconds > 0,
            '--hybrid-phase1-seconds must be positive')
    require(args.hybrid_phase1_action_steps > 0 and args.hybrid_phase2_action_steps > 0,
            'Hybrid action step counts must be positive')
    require(1 <= args.initial_speed <= 100, '--initial-speed must be between 1 and 100')
    require(math.isfinite(args.temporal_ensemble_coeff), '--temporal-ensemble-coeff must be finite')
    torch, policy, preprocessor, postprocessor, policy_config, amp_dtype, ensembler, study = load_policy(
        args.checkpoint, args.temporal_ensemble_coeff, args.device, args.precision)
    is_study = study is not None
    group = study['group'] if is_study else 'act'
    require(args.expected_group in (None, group), f'YAML group {args.expected_group} differs from checkpoint group {group}')
    use_depth = getattr(policy_config, 'use_depth', False)
    if group == 'm8':
        require(policy_config.input_mode == args.expected_input_mode,
                'M8 checkpoint input mode differs from the selected YAML')
    is_refined = getattr(policy_config, 'use_refiner', False)
    if is_study:
        require(args.fixed_camera_serial and args.fixed_camera_serial != args.camera_serial,
                'Provide distinct --camera-serial and --fixed-camera-serial for study inference')
        require(args.inference_mode == 'replan', 'Study checkpoints use fixed-prefix replanning')
        require((args.height, args.width, args.fps) == (HEIGHT, WIDTH, 30),
                'Study cameras require 640x480 at 30 FPS')
        require(args.gripper_position_map is None, 'Study checkpoints use raw gripper feedback and SDK position targets')
        if args.execute:
            require(study['dataset'].get('alignment_version') == ALIGNMENT_VERSION,
                    'Reconvert the data and train a new study checkpoint before execution')
    elif args.execute and args.gripper_mode == 'policy':
        require(args.gripper_position_map is not None,
                'Legacy ACT policy gripper mode requires --gripper-position-map for labels 0, 1 and 2')
    if args.refinement_steps is not None:
        require(args.refinement_steps >= 0 and (is_refined or (is_study and args.refinement_steps == 0)),
                'Positive refinement steps require a flow-matching checkpoint')
    refinement_steps = args.refinement_steps if is_refined else None
    replan_steps = args.replan_action_steps
    if replan_steps is None:
        replan_steps = policy_config.n_action_steps if is_study else 10
    require(0 < replan_steps <= policy_config.chunk_size,
            f'--replan-action-steps must be within 1..{policy_config.chunk_size}')
    if args.inference_mode == 'hybrid':
        require(max(args.hybrid_phase1_action_steps, args.hybrid_phase2_action_steps) <= policy_config.chunk_size,
                f'Hybrid action steps must not exceed checkpoint chunk size {policy_config.chunk_size}')
    expected_keys = {FIXED_KEY, WRIST_KEY} if is_study else {CAMERA_KEY}
    require(set(policy_config.image_features) == expected_keys, 'Unexpected checkpoint RGB camera inputs')
    for key in expected_keys:
        require(list(policy_config.input_features[key].shape) == [3, args.height, args.width],
                f'Checkpoint RGB dimensions differ from configured camera at {key}')

    import pyrealsense2 as rs
    from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

    cameras = LiveCameras(rs, args, is_study, use_depth,
                          require_depth_pair=use_depth if group == 'm8' else None)
    handle = None
    try:
        cameras.open()
        robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
        handle = robot.rm_create_robot_arm(args.robot_ip, args.robot_port)
        require(handle is not None and getattr(handle, 'id', 0) > 0,
                f'Could not connect to RealMan arm at {args.robot_ip}:{args.robot_port}')
        print(f'Connected to arm {args.robot_ip}:{args.robot_port}; camera {args.camera_serial}')
        print('Mode:', 'EXECUTE' if args.execute else 'DRY RUN (no movement commands)')
        print('Gripper mode:', args.gripper_mode)
        print('Policy chunk:', policy_config.chunk_size, 'steps')
        print('Policy device:', next(policy.parameters()).device, 'autocast:', amp_dtype or 'fp32')
        gripper_mapping = args.gripper_position_map if args.execute and args.gripper_mode == 'policy' else None

        if args.execute:
            if is_study:
                images, decision = cameras.read()
                joints, _ = read_arm_state(robot)
                gripper_raw = read_gripper_observation(robot, True, None)
                require(time.monotonic_ns() <= decision, 'Camera and robot observations missed the decision deadline')
                predict(torch, policy, preprocessor, postprocessor, amp_dtype, images, joints, gripper_raw,
                        refinement_steps)
            limits_min_code, joint_min = robot.rm_get_joint_min_pos()
            limits_max_code, joint_max = robot.rm_get_joint_max_pos()
            require(limits_min_code == limits_max_code == 0 and len(joint_min) >= 6 and len(joint_max) >= 6,
                    'Could not read the arm joint limits; refusing to execute')
            joint_min = np.asarray(joint_min[:6], dtype=float)
            joint_max = np.asarray(joint_max[:6], dtype=float)
            require(np.isfinite(joint_min).all() and np.isfinite(joint_max).all()
                    and np.all(joint_min < joint_max),
                    'Arm returned invalid joint limits; refusing to execute')
            move_to_start_and_wait(robot, joint_min, joint_max, args.initial_speed)
            if gripper_mapping is not None:
                previous_gripper_label = int(read_gripper_observation(robot, False, gripper_mapping))
                candidate_label = previous_gripper_label
            else:
                previous_gripper_label = candidate_label = None
            candidate_frames = 0
        else:
            joint_min = joint_max = None
            previous_gripper_label = candidate_label = None
            candidate_frames = 0

        if args.execute:
            print('开始策略预热（只计算，不发送动作）……', flush=True)
            warmup_started = time.monotonic()
            warmup_images, _ = cameras.read()
            warmup_joints, _ = read_arm_state(robot)
            warmup_raw = read_gripper_observation(robot, is_study, gripper_mapping)
            predict(torch, policy, preprocessor, postprocessor, amp_dtype,
                    warmup_images, warmup_joints, warmup_raw, refinement_steps)
            print(f'预热完成（{(time.monotonic() - warmup_started) * 1000:.1f} ms；该动作已丢弃）',
                  flush=True)

        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        log_dir = ROOT / 'reports' / f'robot_inference_{timestamp}'
        log_dir.mkdir(parents=True, exist_ok=False)
        log_file = (log_dir / 'actions.csv').open('w', newline='', encoding='utf-8')
        writer = csv.writer(log_file)
        writer.writerow(['utc', 'joint_state_deg', 'policy_action_deg', 'sent_joint_target_deg',
                         'gripper_state_raw', 'policy_gripper_raw', 'gripper_label', 'gripper_position',
                         'joint_api_code', 'gripper_api_code', 'decision_lag_ms'])
        print(f'Action log: {log_file.name}')

        frame_period = 1.0 / args.fps
        count = 0
        cached_actions = None
        cached_action_index = 0
        previous_decision = None
        control_started = time.monotonic()
        hybrid_phase = 1
        try:
            while True:
                cycle_started = time.monotonic()
                images, decision = cameras.read()
                joints, _ = read_arm_state(robot)
                gripper_raw = read_gripper_observation(robot, is_study, gripper_mapping)
                if decision is not None and args.execute:
                    require(time.monotonic_ns() <= decision, 'Camera and robot observations missed the decision deadline')
                if decision is not None and previous_decision is not None:
                    gap = decision - previous_decision
                    if gap <= 0 or gap > 1.5e9 * frame_period:
                        cached_actions = None
                previous_decision = decision

                current_hybrid_phase = 1
                if args.inference_mode == 'hybrid':
                    current_hybrid_phase = (1 if time.monotonic() - control_started < args.hybrid_phase1_seconds else 2)
                    replan_steps = (args.hybrid_phase1_action_steps if current_hybrid_phase == 1
                                    else args.hybrid_phase2_action_steps)
                phase_changed = args.inference_mode == 'hybrid' and current_hybrid_phase != hybrid_phase
                if phase_changed:
                    cached_actions = None
                    cached_action_index = 0
                    hybrid_phase = current_hybrid_phase

                if (args.inference_mode == 'temporal'
                        or cached_actions is None
                        or cached_action_index >= len(cached_actions)
                        or (args.inference_mode == 'replan'
                            and cached_action_index >= replan_steps)
                        or (args.inference_mode == 'hybrid'
                            and cached_action_index >= replan_steps)):
                    cached_actions = predict(torch, policy, preprocessor, postprocessor, amp_dtype,
                                             images, joints, gripper_raw, refinement_steps)
                    cached_action_index = 0
                if args.inference_mode == 'temporal':
                    chunk_tensor = torch.as_tensor(cached_actions, dtype=torch.float32, device=args.device).unsqueeze(0)
                    proposed = ensembler.update(chunk_tensor)[0].detach().cpu().numpy()
                else:
                    proposed = cached_actions[cached_action_index]
                    cached_action_index += 1
                decision_lag_ms = ''
                if decision is not None:
                    wait_seconds = (decision - time.monotonic_ns()) / 1e9
                    if wait_seconds > 0:
                        time.sleep(wait_seconds)
                    decision_lag_ms = (time.monotonic_ns() - decision) / 1e6
                    if args.execute:
                        require(decision_lag_ms < frame_period * 1000, 'Study action missed its frame window')
                elapsed_ms = (time.monotonic() - cycle_started) * 1000
                if args.execute and elapsed_ms > args.max_loop_ms:
                    raise RuntimeError(
                        f'Control cycle took {elapsed_ms:.1f} ms (limit {args.max_loop_ms:.1f} ms); '
                        'action was not sent')
                target = proposed[:6].copy()
                joint_code = gripper_code_out = ''
                gripper_label = '' if is_study else int(np.clip(np.rint(proposed[6]), 0, 2))
                grip_target = round(float(proposed[6])) if is_study else gripper_label
                gripper_position = ''

                if args.execute:
                    if is_study and args.gripper_mode == 'policy':
                        require(1 <= grip_target <= 1000, 'Study gripper target is outside SDK range 1..1000')
                    current = np.asarray(joints, dtype=float)
                    require(np.all(current >= joint_min) and np.all(current <= joint_max),
                            'Measured joint state is outside reported limits; refusing to command motion')
                    target = np.clip(target,
                                     np.maximum(current - args.max_joint_step_deg, joint_min),
                                     np.minimum(current + args.max_joint_step_deg, joint_max))
                    joint_code = robot.rm_movej_canfd(target.tolist(), False)
                    require(joint_code == 0, f'Angle pass-through failed (API error {joint_code})')

                    if args.gripper_mode == 'policy':
                        if grip_target == candidate_label:
                            candidate_frames += 1
                        else:
                            candidate_label, candidate_frames = grip_target, 1
                        if candidate_frames >= args.gripper_confirm_frames and candidate_label != previous_gripper_label:
                            gripper_position = candidate_label if is_study else gripper_mapping[candidate_label]
                            gripper_code_out = robot.rm_set_gripper_position(
                                gripper_position, block=False, timeout=0)
                            require(gripper_code_out == 0,
                                    f'Gripper command failed (API error {gripper_code_out})')
                            previous_gripper_label = candidate_label

                writer.writerow([datetime.now(timezone.utc).isoformat(), json.dumps(joints),
                                 json.dumps(proposed[:6].tolist()), json.dumps(target.tolist()),
                                 gripper_raw, float(proposed[6]), gripper_label, gripper_position,
                                 joint_code, gripper_code_out, decision_lag_ms])
                if count % args.fps == 0:
                    print(f"step={count} state={np.round(joints, 2).tolist()} "
                          f"action={np.round(proposed[:6], 2).tolist()} "
                          f"gripper_raw={proposed[6]:.3f} label={gripper_label}", flush=True)
                count += 1
                log_file.flush()
                remaining = frame_period - (time.monotonic() - cycle_started)
                if remaining > 0:
                    time.sleep(remaining)
        except KeyboardInterrupt:
            print('\nStopped by Ctrl+C')
        finally:
            log_file.close()
    finally:
        if handle is not None and getattr(handle, 'id', 0) > 0:
            if args.execute:
                try:
                    stop_code = robot.rm_set_arm_slow_stop()
                    if stop_code == 0:
                        print('Arm slow-stop command sent on exit', flush=True)
                    else:
                        print(f'WARNING: arm slow-stop failed (API error {stop_code}); '
                              'use the physical emergency stop if motion continues', flush=True)
                except Exception as exc:
                    print(f'WARNING: could not send arm slow-stop ({exc}); '
                          'use the physical emergency stop if motion continues', flush=True)
            try:
                robot.rm_delete_robot_arm()
            except Exception as exc:
                print(f'WARNING: failed to disconnect RealMan SDK cleanly ({exc})', flush=True)
        cameras.close()


if __name__ == '__main__':
    try:
        run(parse_args())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
