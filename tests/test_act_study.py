import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from act_study import ActionQueue, file_hash, phase_optimizer, verify_payload
from act_study_model import (
    ACTStudyConfig, ACTStudyPolicy, DEPTH_KEY, RGB_KEYS, depth_model_input, flow_matching_loss, integrate_flow,
)
from infer_robot import LiveCameras, predict, read_gripper_observation
from rml63_depth import HEIGHT, WIDTH, WristDepthRegistration


class ACTStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        torch.manual_seed(42)
        self.config = dict(
            device='cpu', chunk_size=4, n_action_steps=2, pretrained_backbone_weights=None,
            dim_model=32, dim_feedforward=64, n_heads=4, n_encoder_layers=1,
            n_decoder_layers=1, n_vae_encoder_layers=1,
            input_features={**{key: PolicyFeature(FeatureType.VISUAL, (3, 64, 64)) for key in RGB_KEYS},
                            OBS_STATE: PolicyFeature(FeatureType.STATE, (7,))},
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (7,))},
        )
        self.batch = {key: torch.rand(2, 3, 64, 64) for key in RGB_KEYS}
        self.batch.update({OBS_STATE: torch.randn(2, 7), DEPTH_KEY: torch.full((2, 1, 64, 64), 0.6),
                           ACTION: torch.randn(2, 4, 7),
                           'action_is_pad': torch.tensor([[False, False, True, True], [False] * 4])})

    def test_zero_step_rgb_proposal_matches_original_act(self):
        original = ACTPolicy(ACTConfig(**self.config)).eval()
        study = ACTStudyPolicy(ACTStudyConfig(**self.config, use_refiner=True)).eval()
        study.model.load_state_dict(original.model.state_dict(), strict=True)
        expected = original.predict_action_chunk(self.batch)
        changed = self.batch | {ACTION: torch.ones_like(self.batch[ACTION]) * 123}
        with self.subTest(path='no expert dependence'):
            torch.testing.assert_close(study.predict_action_chunk(changed, refinement_steps=0), expected,
                                       rtol=0, atol=0)
        with self.subTest(path='zero step and unchanged gripper'):
            actual = study.predict_action_chunk(self.batch, refinement_steps=2)
            torch.testing.assert_close(actual[..., 6], expected[..., 6], rtol=0, atol=0)

    def test_depth_masks_invalid_values_and_changes_proposal(self):
        raw = torch.tensor([[[[0, float('nan'), 0.15, 0.825, 1.5, 2.0]]]])
        actual = depth_model_input(raw, 0.15, 1.5)
        torch.testing.assert_close(actual, torch.tensor([[[[0., 0., 0., 0.5, 1., 0.]],
                                                         [[0., 0., 1., 1., 1., 0.]]]]))
        study = ACTStudyPolicy(ACTStudyConfig(**self.config, use_depth=True)).eval()
        original = study.predict_action_chunk(self.batch)
        changed = self.batch | {DEPTH_KEY: torch.zeros_like(self.batch[DEPTH_KEY])}
        self.assertFalse(torch.allclose(study.predict_action_chunk(changed), original))
        token_count = study.model.encode_observation(self.batch)[0].shape[0]
        self.assertEqual(token_count, 1 + 2 * 4 + 16)

    def test_wrist_depth_registration_leaves_unrepresentable_pixels_invalid(self):
        stream = {'intrinsics': {'height': HEIGHT, 'width': WIDTH, 'fx': 600, 'fy': 600,
                                 'ppx': 320, 'ppy': 240, 'coeffs': [0] * 5}}
        registration = WristDepthRegistration({
            'depth_scale_m': 0.001,
            'streams': {'rgb': stream, 'depth': stream},
            'depth_to_rgb_extrinsics': {'rotation': np.eye(3).ravel(), 'translation_m': [0, 0, 0.002]},
        })
        raw = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
        raw[240, 319:322] = [65535, 65533, 750]
        registered = registration.register_mm(raw)
        np.testing.assert_array_equal(registered[240, 319:322, 0], [0, 65535, 752])
        self.assertEqual(np.count_nonzero(registered), 2)

    def test_joint_flow_and_act_losses_ignore_padded_targets(self):
        study = ACTStudyPolicy(ACTStudyConfig(**self.config, use_depth=True, use_refiner=True))
        changed = self.batch | {ACTION: self.batch[ACTION].masked_fill(self.batch['action_is_pad'][..., None], 10000)}
        torch.manual_seed(78)
        original = study.loss_terms(self.batch)
        torch.manual_seed(78)
        actual = study.loss_terms(changed)
        for key in original:
            torch.testing.assert_close(original[key], actual[key])
        gradients = torch.autograd.grad(original['flow'],
                                        (study.model.action_head.weight, study.model.depth_encoder[0].weight))
        self.assertTrue(all(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in gradients))

    def test_warmup_keeps_proposal_network_frozen(self):
        study = ACTStudyPolicy(ACTStudyConfig(**self.config, use_depth=True, use_refiner=True))
        weights = {key: value.clone() for key, value in study.model.state_dict().items()}
        optimizer = phase_optimizer(study, {'act_lr': 1e-5, 'refiner_lr': 1e-4}, 'warmup')
        self.assertFalse(study.model.training)
        study.loss_terms(self.batch, warmup=True)['flow'].backward()
        optimizer.step()
        self.assertTrue(all(parameter.grad is None for parameter in study.model.parameters()))
        for key, value in study.model.state_dict().items():
            torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
        self.assertTrue(any(parameter.grad is not None for parameter in study.refiner.parameters()))

    def test_bfloat16_forward_keeps_flow_loss_and_integrated_actions_in_float32(self):
        study = ACTStudyPolicy(ACTStudyConfig(**self.config, use_depth=True, use_refiner=True))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            terms = study.loss_terms(self.batch)
        self.assertEqual(terms['flow'].dtype, torch.float32)
        self.assertTrue(torch.isfinite(terms['flow']))
        terms['flow'].backward()
        self.assertTrue(torch.isfinite(study.model.action_head.weight.grad).all())
        with torch.autocast('cpu', dtype=torch.bfloat16):
            zero = study.predict_action_chunk(self.batch, refinement_steps=0)
            refined = study.predict_action_chunk(self.batch, refinement_steps=2)
        self.assertEqual(refined.dtype, torch.float32)
        self.assertTrue(torch.isfinite(refined).all())
        torch.testing.assert_close(refined[..., 6], zero[..., 6], rtol=0, atol=0)

    def test_euler_integrates_correct_dimensions_and_step_size(self):
        proposal = torch.randn(2, 4, 7)
        condition = torch.zeros(2, 8)
        times = []

        def constant_velocity(arm, original, obs, time):
            self.assertIs(original, proposal)
            self.assertIs(obs, condition)
            times.append(time[0].item())
            return torch.full_like(arm, 2)

        self.assertIs(integrate_flow(constant_velocity, proposal, condition, 0), proposal)
        self.assertEqual(times, [])
        actual = integrate_flow(constant_velocity, proposal, condition, 2)
        self.assertEqual(times, [0, 0.5])
        torch.testing.assert_close(actual[..., :6], proposal[..., :6] + 2)
        torch.testing.assert_close(actual[..., 6], proposal[..., 6], rtol=0, atol=0)

        class Oracle:
            def __call__(self, arm, original, obs, time):
                return torch.full_like(arm, 2)

        target = proposal + 2
        loss = flow_matching_loss(Oracle(), proposal, target, condition, self.batch['action_is_pad'],
                                  torch.tensor([0.25, 0.75]))
        torch.testing.assert_close(loss, torch.zeros_like(loss))

    def test_replay_queue_uses_only_prefix_and_reset_drops_actions(self):
        queue = ActionQueue(2)
        queue.fill(torch.tensor([[0], [1], [2], [3]]))
        self.assertEqual(queue.next().item(), 0)
        queue.reset()
        queue.fill(torch.tensor([[10], [11], [12], [13]]))
        self.assertEqual([queue.next().item(), queue.next().item()], [10, 11])
        self.assertFalse(queue.actions)

    def test_prepared_payload_verification_detects_edits_through_symlinks(self):
        with TemporaryDirectory() as temporary:
            source, prepared = (Path(temporary) / name for name in ('source', 'prepared'))
            (source / 'data').mkdir(parents=True)
            prepared.mkdir()
            (prepared / 'data').symlink_to(source / 'data', target_is_directory=True)
            file = source / 'data/part.parquet'
            file.write_bytes(b'data before training')
            expected = {'data/part.parquet': file_hash(file)}
            first = verify_payload(prepared, expected)
            file.write_bytes(b'data after training')
            self.assertNotEqual(verify_payload(prepared, None), first)
            with self.assertRaisesRegex(ValueError, 'Prepared dataset payload changed'):
                verify_payload(prepared, expected)

    def test_live_inputs_match_policy_inputs_and_use_raw_gripper_feedback(self):
        config = ACTStudyConfig(**self.config, use_depth=True, use_refiner=True, refinement_steps=2)
        policy = ACTStudyPolicy(config)
        images = {key: np.full((64, 64, 3), 128, dtype=np.uint8) for key in RGB_KEYS}
        images[DEPTH_KEY] = np.full((64, 64, 1), 0.6, dtype=np.float32)
        robot = SimpleNamespace(rm_get_gripper_state=lambda: (0, {'actpos': -4}))
        raw = read_gripper_observation(robot, True, None)
        expected = {key: torch.full((1, 3, 64, 64), 128 / 255) for key in RGB_KEYS}
        expected.update({DEPTH_KEY: torch.full((1, 1, 64, 64), 0.6), OBS_STATE: torch.tensor([[0.] * 6 + [-4.]])})
        actual = predict(torch, policy, lambda batch: batch, lambda output: output, None, images,
                         [0] * 6, raw, refinement_steps=0)
        torch.testing.assert_close(torch.from_numpy(actual), policy.predict_action_chunk(expected, refinement_steps=0)[0])

    def test_live_camera_pair_uses_closest_matching_fixed_frame_and_meter_depth(self):
        def frame(timestamp, data, domain='host'):
            return SimpleNamespace(get_frame_timestamp_domain=lambda: domain, get_timestamp=lambda: timestamp,
                                   get_data=lambda: data)

        color = np.array([[[0, 0, 255]]], dtype=np.uint8)
        depth = np.array([[600]], dtype=np.uint16)
        rs = SimpleNamespace(timestamp_domain=SimpleNamespace(global_time='host', system_time='system'))
        cameras = LiveCameras(rs, SimpleNamespace(fps=30), study=True, use_depth=True)
        frames = SimpleNamespace(get_color_frame=lambda: frame(1000, color),
                                 get_depth_frame=lambda: frame(1000.5, depth))
        cameras.wrist = SimpleNamespace(wait_for_frames=lambda **_: frames)
        cameras.fixed_frame = frame(990, color * 0)
        fixed = SimpleNamespace(get_color_frame=lambda: frame(1005, color))
        cameras.fixed = SimpleNamespace(try_wait_for_frames=lambda _: (True, fixed))
        cameras.registration = SimpleNamespace(register_mm=lambda raw: raw[..., None])
        with patch('infer_robot.time.time_ns', return_value=1_010_000_000), \
                patch('infer_robot.time.monotonic_ns', return_value=2_010_000_000):
            images, deadline = cameras.read()
        self.assertEqual(deadline, 2_075_000_000)
        self.assertEqual(images[RGB_KEYS[0]].tolist(), [[[255, 0, 0]]])
        np.testing.assert_allclose(images[DEPTH_KEY], [[[0.6]]])
        with self.assertRaisesRegex(ValueError, 'common host clock'):
            cameras.timestamp_ns(frame(1000, color, domain='device'))
