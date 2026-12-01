import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_STATE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from act_cli import resolve_command
from act_m8_model import ACTM8Config, ACTM8Policy, depth_patch_statistics
from act_study import compare_settings, phase_optimizer
from act_study_model import DEPTH_KEY, RGB_KEYS
from infer_robot import LiveCameras, parse_args, predict
from project_config import load_study_config


class M8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def make_policy(self, *, use_depth):
        return ACTM8Policy(ACTM8Config(
            input_mode='rgb2d' if use_depth else 'rgb2', use_depth=use_depth,
            input_features={**{key: PolicyFeature(FeatureType.VISUAL, (3, 30, 44)) for key in RGB_KEYS},
                            OBS_STATE: PolicyFeature(FeatureType.STATE, (7,))},
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (7,))},
            device='cpu', image_height=32, image_width=48, chunk_size=4, n_action_steps=2,
            dim_model=16, n_heads=4, dim_feedforward=24, n_encoder_layers=1, n_decoder_layers=1,
            n_vae_encoder_layers=1, use_vae=False, dropout=0, use_refiner=True,
            refinement_steps=2, refiner_hidden_dim=16,
        ))

    def test_formal_presets_and_model_defaults(self):
        default = ACTM8Config(device='cpu')
        self.assertEqual((default.chunk_size, default.n_action_steps), (50, 4))
        self.assertTrue(default.use_refiner)
        self.assertEqual(default.refinement_steps, 2)
        for name, mode, full in (('m8', 'rgb2d', False), ('m8_rgb2', 'rgb2', False),
                                 ('m8_full', 'rgb2d', True), ('m8_rgb2_full', 'rgb2', True)):
            with self.subTest(preset=name):
                settings, modes = load_study_config(f'configs/act_study/{name}.yaml')
                self.assertEqual(settings['vision_backbone'], 'dinov3_vits16')
                self.assertEqual(settings['dinov3_weights'],
                                 'weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth')
                self.assertEqual((settings['image_height'], settings['image_width']),
                                 (480, 640) if full else (384, 512))
                self.assertEqual((settings['input_mode'], settings['chunk_size'], settings['execution_steps']),
                                 (mode, 50, 4))
                self.assertEqual((settings['dim_model'], settings['n_heads'], settings['dim_feedforward']),
                                 (512, 8, 3200))
                self.assertEqual((settings['n_encoder_layers'], settings['n_decoder_layers'],
                                  settings['n_vae_encoder_layers']), (4, 1, 4))
                self.assertEqual((settings['base_steps'], settings['warmup_steps'], settings['steps']),
                                 (50_000, 1_000, 50_000))
                self.assertEqual(settings['batch_size'], 4)
                variant = '_full' if full else ''
                checkpoint = f'runs/m8_{mode}_dinov3{variant}_h50/joint-050000/pretrained_model'
                self.assertEqual(modes['replay']['checkpoint'], checkpoint)
                self.assertEqual(modes['robot_inference']['checkpoint'], checkpoint)
                self.assertIsNone(modes['robot_inference']['replan_action_steps'])

    def test_resume_accepts_moved_initialization_weights(self):
        current, _ = load_study_config('configs/act_study/m8.yaml')
        original = current | {'dinov3_weights': '.cache/torch/hub/checkpoints/old_location.pth'}
        compare_settings(original, current)
        with self.assertRaisesRegex(ValueError, 'vision_backbone'):
            compare_settings(original, current | {'vision_backbone': 'dinov2_vits14'})

    def test_backbone_validates_patch_size_for_new_and_legacy_checkpoints(self):
        with self.assertRaisesRegex(ValueError, 'multiples of 16'):
            ACTM8Config(device='cpu', image_height=252, image_width=336)
        v2 = ACTM8Config(device='cpu', vision_backbone='dinov2_vits14', image_height=252, image_width=336)
        self.assertEqual(v2.vision_backbone, 'dinov2_vits14')

    def test_main_encoder_attention_keeps_checkpoint_parameters_without_returning_weights(self):
        attention = self.make_policy(use_depth=True).model.encoder.layers[0].self_attn.eval()
        reference = torch.nn.MultiheadAttention(16, 4).eval()
        reference.load_state_dict(attention.state_dict(), strict=True)
        tokens = torch.randn(12, 2, 16)
        positions = torch.randn(12, 1, 16)
        actual, weights = attention(tokens + positions, tokens + positions, tokens)
        expected, _ = reference(tokens + positions, tokens + positions, tokens)
        self.assertIsNone(weights)
        torch.testing.assert_close(actual, expected)

    def test_live_inference_rejects_unexpected_action_horizon(self):
        policy = SimpleNamespace(config=SimpleNamespace(device='cpu', chunk_size=50),
                                 predict_action_chunk=lambda batch: torch.zeros((1, 100, 7)))
        images = {key: np.zeros((30, 44, 3), dtype=np.uint8) for key in RGB_KEYS}
        with self.assertRaisesRegex(ValueError, r'Expected action shape \(1, 50, 7\)'):
            predict(torch, policy, lambda batch: batch, lambda actions: actions, None, images, [0] * 6, 1)

    def test_patch_depth_uses_valid_pixels_and_native_uneven_regions(self):
        raw = torch.tensor([[[[0., 0.5, 0.75], [float('nan'), 1.0, 1.25]]]])
        actual = depth_patch_statistics(raw, 0.25, 1.25, (1, 2))
        expected = torch.tensor([[[[0., 0., 0.], [0.625, 0.4375, 1.]]]])
        torch.testing.assert_close(actual, expected)
        half = depth_patch_statistics(raw[..., :2], 0.25, 1.25, (1, 1))
        torch.testing.assert_close(half, torch.tensor([[[[0.5, 0.375, 0.5]]]]))

    def test_rgb_ignores_depth_and_m8_flow_preserves_gripper(self):
        torch.manual_seed(7)
        rgb = self.make_policy(use_depth=False)
        rgbd = self.make_policy(use_depth=True)
        missing, unexpected = rgbd.load_state_dict(rgb.state_dict(), strict=False)
        self.assertTrue(missing and all(key.startswith('model.depth_projection.') for key in missing))
        self.assertEqual(unexpected, [])
        batch = {key: torch.rand(1, 3, 30, 44) for key in RGB_KEYS}
        batch[OBS_STATE] = torch.randn(1, 7)
        zeros = {**batch, DEPTH_KEY: torch.zeros(1, 1, 30, 44)}
        valid = {**batch, DEPTH_KEY: torch.full((1, 1, 30, 44), 0.6)}

        original = rgb.predict_action_chunk(batch, refinement_steps=0)
        torch.testing.assert_close(rgb.predict_action_chunk(valid, refinement_steps=0), original)
        torch.testing.assert_close(rgbd.predict_action_chunk(zeros, refinement_steps=0), original)
        proposal = rgbd.predict_action_chunk(valid, refinement_steps=0)
        self.assertEqual(proposal.shape, (1, 4, 7))
        self.assertFalse(torch.allclose(proposal, original))
        self.assertEqual(rgb.model.encode_observation(batch)[0].shape, rgbd.model.encode_observation(valid)[0].shape)
        refined = rgbd.predict_action_chunk(valid)
        torch.testing.assert_close(refined[..., 6], proposal[..., 6], rtol=0, atol=0)
        self.assertFalse(torch.allclose(refined[..., :6], proposal[..., :6]))

    def test_m8_base_warmup_and_joint_isolate_gradients(self):
        torch.manual_seed(11)
        policy = self.make_policy(use_depth=True)
        batch = {key: torch.rand(1, 3, 30, 44) for key in RGB_KEYS}
        batch.update({OBS_STATE: torch.randn(1, 7), ACTION: torch.randn(1, 4, 7),
                      DEPTH_KEY: torch.full((1, 1, 30, 44), 0.6),
                      'action_is_pad': torch.tensor([[False, False, True, True]])})
        settings = {'act_lr': 1e-4, 'backbone_lr': 1e-5, 'refiner_lr': 1e-4}
        base = phase_optimizer(policy, settings, 'base')
        terms = policy.loss_terms(batch, include_flow=False)
        self.assertNotIn('flow', terms)
        terms['act'].backward()
        base.step()
        router = policy.model.decoder.layers[0].ffn.router.weight
        self.assertGreater(router.grad.abs().sum(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in policy.refiner.parameters()))

        warmup = phase_optimizer(policy, settings, 'warmup')
        policy.loss_terms(batch, warmup=True)['flow'].backward()
        warmup.step()
        self.assertTrue(all(parameter.grad is None for parameter in policy.model.parameters()))
        self.assertTrue(any(parameter.grad is not None for parameter in policy.refiner.parameters()))

        phase_optimizer(policy, settings, 'joint')
        terms = policy.loss_terms(batch)
        projection_gradient, = torch.autograd.grad(terms['flow'], policy.model.depth_projection[0].weight)
        self.assertTrue(torch.isfinite(projection_gradient).all())
        self.assertGreater(projection_gradient.abs().sum(), 0)
        self.assertTrue(all(not parameter.requires_grad for parameter in policy.model.backbone.parameters()))
        self.assertFalse(policy.model.backbone.training)

    def test_rgb2_live_path_reads_only_color_and_selects_preset(self):
        config = 'configs/act_study/m8_rgb2.yaml'
        settings, _ = load_study_config(config)
        self.assertEqual((settings['input_mode'], settings['use_depth']), ('rgb2', False))
        command = resolve_command('infer', ['m8', '--config', config])
        args = parse_args(command[1:])
        self.assertEqual((args.expected_group, args.expected_input_mode), ('m8', 'rgb2'))
        rs = SimpleNamespace(timestamp_domain=SimpleNamespace(global_time='host', system_time='system'))
        frame = SimpleNamespace(get_frame_timestamp_domain=lambda: 'host', get_timestamp=lambda: 1000,
                                get_data=lambda: np.full((1, 1, 3), 42, dtype=np.uint8))
        frames = SimpleNamespace(get_color_frame=lambda: frame)
        cameras = LiveCameras(rs, args, study=True, use_depth=False, require_depth_pair=False)
        with patch.object(cameras, 'start', return_value=(None, None)) as start:
            cameras.open()
        self.assertFalse(start.call_args_list[0].kwargs['depth'])
        cameras.wrist = SimpleNamespace(wait_for_frames=lambda **_: frames)
        cameras.fixed_frame = frame
        with patch('infer_robot.time.time_ns', return_value=1_010_000_000), \
                patch('infer_robot.time.monotonic_ns', return_value=2_010_000_000):
            images, _ = cameras.read()
        self.assertEqual(tuple(images), RGB_KEYS)


if __name__ == '__main__':
    unittest.main()
