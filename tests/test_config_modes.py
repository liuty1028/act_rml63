from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import evaluate
import act_study
from act_cli import resolve_command
from act_study import load_settings
from infer_robot import parse_args


class ConfigModeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def save(self, name, config):
        path = self.root / name
        path.write_text(yaml.safe_dump(config), encoding='utf-8')
        return path

    def test_study_and_live_entry_points_default_to_m3(self):
        for operation in ('train', 'replay'):
            with self.subTest(operation=operation), patch.object(act_study, 'configure_device'), \
                    patch.object(act_study, operation) as entry_point:
                act_study.main([operation])
                args, settings = entry_point.call_args.args
                self.assertEqual(args.config, ROOT / 'configs/act_study/m3.yaml')
                self.assertEqual((settings['group'], settings['device'], settings['chunk_size']), ('m3', 'cuda', 50))
        live = parse_args([])
        self.assertEqual((live.expected_group, live.device, live.execute), ('m3', 'cuda', False))
        self.assertEqual(parse_args(['--config', 'configs/train.yaml']).expected_group, 'act')
        self.assertEqual(parse_args(['--config', 'configs/act_study/m1.yaml']).expected_group, 'm1')

    def test_short_commands_select_each_model_for_the_requested_operation(self):
        for model in ('act', 'm0', 'm1', 'm2', 'm3'):
            for operation in ('train', 'replay', 'infer'):
                with self.subTest(model=model, operation=operation):
                    command = resolve_command(operation, [model])
                    path = Path(command[command.index('--config') + 1])
                    preset = 'train.yaml' if model == 'act' else f'{model}.yaml'
                    self.assertEqual(path.name, preset)
                    target = ('infer_robot.py' if operation == 'infer' else 'act_study.py' if model != 'act'
                              else 'train.py' if operation == 'train' else 'evaluate.py')
                    self.assertEqual(Path(command[0]).name, target)
        command = resolve_command('replay', ['--model', 'm2', '--device', 'cpu'])
        self.assertEqual(command[-2:], ['--device', 'cpu'])
        self.assertEqual(resolve_command('infer', [])[-1], str(ROOT / 'configs/act_study/m3.yaml'))

    def test_short_commands_reject_extra_positional_and_mismatched_yaml(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            resolve_command('infer', ['m3', 'open_door'])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            resolve_command('infer', ['m1', '--config', 'configs/act_study/m3.yaml'])

    def test_study_training_reads_output_and_resume_supersedes_yaml_parent(self):
        config = ROOT / 'configs/act_study/m3.yaml'
        args = SimpleNamespace(config=config, operation='train', device='cpu', precision=None,
                               resume=self.root / 'pretrained_model')
        settings = load_settings(args)
        self.assertEqual(args.output, 'runs/act_study_h50/m3')
        self.assertIsNone(args.parent_checkpoint)
        self.assertEqual(settings['chunk_size'], 50)
        self.assertEqual(settings['mixed_precision'], 'no')
        self.assertNotIn('replay', settings)
        self.assertNotIn('robot_inference', settings)

    def test_study_replay_and_robot_read_independent_yaml_overrides(self):
        config = yaml.safe_load((ROOT / 'configs/act_study/m3.yaml').read_text(encoding='utf-8'))
        config['replay'].update(device='cpu', episode=2, execution_steps=6, compare_zero=True)
        config['robot_inference'].update(camera_serial='00123', fixed_camera_serial='00456',
                                         refinement_steps=2, max_loop_ms=80.0)
        path = self.save('m3.yaml', config)
        replay = SimpleNamespace(config=path, operation='replay', device=None, precision=None, compare_zero=False)
        settings = load_settings(replay)
        self.assertEqual(settings['device'], 'cpu')
        self.assertEqual((replay.episode, replay.execution_steps, replay.compare_zero), (2, 6, False))
        live = parse_args(['--config', str(path), '--refinement-steps', '0'])
        self.assertEqual((live.expected_group, live.device), ('m3', 'cuda'))
        self.assertEqual((live.camera_serial, live.fixed_camera_serial), ('00123', '00456'))
        self.assertEqual((live.refinement_steps, live.max_loop_ms, live.execute), (0, 80, False))

    def test_original_evaluation_loads_yaml_checkpoint_and_cli_split_overrides_it(self):
        checkpoint = self.root / 'checkpoint'
        report = self.root / 'report.json'
        path = self.save('act.yaml', {
            'evaluation': {'checkpoint': str(checkpoint), 'report': str(report), 'device': 'cpu', 'split': 'train'},
        })
        with patch.object(sys, 'argv', ['evaluate', '--config', str(path), '--split', 'test']), \
                patch.object(evaluate, 'evaluate') as evaluate_model:
            self.assertEqual(evaluate.main(), 0)
        args, _ = evaluate_model.call_args.args
        self.assertEqual((args.checkpoint, args.report), (checkpoint, report))
        self.assertEqual((args.device, args.precision, args.split), ('cpu', 'fp32', 'test'))
