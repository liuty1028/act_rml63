#!/usr/bin/env python3
"""Select an ACT model before launching a project command."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from project_config import DEFAULT_CONFIG, DEFAULT_STUDY_CONFIG, ROOT, STUDY_GROUPS, read_model_yaml, resolve_path


MODELS = ('act', *STUDY_GROUPS, 'm8')
OPERATIONS = ('train', 'replay', 'infer', 'evaluate')


def resolve_command(operation, arguments):
    if operation not in OPERATIONS:
        raise ValueError(f'Unknown operation: {operation}')
    parser = argparse.ArgumentParser(
        prog=f'run.sh {operation}', add_help=False,
        usage=f'./run.sh {operation} [act|m0|m1|m2|m3|m8] [options]',
    )
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--config', type=Path)
    selection, forwarded = parser.parse_known_args(arguments)
    model = selection.model
    if forwarded and not forwarded[0].startswith('-'):
        if model is not None:
            parser.error('Specify the model once, as a positional argument or with --model')
        model = forwarded.pop(0)
        if model not in MODELS:
            parser.error(f'Unknown model: {model}. Choose from {", ".join(MODELS)}')
    if forwarded and not forwarded[0].startswith('-'):
        parser.error(f'Unexpected argument after model: {forwarded[0]}')

    try:
        if selection.config is not None:
            config = resolve_path(selection.config)
            configured_model = read_model_yaml(config).get('group', 'act')
            if configured_model not in MODELS:
                raise ValueError(f'Unknown model in {config}: {configured_model}')
            if model is not None and model != configured_model:
                raise ValueError(f'Model {model} differs from the model in {config}: {configured_model}')
            model = configured_model
        else:
            model = model or ('act' if operation == 'evaluate' else DEFAULT_STUDY_CONFIG.stem)
            config = DEFAULT_CONFIG if model == 'act' else ROOT / 'configs/act_study' / f'{model}.yaml'
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if operation == 'infer':
        entry = ['infer_robot.py']
    elif model != 'act':
        entry = ['act_study.py', 'train' if operation == 'train' else 'replay']
    elif operation == 'evaluate':
        entry = ['pipeline.py', 'evaluate']
    else:
        entry = ['train.py' if operation == 'train' else 'evaluate.py']
    if any(flag in ('-h', '--help') for flag in forwarded):
        parser.print_usage()
        print('Select a model with its name or --model {act,m0,m1,m2,m3,m8}.', flush=True)
    return [str(Path(__file__).with_name(entry[0])), *entry[1:], '--config', str(config), *forwarded]


if __name__ == '__main__':
    command = resolve_command(sys.argv[1], sys.argv[2:])
    os.execv(sys.executable, [sys.executable, '-u', *command])
