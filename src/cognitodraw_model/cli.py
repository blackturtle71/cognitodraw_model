from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

from cognitodraw_model.logic.data import read_json
from cognitodraw_model.logic.facades import evaluate, predict, prepare, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Clock and cube drawing classifiers')
    commands = parser.add_subparsers(dest='command', required=True)
    preparation = commands.add_parser(
        'prepare', help='Extract final frames and validate paired data'
    )
    preparation.add_argument('--csv', type=pathlib.Path, required=True)
    preparation.add_argument('--gifs', type=pathlib.Path, required=True)
    preparation.add_argument('--output', type=pathlib.Path, required=True)
    for name in ('evaluate', 'train'):
        command = commands.add_parser(name)
        command.add_argument('--data', type=pathlib.Path, required=True)
        command.add_argument('--cache', type=pathlib.Path, required=True)
        command.add_argument('--output', type=pathlib.Path, required=True)
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    prediction = commands.add_parser(
        'predict', help='Predict from an exported GIF or full-screen PNG'
    )
    prediction.add_argument('--models', type=pathlib.Path, required=True)
    prediction.add_argument('--task', choices=('clock', 'cube'), required=True)
    prediction.add_argument('--image', type=pathlib.Path, required=True)
    prediction.add_argument('--metadata', type=pathlib.Path, required=True)
    prediction.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    try:
        if arguments.command == 'prepare':
            result = prepare(arguments.csv, arguments.gifs, arguments.output)
        elif arguments.command == 'evaluate':
            result = evaluate(arguments.data, arguments.cache, arguments.output, arguments.device)
        elif arguments.command == 'train':
            result = train(arguments.data, arguments.cache, arguments.output, arguments.device)
        else:
            result = predict(
                arguments.models,
                arguments.task,
                arguments.image,
                read_json(arguments.metadata),
                arguments.device,
            )
    except (ValueError, OSError, RuntimeError) as error:
        print(f'Error: {error}', file=sys.stderr)
        raise SystemExit(1) from error
    print(json.dumps(result, indent=2, allow_nan=False))
