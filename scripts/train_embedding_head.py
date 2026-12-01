"""Train the fixed competition-English projection from prepared features."""
from pathlib import Path
import argparse
import sys
from pipeline_paths import HEAD_OUTPUT, PREPARED_HEAD, require_default_input
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', help=f'Prepared rows.csv/face.npy/voice.npy directory (default: {PREPARED_HEAD})')
    parser.add_argument('--output', default=HEAD_OUTPUT,
        help=f'Run directory for checkpoints and checkpoint recovery (default: {HEAD_OUTPUT})')
    args = parser.parse_args()
    if args.data is None:
        args.data = PREPARED_HEAD
        if not (Path(args.output) / 'complete.json').exists():
            require_default_input(parser, args.data, 'scripts/prepare_embedding_head_data.py')
            for filename in ('rows.csv', 'face.npy', 'voice.npy', 'DATA_READY.json'):
                require_default_input(parser, Path(args.data) / filename, 'scripts/prepare_embedding_head_data.py')
    from flag2027.embedding_head.training import train
    train(args.data, args.output)


if __name__ == '__main__':
    main()
