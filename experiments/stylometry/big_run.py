"""python -m experiments.stylometry.big_run prepare|train|all [--arms a b] [--resume] --config ..."""
import argparse
from .big_data import prepare
from .scale_data import read


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('command', choices=['prepare', 'train', 'all'])
    parser.add_argument('--config', default='experiments/stylometry/big.json')
    parser.add_argument('--arms', nargs='*')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = read(args.config)
    if args.command in ('prepare', 'all'):
        prepare(config)
    if args.command in ('train', 'all'):
        from .big_train import run
        run(config, args.arms, args.resume)


if __name__ == '__main__':
    main()
