"""python -m experiments.stylometry.scale_run prepare|evaluate|all --config ..."""
import argparse
from .scale_data import prepare, read


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('command', choices=['prepare', 'evaluate', 'all'])
    parser.add_argument('--config', default='experiments/stylometry/scale.json')
    args = parser.parse_args()
    config = read(args.config)
    if args.command in ('prepare', 'all'):
        prepare(config)
    if args.command in ('evaluate', 'all'):
        from .scale_eval import run
        run(config)


if __name__ == '__main__':
    main()
