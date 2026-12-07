"""Command line: the same steps as the notebook, for long runs outside Jupyter.

  python -m eurosat train --models all             train the sat-trained and fine-tuned baselines
  python -m eurosat run --mode full                 run or resume the benchmark
"""
import argparse
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog='eurosat')
    commands = parser.add_subparsers(dest='command', required=True)
    storage = Path(os.environ.get('EUROSAT_STORAGE', str(Path.cwd())))

    experiment = commands.add_parser('run', help='Run or resume the benchmark')
    experiment.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    experiment.add_argument('--models', nargs='+', default=['all'])
    experiment.add_argument('--baselines', nargs='+', default=['all'])
    experiment.add_argument('--tracks', nargs='+', type=int, default=[1, 2, 3])
    experiment.add_argument('--no-view-sweep', action='store_true')
    experiment.add_argument('--manifest', type=Path)
    experiment.add_argument('--storage', type=Path, default=storage)

    train = commands.add_parser('train', help='Train the sat-trained and fine-tuned baselines on the six base classes')
    train.add_argument('--models', nargs='+', default=['all'])
    train.add_argument('--baselines', nargs='+', default=['all'], help='sat_trained, finetuned or all')
    train.add_argument('--manifest', type=Path)
    train.add_argument('--storage', type=Path, default=storage)
    train.add_argument('--workers', type=int, default=4, help='image-loading processes')
    train.add_argument('--smoke', action='store_true', help='2 batches per epoch, saved separately')
    train.add_argument('--overwrite', action='store_true', help='retrain even if weights already exist')
    args = parser.parse_args(argv)

    from .config import BASELINES, MODEL_IDS, TRAINED_BASELINES, Config
    models = list(MODEL_IDS) if args.models == ['all'] else args.models
    manifest = args.manifest or args.storage / 'splits_manifest.json'
    scratch = args.storage / 'data/extracted'
    if args.command == 'train':
        from .training import train_baselines
        baselines = list(TRAINED_BASELINES) if args.baselines == ['all'] else args.baselines
        return train_baselines(models, baselines, args.storage, scratch, manifest, workers=args.workers,
                               smoke=args.smoke, overwrite=args.overwrite)

    from .experiments import run
    from .preprocessing.manifest import prepare_manifest_data
    baselines = list(BASELINES) if args.baselines == ['all'] else args.baselines
    config = Config.for_mode(args.mode, models=models, baselines=baselines, tracks=args.tracks,
                             view_sweep=not args.no_view_sweep)
    prepared = prepare_manifest_data(args.storage, scratch, config, manifest)
    return run(config, args.storage, prepared, target='local')
