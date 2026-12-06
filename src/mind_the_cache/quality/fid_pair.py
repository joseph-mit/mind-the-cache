"""Matched pretrained FID-50K for baseline and contiguous cache writes.

Run on an NVIDIA GPU after ``mind-the-cache prepare --with-fid-stats``:
    mind-the-cache fid-pair --output runs/fid50k-pair

The existing Experiment sampler, decoder, preprocessing, and FID implementation
are reused unchanged. The original pretrained replay tolerance gates both paths.
"""
import argparse
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from mind_the_cache import __version__
from mind_the_cache.assets import REQUIRED, prepared, resolve
from mind_the_cache.benchmarks.fusion.proposals import Experiment


def check_orders(assets_path, count):
    order_path = resolve(assets_path, names=REQUIRED)['orders']
    orders = np.asarray(json.loads(order_path.read_text()), dtype=np.int64)
    if orders.ndim != 2 or orders.shape[1] != 256 or len(orders) < count:
        raise ValueError(f'{order_path}: need at least {count} complete 256-token orders')
    if not np.all(np.sort(orders[:count], axis=1) == np.arange(256)):
        raise ValueError(f'{order_path}: first {count} orders must be permutations of 0..255')
    print(f'Validated {count} of {len(orders)} generation orders from {order_path}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=None, help='asset manifest (default: the one written by prepare)')
    parser.add_argument('--fid-stats', type=Path, default=prepared('fid_stats'))
    parser.add_argument('--output', type=Path, default=None,
                        help='New result directory; defaults to a timestamped directory under runs/')
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--batch', type=int, default=16,
                        help='Output images per forward batch; lower if H20 memory is insufficient')
    args = parser.parse_args(argv)
    if args.batch < 1 or args.batch > 50000:
        parser.error('--batch must be between 1 and 50000')
    if not torch.cuda.is_available():
        parser.error('Run on an allocated NVIDIA GPU')
    if args.fid_stats is None or not Path(args.fid_stats).is_file():
        parser.error('Run mind-the-cache prepare --with-fid-stats first, or pass --fid-stats')
    check_orders(args.assets, 50000)
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        args.output = Path.cwd() / 'runs' / f'fid50k-pair-{stamp}'
    if args.output.exists():
        parser.error(f'Output directory already exists: {args.output}')

    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'torch', 'torch-fidelity')}
    print(f'mind-the-cache {__version__}; GPU: {torch.cuda.get_device_name(0)}', flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    experiment_args = argparse.Namespace(
        assets=args.assets, output=args.output, batch_sizes=[args.batch],
        steps=[20], tune_batch=args.batch, quality_images=50000,
        quality_batch=args.batch, quality_seeds=[args.seed], fid_stats=args.fid_stats,
        atol=0.05, rtol=0.05,
    )
    experiment = Experiment(experiment_args)
    (args.output / 'run_config.json').write_text(json.dumps(dict(
        package_version=__version__, variants=['baseline', 'contiguous'], steps=20,
        images_per_variant=50000, seed=args.seed, batch=args.batch,
        cfg=4.8, precision='BF16 autocast', replay_atol=0.05,
        replay_rtol=0.05, gpu=torch.cuda.get_device_name(0),
        additional_versions=versions), indent=2) + '\n')
    experiment.make_references()
    for variant in ('baseline', 'contiguous'):
        if not experiment.validate(variant, (32, 4)):
            raise RuntimeError(f'{variant} failed pretrained replay; FID was not run. See correctness.jsonl')
    experiment.quality({name: (name, (32, 4)) for name in ('baseline', 'contiguous')})
    (args.output / 'COMPLETE.json').write_text(json.dumps(dict(
        package_version=__version__, measured=['baseline', 'contiguous'],
        images_per_variant=50000, seed=args.seed, replay_passed=True), indent=2) + '\n')
    print(f'FID-50K complete: {args.output / "quality_summary.jsonl"}', flush=True)
