"""Exploratory FID-5K measurement, independent of the rejected heuristic screen."""
import argparse
import json
from pathlib import Path
import torch
from mind_the_cache.assets import prepared
from mind_the_cache.benchmarks.fusion.proposals import Experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=None, help='asset manifest (default: the one written by prepare)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exploratory', action='store_true', required=True,
                        help='Acknowledge unresolved pretrained replay differences; this does not validate correctness')
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error('NVIDIA CUDA required')
    args.batch_sizes=[16]; args.steps=[20]; args.tune_batch=16
    args.quality_images=5000; args.quality_batch=16; args.quality_seeds=[101,202,303]
    args.fid_stats = getattr(args, 'fid_stats', None) or prepared('fid_stats')
    experiment=Experiment(args)
    variants={name:(name,(32,4)) for name in ('baseline','sdpa_math','query_buffer_triton','fused_query')}
    note='Exploratory FID measurement. Pretrained-model replay mismatches remain unresolved; no correctness or quality-equivalence claim.'
    (experiment.out/'measurement_status.json').write_text(json.dumps(dict(note=note,variants=list(variants)),indent=2))
    experiment.quality(variants)
    (experiment.out/'COMPLETE.json').write_text(json.dumps(dict(measured=list(variants),note=note),indent=2))
