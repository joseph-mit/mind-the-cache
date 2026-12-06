"""L40S partial-fusion comparison. Numerical failures remain explicit."""
import argparse
import json
from pathlib import Path
import torch
from mind_the_cache.assets import prepared
from mind_the_cache.benchmarks.fusion.proposals import (
    PACKAGE, Experiment, ReplayTrace, emit, file_hash, set_variant,
)

VARIANTS = ['baseline', 'indexed_control', 'contiguous', 'cached_triton',
            'query_buffer_triton', 'fused_query', 'split_rows_triton',
            'split_projection_control', 'query_only_fused']


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, default=None, help='asset manifest (default: the one written by prepare)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[16])
    p.add_argument('--steps', type=int, nargs='+', default=[20, 32])
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeats', type=int, default=9)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        p.error('NVIDIA CUDA required')
    if min(args.batch_sizes + [args.warmup, args.repeats]) < 1 or any(s not in (20, 32) for s in args.steps):
        p.error('Positive batches/warmup/repeats and steps 20 or 32 required')
    args.quality_images = 0
    args.tune_batch = max(args.batch_sizes)
    args.fid_stats = getattr(args, 'fid_stats', None) or prepared('fid_stats')
    args.atol = args.rtol = 0.05
    experiment = Experiment(args)
    files = ['attention/partial_fusion.py', 'attention/query_kernel.py', 'model/block.py',
             'benchmarks/fusion/partial.py']
    (experiment.out / 'source_sha256.json').write_text(json.dumps(
        {name: file_hash(PACKAGE / name) for name in files}, indent=2))
    experiment.make_references()
    status = {}
    variants = {name: (name, (32, 4)) for name in VARIANTS}
    for name in VARIANTS:
        passed = []
        for (steps, seed), (teacher, reference) in experiment.references.items():
            set_variant(experiment.model, name, resources=True)
            try:
                with ReplayTrace(experiment.model, reference, atol=0.05, rtol=0.05) as trace:
                    experiment.sample(1, steps, seed, offset=0 if seed == 11 else 1,
                                      teacher=teacher.cuda(), trace=trace)
                record = dict(impl=name, steps=steps, seed=seed, passed=True,
                              max_abs=trace.max_abs, relative_l2=trace.max_relative_l2)
            except AssertionError as exc:
                record = dict(impl=name, steps=steps, seed=seed, passed=False, error=str(exc))
            finally:
                experiment.model.disable_kv_cache()
            passed.append(record['passed'])
            emit(experiment.out / 'correctness.jsonl', record)
            (experiment.out / f'resources-{name}-{steps}-{seed}.json').write_text(json.dumps(trace.resources, indent=2))
        status[name] = all(passed)
    (experiment.out / 'original_correctness.json').write_text(json.dumps(status, indent=2))
    if not status['baseline'] or not status['contiguous']:
        raise RuntimeError('Baseline or contiguous failed; stop for investigation')
    # Execution failures are not numerical failures: compile/preflight all paths
    # on requested batch/schedule shapes before any performance conclusions.
    for name in VARIANTS:
        set_variant(experiment.model, name)
        for steps in args.steps:
            for batch in args.batch_sizes:
                tokens = experiment.sample(batch, steps, 617)
                images = experiment.decode(tokens)
                if not torch.isfinite(images).all():
                    raise RuntimeError(f'{name}: nonfinite image')
                del tokens, images
    rows = experiment.time_variants(variants, 'timing.jsonl', seed_base=17000)
    lines = ['Partial fusion: clean sampler + VQGAN timing, no PNG writes.',
             'Failed replay gates remain failures; their timing is exploratory.',
             'steps batch implementation ms/image speedup_vs_contiguous replay_passed']
    for (name, steps, batch), row in rows.items():
        baseline = rows.get(('contiguous', steps, batch))
        if baseline:
            ms = row['wall_ms']['median']
            lines.append(f'{steps} {batch} {name} {ms / batch:.4f} '
                         f'{baseline["wall_ms"]["median"] / ms:.4f} {status[name]}')
    summary = '\n'.join(lines) + '\n'
    (experiment.out / 'summary.txt').write_text(summary)
    (experiment.out / 'variants.json').write_text(json.dumps(dict(variants={
        name: dict(impl=name, config=[32, 4]) for name in VARIANTS}), indent=2))
    (experiment.out / 'COMPLETE.json').write_text(json.dumps(dict(original_correctness=status,
        note='No FID or acceptance decision. CUDA tests and pretrained failures must be reported.'), indent=2))
    print(summary)
