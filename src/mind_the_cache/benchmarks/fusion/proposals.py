"""Unprofiled timing, matched controls, pretrained replay, bounded tuning and FID for fused readers.

Uses LPD's own sampler and VQ decoder with no profiler, instrumentation wrappers or
hooks in the timed region (unlike the profiled ``attention`` benchmark).
"""
import argparse
import contextlib
import hashlib
import json
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from mind_the_cache.assets import REQUIRED, prepared, resolve
from mind_the_cache.attention.registry import get_attn_fn
from mind_the_cache.cache.schedule import group_size_table
from mind_the_cache.model import load_state, lpd
from mind_the_cache.model.vqgan import VQModel

PACKAGE = Path(__file__).resolve().parents[2]


def save_grid(pixels, path, nrow=4):
    """Save uint8 images [n, 3, h, w] as one grid PNG."""
    from PIL import Image

    n, c, h, w = pixels.shape
    rows = -(-n // nrow)
    grid = torch.zeros((c, rows * h, nrow * w), dtype=torch.uint8)
    for i in range(n):
        r, col = divmod(i, nrow)
        grid[:, r * h:(r + 1) * h, col * w:(col + 1) * w] = pixels[i].to(torch.uint8).cpu()
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(path)
VARIANTS = ['baseline', 'indexed_control', 'contiguous', 'cached_triton',
            'query_buffer_triton', 'fused_query']
TRITON_VARIANTS = ['cached_triton', 'query_buffer_triton', 'fused_query']


def emit(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(data, allow_nan=False) + '\n')
    print(json.dumps(data, allow_nan=False), flush=True)


def summarize(values):
    return dict(median=statistics.median(values), mean=statistics.mean(values),
                stdev=statistics.stdev(values) if len(values) > 1 else 0.,
                minimum=min(values), maximum=max(values), samples=values)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def set_variant(model, impl, config=(32, 4), resources=False):
    model.disable_kv_cache()
    for block in model.blocks:
        block.attn.attn_impl = impl
        block.attn.attn_fn = get_attn_fn(impl)
        block.attn.kernel_config = config[:2]
        block.attn.precise_attention = bool(config[2]) if len(config) > 2 else False
        block.attn.collect_kernel_resources = resources
        if hasattr(block.attn, 'last_kernel_resources'):
            del block.attn.last_kernel_resources


def mask_for(schedule, device='cuda'):
    mask = torch.zeros((257, 257), dtype=torch.bool, device=device)
    start = 0
    for n in [1] + list(schedule):
        mask[start:start+n, :start+n] = True
        start += n
    if start != 257:
        raise ValueError('Schedule must cover 256 image tokens')
    return mask


class ReplayTrace:
    """Observe complete-model attention, durable cache prefixes, and both CFG logits.

    Reference stores only new durable entries per call, rebuilding the prefix
    during replay; no reference tensors remain on the GPU during timing.
    """
    def __init__(self, model, reference=None, atol=0.05, rtol=0.05, capture_inputs=False):
        self.model, self.reference = model, reference
        self.capture_inputs = capture_inputs
        self.atol, self.rtol = atol, rtol
        self.records, self.logits = [], []
        self.prefixes, self.originals = {}, []
        self.calls = 0
        self.max_abs = {'attention': 0., 'cache': 0., 'raw_logits': 0., 'cfg_logits': 0.}
        self.max_relative_l2 = dict(self.max_abs)
        self.resources = []

    def check(self, actual, expected, kind):
        actual, expected = actual.detach().float().cpu(), expected.float()
        delta = actual - expected
        self.max_abs[kind] = max(self.max_abs[kind], delta.abs().max().item())
        relative = (delta.norm() / expected.norm().clamp_min(1e-12)).item()
        self.max_relative_l2[kind] = max(self.max_relative_l2[kind], relative)
        torch.testing.assert_close(actual, expected, atol=self.atol, rtol=self.rtol,
                                   msg=lambda msg: f'{kind}, attention call {self.calls}: {msg}')

    def __enter__(self):
        for layer, block in enumerate(self.model.blocks):
            attn = block.attn
            original = attn.forward_inference
            self.originals.append((attn, original))

            def wrapped(x, input_pos, attn_mask=None, num_new_ctx=None,
                        num_query_tokens=None, cache_start=None, _fn=original, _attn=attn, _layer=layer):
                output = _fn(x, input_pos, attn_mask, num_new_ctx, num_query_tokens, cache_start)
                start, end = cache_start, cache_start + num_new_ctx
                if self.reference is None:
                    self.records.append(dict(layer=_layer, start=start, end=end,
                        output=output.detach().cpu(),
                        k=_attn.k_cache[:, :, start:end].detach().cpu().clone(),
                        v=_attn.v_cache[:, :, start:end].detach().cpu().clone()))
                    if self.capture_inputs:
                        self.records[-1]['input'] = x.detach().cpu().clone()
                else:
                    record = self.reference.records[self.calls]
                    assert (record['layer'], record['start'], record['end']) == (_layer, start, end)
                    self.check(output, record['output'], 'attention')
                    previous = self.prefixes.get(_layer)
                    keys = record['k'] if previous is None else torch.cat((previous[0], record['k']), 2)
                    values = record['v'] if previous is None else torch.cat((previous[1], record['v']), 2)
                    self.prefixes[_layer] = keys, values
                    self.check(_attn.k_cache[:, :, :end], keys, 'cache')
                    self.check(_attn.v_cache[:, :, :end], values, 'cache')
                if _layer == 0 and hasattr(_attn, 'last_kernel_resources'):
                    self.resources.append(dict(_attn.last_kernel_resources))
                self.calls += 1
                return output
            attn.forward_inference = wrapped
        return self

    def logits_callback(self, step, raw, guided):
        if self.reference is None:
            self.logits.append((raw.detach().cpu(), guided.detach().cpu()))
        else:
            self.check(raw, self.reference.logits[step][0], 'raw_logits')
            self.check(guided, self.reference.logits[step][1], 'cfg_logits')

    def __exit__(self, *_):
        for module, original in self.originals:
            module.forward_inference = original
        if self.reference is not None and _[0] is None:
            assert self.calls == self.reference.calls


class Experiment:
    def __init__(self, args):
        self.args, self.out = args, args.output
        self.out.mkdir(parents=True, exist_ok=False)
        assets = {k: str(v) for k, v in resolve(args.assets, names=REQUIRED).items()}
        self.assets = assets
        self.schedules = group_size_table()['256 resolution']
        self.orders = {}
        for steps in args.steps:
            key = 'orders' if steps == 20 else f'orders_{steps}'
            path = Path(assets[key])
            orders = np.asarray(json.loads(path.read_text()), dtype=np.int64)
            needed = max(args.batch_sizes + [3, args.quality_images, args.tune_batch])
            if orders.ndim != 2 or orders.shape[1] != 256 or len(orders) < needed:
                raise ValueError(f'{path}: need {needed} complete orders')
            if not np.all(np.sort(orders[:needed], axis=1) == np.arange(256)):
                raise ValueError(f'Invalid permutation in {path}')
            self.orders[steps] = torch.from_numpy(orders[:needed].copy()).cuda()
        if args.quality_images:
            with np.load(args.fid_stats, allow_pickle=False) as stats:
                assert stats['mu'].shape == (2048,) and stats['sigma'].shape == (2048, 2048)
        self.model = lpd.lpd_l().cuda().eval()
        state = load_state(assets['checkpoint'])
        self.model.load_state_dict(state['model'])
        del state
        self.decoder = VQModel(codebook_size=16384).cuda().eval()
        state = load_state(assets['tokenizer'])
        self.decoder.load_state_dict(state.get('model', state))
        del state
        self.model.requires_grad_(False)
        self.decoder.requires_grad_(False)
        self.masks = {s: mask_for(self.schedules[f'{s} steps']) for s in args.steps}
        self.references = {}
        self.passed = {}
        self.tuned = {}
        # No profiling scopes, instrumentation wrappers, or hooks in timing.
        import mind_the_cache.model.block as block_module
        import mind_the_cache.attention.registry as attn_module
        block_module.record_function = contextlib.nullcontext
        attn_module.record_function = contextlib.nullcontext
        import triton
        metadata = dict(torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
            gpu=torch.cuda.get_device_name(0), python=platform.python_version(),
            precision='bfloat16 autocast; FP32 parameters', cfg=4.8,
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            asset_sha256={k: file_hash(v) for k, v in assets.items()},
            fid_stats_sha256=file_hash(args.fid_stats) if args.quality_images else None,
            scope='New unprofiled evaluation driver; original LPD sampler and VQGAN decoder')
        (self.out / 'metadata.json').write_text(json.dumps(metadata, indent=2))

    def sample(self, batch, steps, seed, offset=0, teacher=None, trace=None, quality=False, reseed=True):
        if reseed:
            torch.manual_seed(seed)
            np.random.seed(seed)
        # Quality cycles all 1000 classes equally; other phases include varied labels.
        labels = (torch.arange(offset, offset+batch, device='cuda') % 1000).long()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model.sample_tokens(batch, cfg=4.8, cfg_schedule='linear', labels=labels,
                group_sizes=self.schedules[f'{steps} steps'], orders=self.orders[steps][offset:offset+batch],
                attn_mask=self.masks[steps], teacher_tokens=teacher,
                trace_callback=trace.logits_callback if trace else None)

    def decode(self, tokens):
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            return self.decoder.decode_code(tokens, shape=(len(tokens), -1, 16, 16))

    def make_references(self):
        # Different class IDs, token histories and seeds for tuning and holdout.
        for steps in self.args.steps:
            for seed, offset in ((11, 0), (97, 1)):
                set_variant(self.model, 'baseline')
                teacher = self.sample(1, steps, seed, offset=offset)
                with ReplayTrace(self.model) as trace:
                    result = self.sample(1, steps, seed, offset=offset, teacher=teacher, trace=trace)
                torch.testing.assert_close(result, teacher, atol=0, rtol=0)
                self.references[steps, seed] = teacher.cpu(), trace
        emit(self.out / 'correctness.jsonl', dict(event='references_ready', cases=len(self.references)))

    def validate(self, impl, config, holdout=True, tag=None):
        records = []
        try:
            for (steps, seed), (teacher, reference) in self.references.items():
                if not holdout and seed != 11:
                    continue
                set_variant(self.model, impl, config, resources=True)
                with ReplayTrace(self.model, reference, self.args.atol, self.args.rtol) as trace:
                    result = self.sample(1, steps, seed, offset=0 if seed == 11 else 1,
                                         teacher=teacher.cuda(), trace=trace)
                torch.testing.assert_close(result.cpu(), teacher, atol=0, rtol=0)
                records.append(dict(steps=steps, seed=seed, max_abs=trace.max_abs,
                                    relative_l2=trace.max_relative_l2, resources=trace.resources))
            emit(self.out / 'correctness.jsonl', dict(impl=impl, config=config, tag=tag,
                 passed=True, cases=[{k:v for k,v in r.items() if k != 'resources'} for r in records]))
            (self.out / f'resources-{tag or impl}.json').write_text(json.dumps(records, indent=2))
            return True
        except Exception as exc:
            emit(self.out / 'correctness.jsonl', dict(impl=impl, config=config, tag=tag,
                 passed=False, error=f'{type(exc).__name__}: {exc}'))
            if 'illegal memory access' in str(exc).lower() or 'device-side assert' in str(exc).lower():
                raise
            return False
        finally:
            self.model.disable_kv_cache()

    def measure_once(self, batch, steps, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        before = time.perf_counter()
        start.record()
        tokens = self.sample(batch, steps, seed, reseed=False)
        middle.record()
        images = self.decode(tokens)
        end.record()
        end.synchronize()
        elapsed = (time.perf_counter() - before) * 1000
        result = dict(wall_ms=elapsed, token_ms=start.elapsed_time(middle),
                      decode_ms=middle.elapsed_time(end), total_stream_ms=start.elapsed_time(end),
                      peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20)
        del tokens, images
        return result

    def time_variants(self, variants, filename, repeats=None, batches=None, steps_list=None, seed_base=1000):
        repeats = repeats or self.args.repeats
        results = {}
        for steps in steps_list or self.args.steps:
            for batch in batches or self.args.batch_sizes:
                active = []
                for label, (impl, config) in variants.items():
                    set_variant(self.model, impl, config)
                    try:
                        for i in range(self.args.warmup):
                            self.measure_once(batch, steps, 400+i)
                        active.append(label)
                    except torch.cuda.OutOfMemoryError:
                        self.model.disable_kv_cache()
                        torch.cuda.empty_cache()
                        emit(self.out / filename, dict(impl=label, steps=steps, batch=batch, skipped='CUDA OOM'))
                measurements = {name: [] for name in active}
                # Paired seeds; deterministic shuffled order reduces drift/order bias.
                for repeat in range(repeats):
                    order = active.copy()
                    random.Random(seed_base+repeat).shuffle(order)
                    for label in order:
                        impl, config = variants[label]
                        set_variant(self.model, impl, config)
                        measurements[label].append(self.measure_once(batch, steps, seed_base+repeat))
                for label, samples in measurements.items():
                    row = dict(impl=label, steps=steps, output_batch=batch, effective_batch=2*batch,
                               config=variants[label][1], trials=len(samples),
                               **{key:summarize([s[key] for s in samples]) for key in samples[0]})
                    row['images_per_second'] = batch * 1000 / row['wall_ms']['median']
                    emit(self.out / filename, row)
                    results[label, steps, batch] = row
        return results

    def tune(self):
        for impl in TRITON_VARIANTS:
            if not self.passed.get(impl):
                continue
            started = time.perf_counter()
            candidates = {}
            for tile in (16, 32, 64):
                for warps in (4, 8):
                    config = (tile, warps)
                    tag = f'{impl}-t{tile}-w{warps}'
                    attempt = time.perf_counter()
                    valid = self.validate(impl, config, holdout=False, tag=tag)
                    emit(self.out / 'tuning_cost.jsonl', dict(impl=impl, config=config, passed=valid,
                         compile_and_check_seconds=time.perf_counter()-attempt))
                    if valid:
                        candidates[tag] = (impl, config)
            if not candidates:
                continue
            timings = self.time_variants(candidates, 'tuning_trials.jsonl', repeats=3,
                                         batches=[self.args.tune_batch], steps_list=[20])
            ranked = sorted((row['wall_ms']['median'], name)
                            for (name, _, _), row in timings.items())
            for _, name in ranked:
                config = candidates[name][1]
                if self.validate(impl, config, holdout=True, tag=name+'-holdout'):
                    self.tuned[impl+'_tuned'] = (impl, config)
                    break
            emit(self.out / 'tuning_cost.jsonl', dict(impl=impl, total_seconds=time.perf_counter()-started,
                                                    selected=self.tuned.get(impl+'_tuned')))
        (self.out / 'selected_configs.json').write_text(json.dumps(self.tuned, indent=2))

    def quality(self, variants):
        if not self.args.quality_images:
            return
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
        extractor = FeatureExtractorInceptionV3('inception-v3-compat', ['2048']).cuda().eval()
        with np.load(self.args.fid_stats, allow_pickle=False) as z:
            real = {k:z[k].copy() for k in ('mu','sigma')}
        results = {}
        for seed in self.args.quality_seeds:
            for label, (impl, config) in variants.items():
                set_variant(self.model, impl, config)
                chunks = []
                start = time.perf_counter()
                for offset in range(0, self.args.quality_images, self.args.quality_batch):
                    batch = min(self.args.quality_batch, self.args.quality_images-offset)
                    tokens = self.sample(batch, 20, seed+offset, offset=offset, quality=True)
                    images = self.decode(tokens)
                    # Match original evaluator's rounding/clipping before feature extraction.
                    pixels = ((images.float()+1)/2).clamp(0, 1).mul(255).round().to(torch.uint8)
                    with torch.inference_mode():
                        features = extractor(pixels)[0].cpu()
                    chunks.append(features)
                    if offset == 0:
                        save_grid(pixels[:16], self.out / f'samples-{label}-seed{seed}.png', nrow=4)
                    if offset % (self.args.quality_batch*20) == 0:
                        print(f'FID {label} seed={seed}: {offset+batch}/{self.args.quality_images}', flush=True)
                    del tokens, images, pixels, features
                features = torch.cat(chunks)
                np.save(self.out / f'features-{label}-seed{seed}.npy', features.numpy())
                stats = fid_features_to_statistics(features)
                # Reference statistics are the exact repository-provided distribution.
                stats = {k:stats[k].astype(real[k].dtype) for k in real}
                fid = fid_statistics_to_metric(stats, real, verbose=False)['frechet_inception_distance']
                results[label, seed] = fid
                emit(self.out / 'quality.jsonl', dict(impl=label, seed=seed, images=len(features),
                     fid=fid, development_run=len(features)<50000, seconds=time.perf_counter()-start))
        for label in variants:
            differences = [results[label, s]-results['baseline', s] for s in self.args.quality_seeds]
            emit(self.out / 'quality_summary.jsonl', dict(impl=label,
                 fid=summarize([results[label, s] for s in self.args.quality_seeds]),
                 paired_delta_vs_baseline=summarize(differences),
                 uncertainty='Across-seed variability; not a confidence interval or equivalence test'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=None, help='asset manifest (default: the one written by prepare)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1,16,64])
    parser.add_argument('--steps', type=int, nargs='+', default=[20,32])
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--atol', type=float, default=0.05)
    parser.add_argument('--rtol', type=float, default=0.05)
    parser.add_argument('--tune-batch', type=int, default=16)
    parser.add_argument('--quality-images', type=int, default=5000)
    parser.add_argument('--quality-batch', type=int, default=16)
    parser.add_argument('--quality-seeds', type=int, nargs='+', default=[101,202,303])
    parser.add_argument('--fid-stats', type=Path, default=prepared('fid_stats'))
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error('NVIDIA CUDA required')
    if 20 not in args.steps or any(s not in (20,32) for s in args.steps):
        parser.error('steps must include 20 and may include 32')
    if min(args.batch_sizes+[args.quality_batch,args.tune_batch,args.warmup,args.repeats]) < 1:
        parser.error('Batch sizes, warmup and repeats must be positive')
    if args.repeats < 2:
        parser.error('At least two repeats are required for paired timing summaries')
    if len(set(args.quality_seeds)) != len(args.quality_seeds):
        parser.error('quality-seeds must be distinct')
    if args.quality_images < 0 or args.quality_images % 1000:
        parser.error('quality-images must be zero or a positive multiple of 1000 for class balance')
    torch.backends.cuda.matmul.allow_tf32 = False
    experiment = Experiment(args)
    experiment.make_references()
    fixed = {}
    for impl in VARIANTS:
        passed = experiment.validate(impl, (32,4), tag=impl)
        experiment.passed[impl] = passed
        if passed:
            fixed[impl] = (impl, (32,4))
    if not experiment.passed.get('baseline'):
        raise RuntimeError('Baseline replay failed; no performance results are valid')
    experiment.time_variants(fixed, 'timing_fixed.jsonl')
    experiment.tune()
    # Fresh seeds and batch/step sweeps are separate from configuration selection.
    final = dict(fixed, **experiment.tuned)
    experiment.time_variants(final, 'timing_final.jsonl', seed_base=9000)
    selected = {'baseline': fixed['baseline']}
    for impl in ('contiguous','query_buffer_triton','fused_query'):
        if impl+'_tuned' in experiment.tuned:
            selected[impl+'_tuned'] = experiment.tuned[impl+'_tuned']
        elif impl in fixed:
            selected[impl] = fixed[impl]
    experiment.quality(selected)
    (experiment.out/'COMPLETE.json').write_text(json.dumps(dict(
        passed=experiment.passed, tuned=experiment.tuned,
        note='Failed variants excluded. FID is development evaluation unless N=50000.'), indent=2))
    print(f'COMPLETE: {experiment.out}', flush=True)
