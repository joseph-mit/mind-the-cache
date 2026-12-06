"""Pretrained A/B/C ablations, local stage timings, heldout hybrid and generation.

Numerical failures remain explicit. No FID is run in this performance experiment.
Run as a module; the test_ prefix names the experiment, not a pytest test suite.
"""
import argparse
import contextlib
import copy
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from mind_the_cache.attention.abc import (ABC_VARIANTS, prepare_weights, verify_lpd_mask,
    policy_key, project_and_write, attend)
from mind_the_cache.attention.registry import get_attn_fn
from mind_the_cache.assets import prepared
from mind_the_cache.benchmarks.fusion.proposals import Experiment, emit, summarize, set_variant
from mind_the_cache.attention.abc_policy import select_policy

VARIANTS = ('contiguous', 'query_buffer_triton', 'fused_query', *ABC_VARIANTS[:-1])
NOTE = ('Exploratory performance; original numerical tolerances retained. '
        'A custom tiled GEMM is not assumed to match cuBLAS performance. '
        'Local checks and heldout checks do not replace quality evaluation.')


def check(actual, expected, atol=.05, rtol=.05):
    a, e = actual.float(), expected.float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(e).all())
    difference = (a-e).abs()
    return dict(passed=finite and bool(torch.all(difference <= atol + rtol*e.abs())),
        finite=finite, max_abs=float(difference.max()) if finite else None,
        relative_l2=float(torch.linalg.vector_norm(a-e)/torch.linalg.vector_norm(e).clamp_min(1e-12)) if finite else None,
        mismatches=int((difference > atol + rtol*e.abs()).sum()), elements=a.numel())


def measure(fn, inner):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(inner):
        output = fn()
    end.record()
    end.synchronize()
    del output
    return begin.elapsed_time(end)/inner


class LocalExperiment:
    def __init__(self, experiment, args):
        self.e, self.args = experiment, args
        self.records, self.policy = [], {}
        self.failed_execution = set()
        self.expected_calls = {}
        self.probes = {i: copy.deepcopy(experiment.model.blocks[i].attn) for i in args.layers}
        for probe in self.probes.values():
            prepare_weights(probe, torch.bfloat16)
            probe.lpd_mask_contract = True
            probe.collect_kernel_resources = True
            probe.projection_config = tuple(args.projection_config)
        self.saved_failures = set()

    def effective(self, probe, x, start, nc):
        if probe.attn_impl == 'abc_hybrid':
            return self.policy.get(policy_key(len(x), x.shape[1], start, nc), 'contiguous')
        return probe.attn_impl

    def stages(self, probe, x, start, nc, step_mask):
        def project():
            return project_and_write(probe, x, start, nc, self.effective(probe, x, start, nc))
        def attention(qkv, attention_input=x):
            impl = self.effective(probe, x, start, nc)
            if impl == 'contiguous':
                end = start+x.shape[1]
                return F.scaled_dot_product_attention(qkv[0], probe.k_cache[:len(x), :, :end],
                    probe.v_cache[:len(x), :, :end], attn_mask=step_mask, dropout_p=0.)
            if impl == 'query_buffer_triton':
                from mind_the_cache.attention.query_kernel import run_attention
                return run_attention(probe, attention_input, start, nc, step_mask, qkv)
            return attend(probe, attention_input, start, nc, step_mask, qkv, impl)
        if self.effective(probe, x, start, nc) == 'fused_query':
            from mind_the_cache.attention.query_kernel import run_attention
            return None, None, lambda: run_attention(probe, x, start, nc, step_mask)
        qkv = project()
        # A pure reader timing starts with already prepared low-precision inputs.
        # Combined/module scopes retain all casts in the actual implementation.
        attention_input = x.to(qkv[0].dtype)
        return project, lambda: attention(qkv, attention_input), lambda: attention(project())

    def call(self, phase, steps, batch, layer, step, source, x, positions, mask, nc, nq, start, expected):
        probe = self.probes[layer]
        b, n, _ = x.shape
        key = policy_key(b, n, start, nc)
        self.expected_calls[phase] = self.expected_calls.get(phase, 0)+1
        probe.enable_kv_cache(b, 257, x.device, torch.bfloat16)
        # Poison unread storage: a reader touching a stale/future position fails.
        probe.k_cache.fill_(float('nan')); probe.v_cache.fill_(float('nan'))
        probe.k_cache[:, :, :start].copy_(source.k_cache[:b, :, :start])
        probe.v_cache[:, :, :start].copy_(source.v_cache[:b, :, :start])
        step_mask = mask[start:start+n, :start+n]
        verify_lpd_mask(step_mask, n, start, nc)
        probe.hybrid_policy = self.policy
        variants = list(VARIANTS)+(['abc_hybrid'] if phase == 'holdout' else [])
        active, rows, functions = [], {}, {}
        for impl in variants:
            row = dict(phase=phase, steps=steps, output_batch=batch, effective_batch=b,
                layer=layer, step=step, key=key, impl=impl, input_shape=list(x.shape))
            rows[impl] = row
            probe.attn_impl, probe.attn_fn = impl, get_attn_fn(impl)
            for attribute in ('last_kernel_resources', 'abc_projection_resources'):
                if hasattr(probe, attribute):
                    delattr(probe, attribute)
            try:
                output = probe.forward_inference(x, positions, mask, nc, nq, cache_start=start)
                row['module_check'] = check(output, expected)
                kc = check(probe.k_cache[:, :, :start+nc], source.k_cache[:b, :, :start+nc])
                vc = check(probe.v_cache[:, :, :start+nc], source.v_cache[:b, :, :start+nc])
                row['cache_checks'] = dict(k=kc, v=vc)
                row['local_passed'] = row['module_check']['passed'] and kc['passed'] and vc['passed']
                if not row['module_check']['finite'] or not kc['finite'] or not vc['finite']:
                    raise RuntimeError('Nonfinite output or durable cache')
                if not row['local_passed'] and (impl, steps) not in self.saved_failures:
                    self.saved_failures.add((impl, steps))
                    directory = self.e.out/'failures'; directory.mkdir(exist_ok=True)
                    torch.save(dict(metadata=row, x=x.cpu(), mask=step_mask.cpu(),
                        expected=expected.cpu(), actual=output.cpu(),
                        old_k=source.k_cache[:b, :, :start].cpu(), old_v=source.v_cache[:b, :, :start].cpu()),
                        directory/f'{impl}-{steps}.pt')
                # Freeze each callable's implementation; the probe is shared.
                def bound(fn, name=impl):
                    def invoke():
                        probe.attn_impl, probe.attn_fn = name, get_attn_fn(name)
                        return fn()
                    return invoke
                proj, core, combined = self.stages(probe, x, start, nc, step_mask)
                scopes = dict(projection_attention_ms=bound(combined),
                    module_ms=bound(lambda: probe.forward_inference(x, positions, mask, nc, nq, cache_start=start)))
                if proj is not None:
                    scopes.update(projection_cache_ms=bound(proj), attention_core_ms=bound(core))
                row['scopes'] = list(scopes)
                functions[impl] = scopes
                for fn in scopes.values():
                    for _ in range(self.args.warmup):
                        fn()
                active.append(impl)
                row['attention_resources'] = copy.deepcopy(getattr(probe, 'last_kernel_resources', None))
                row['projection_resources'] = copy.deepcopy(getattr(probe, 'abc_projection_resources', None))
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
                self.failed_execution.add(impl)
                if 'illegal memory access' in str(exc).lower() or 'device-side assert' in str(exc).lower():
                    raise
        probe.collect_kernel_resources = False
        timings = {name: {scope: [] for scope in functions[name]} for name in active}
        for repeat in range(self.args.repeats):
            order = active.copy()
            random.Random(5000+step*100+layer*10+repeat).shuffle(order)
            for impl in order:
                for scope, fn in functions[impl].items():
                    timings[impl][scope].append(measure(fn, self.args.inner))
        for impl in active:
            rows[impl].update({scope: summarize(samples) for scope, samples in timings[impl].items()})
        for row in rows.values():
            self.records.append(row)
            # Do not flood the log with every captured call.
            with (self.e.out/'local.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
        probe.collect_kernel_resources = True
        probe.disable_kv_cache()

    def phase(self, phase, seed, offset):
        for steps in self.args.steps:
            for batch in self.args.batch_sizes:
                set_variant(self.e.model, 'contiguous')
                teacher = self.e.sample(batch, steps, seed, offset=offset)
                counters = {layer: 0 for layer in self.args.layers}
                with contextlib.ExitStack() as stack:
                    for layer in self.args.layers:
                        module = self.e.model.blocks[layer].attn
                        original = module.forward_inference
                        def wrapper(x, positions, mask=None, num_new_ctx=None,
                                    num_query_tokens=None, cache_start=None,
                                    layer=layer, module=module, original=original):
                            output = original(x, positions, mask, num_new_ctx, num_query_tokens, cache_start)
                            step = counters[layer]; counters[layer] += 1
                            self.call(phase, steps, batch, layer, step, module, x, positions, mask,
                                      num_new_ctx, num_query_tokens, cache_start, output)
                            return output
                        module.forward_inference = wrapper
                        stack.callback(setattr, module, 'forward_inference', original)
                    result = self.e.sample(batch, steps, seed, offset=offset, teacher=teacher)
                torch.testing.assert_close(result, teacher, atol=0, rtol=0)
                emit(self.e.out/'progress.jsonl', dict(phase=phase, steps=steps, batch=batch,
                    captured_calls=sum(counters.values()), numerical_failures=sum(
                        not r.get('local_passed', False) for r in self.records
                        if r['phase']==phase and r['steps']==steps and r['output_batch']==batch)))
                del teacher, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=None, help='asset manifest (default: the one written by prepare)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exploratory', action='store_true', required=True)
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[1, 16, 64])
    parser.add_argument('--steps', nargs='+', type=int, default=[20, 32])
    parser.add_argument('--layers', nargs='+', type=int, default=[0, 7, 23])
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=11)
    parser.add_argument('--inner', type=int, default=3)
    parser.add_argument('--projection-config', type=int, nargs=4, default=[32, 64, 32, 4],
                        metavar=('ROWS', 'COLUMNS', 'REDUCTION', 'WARPS'))
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error('NVIDIA CUDA required; this experiment cannot be validated on a CPU')
    if min(args.batch_sizes+[args.warmup, args.inner]) < 1 or args.repeats < 2:
        parser.error('Positive batches/warmup/inner and at least two repeats required')
    if any(s not in (20, 32) for s in args.steps) or 20 not in args.steps:
        parser.error('Include 20 steps; supported schedules are 20 and 32')
    if any(i < 0 or i >= 24 for i in args.layers) or len(set(args.layers)) != len(args.layers):
        parser.error('Choose distinct layer indices from 0..23')
    # The heldout input starts at order offset 1, so retain one extra order.
    args.tune_batch=max(16, max(args.batch_sizes)+1); args.quality_images=0; args.quality_batch=16
    args.quality_seeds=[101, 202, 303]; args.fid_stats = getattr(args, 'fid_stats', None) or prepared('fid_stats')
    args.atol=args.rtol=.05
    experiment = Experiment(args)
    for module in (b.attn for b in experiment.model.blocks):
        module.lpd_mask_contract=True
        module.projection_config=tuple(args.projection_config)
        prepare_weights(module, torch.bfloat16)
    prepared_bytes=sum(t.numel()*t.element_size() for block in experiment.model.blocks
        for t in (block.attn.abc_weight, block.attn.abc_bias) if t is not None)
    (experiment.out/'abc_setup.json').write_text(json.dumps(dict(note=NOTE,
        prepared_projection_weight_bytes=prepared_bytes,
        memory_note='Prepared weights remain allocated for every variant; peak memory is not an isolated cost comparison.',
        scopes_note='Attention-core inputs are prepared before timing; combined/module scopes retain implementation casts.',
        training_layers=args.layers, projection_config=args.projection_config), indent=2))
    # Verify the supported mask geometry before any timed/model dispatch.
    for steps in args.steps:
        start, nc = 0, 1
        for nq in experiment.schedules[f'{steps} steps']:
            verify_lpd_mask(experiment.masks[steps][start:start+nc+nq, :start+nc+nq], nc+nq, start, nc)
            start, nc = start+nc, nq
    local = LocalExperiment(experiment, args)
    local.phase('train', seed=11, offset=0)
    local.policy, decisions = select_policy(local.records)
    (experiment.out/'hybrid_policy.json').write_text(json.dumps(dict(note=NOTE,
        training_seed=11, holdout_seed=97, selection='At least 2% training improvement; paired interval excludes 1; local checks pass',
        policy=local.policy, decisions=decisions, projection_config=args.projection_config), indent=2))
    local.phase('holdout', seed=97, offset=1)
    # Probe weights/caches are not part of full-generation memory measurements.
    local.probes.clear(); torch.cuda.empty_cache()
    for block in experiment.model.blocks:
        block.attn.hybrid_policy=local.policy
    experiment.make_references()
    correctness={}
    runnable={}
    for impl in ('baseline', *VARIANTS, 'abc_hybrid'):
        if impl in local.failed_execution:
            correctness[impl]=dict(execution_failed=True)
            continue
        correctness[impl]=experiment.validate(impl, (32, 4), tag=impl)
        # Failed numerical gates are preserved; timings are explicitly exploratory.
        runnable[impl]=(impl, (32, 4))
    if correctness.get('contiguous') is not True:
        raise RuntimeError('Contiguous reference failed the original replay gate')
    experiment.time_variants(runnable, 'timing_final.jsonl', seed_base=9000)
    (experiment.out/'COMPLETE.json').write_text(json.dumps(dict(note=NOTE, original_correctness=correctness,
        failed_execution=sorted(local.failed_execution), local_calls=local.expected_calls,
        hybrid_nondefault_shapes=sum(v!='contiguous' for v in local.policy.values()),
        measured_layers=args.layers, fid_run=False), indent=2))
    print(f'Finished. Results: {experiment.out}', flush=True)
