"""Reader sweep on a range-written cache: full images, fixed-token replay and single layers.

Modes:
  replay    fixed-token replay of each reader against the accepted baselines
  full      matched full-image timings across batch sizes, readers in shuffled order
  layer     one synthetic attention layer at a chosen step, batch and cache prefix
  gate      check the replay envelope of a reader before timing it
  full-ncu  one profiled request per reader for Nsight Compute counters

The controlled projection pair (projection_separate and projection_fused) differs only
in where the query-row projection runs.
"""
import argparse
import hashlib
import math
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mind_the_cache.model import block
from mind_the_cache.attention import registry as attn_impls
from mind_the_cache import __version__
from mind_the_cache.assets import prepared
from mind_the_cache.benchmarks.model_studies import (RealLPDRunner, ScopedTimer, GATED_STATS, BRANCHES,
                                                     APPENDIX_LOGIT_TOL, APPENDIX_CACHE_TOL, _err_stats,
                                                     GATE_SLACK, _ratio_to_envelope)
from mind_the_cache.cache.schedule import load_groups

READERS = ('contiguous', 'query_buffer_triton', 'fused_query')
PAIR = ('projection_separate', 'projection_fused')
ACCEPTED = [('baseline', 'indexed'), ('baseline', 'consecutive'),
            ('split_cq_qq_unified_fixed', 'indexed'),
            ('split_cq_qq_unified', 'indexed'), ('split_cq_qq_triton', 'indexed')]

def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)

def metadata():
    import triton
    package = Path(__file__).resolve().parents[1]
    files = ('model/block.py', 'attention/query_kernel.py', 'attention/registry.py',
             'model/lpd.py', 'benchmarks/model_studies.py', 'benchmarks/readers.py',
             'cache/group_sizes_lookup.json')
    return dict(device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__), triton=triton.__version__, cuda=torch.version.cuda,
                package_version=__version__, cfg=4.8, dtype='bf16',
                source_sha256={f: hashlib.sha256((package / f).read_bytes()).hexdigest() for f in files})

def checkpoint_identity(a):
    identity = {}
    for name in ('ckpt', 'vq'):
        path = Path(getattr(a, name))
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for data in iter(lambda: f.read(8 * 1024 * 1024), b''):
                digest.update(data)
        identity[name] = digest.hexdigest()
    return identity


def runner(a):
    for p in (a.ckpt, a.vq):
        if not Path(p).is_file():
            raise FileNotFoundError(p)
    r = RealLPDRunner(SimpleNamespace(model='lpd_l', img_size=256, vqgan_stride=16,
        vqgan_vocab_size=16384, class_num=1000, vqgan_path=a.vq, pretrained_ckpt=a.ckpt,
        cfg=4.8, cfg_schedule='linear', temperature=1., top_k=0, top_p=1., random_weights=False,
        trust_checkpoints=False),
        torch.device('cuda'), torch.bfloat16)
    for blk in r.model.blocks:
        blk.attn.collect_kernel_resources = False
    return r

def workload(r, batch, seed):
    # Same classes and random spatial orders as the profile study in model-studies.
    torch.manual_seed(seed)
    np.random.seed(seed)
    labels = torch.arange(batch, device='cuda') % r.args.class_num
    return labels, r.model.sample_orders(bsz=batch)


@torch.no_grad()
def replay_one(r, steps, b, labels, orders, impl, layout, seed,
               bf16=True, forced=None, capture=False, reference=None):
    """Reference tensors live on host RAM; copy just one tensor at a time for metrics.

    The aggregation, sampling of large error tensors, and tolerance constants are
    identical to the repository replay. Reset the RNG for each candidate.
    """
    r._configure_blocks(impl, layout)
    torch.manual_seed(seed)
    groups, mask = r._get_schedule(steps)
    cap = {'steps': [], 'cache': {}}
    step_stats, cache_stats = [], []
    def compare(cur, old, tol):
        return _err_stats(cur.float(), old.to(cur.device), *tol)
    def step_hook(i, guided, raw):
        cond, uncond = raw.chunk(2, dim=0)
        cur = dict(guided=guided, cond=cond, uncond=uncond)
        if capture:
            cap['steps'].append({k: v.float().cpu() for k, v in cur.items()})
        elif reference is not None:
            old = reference['steps'][i]
            row = {k: compare(cur[k], old[k], APPENDIX_LOGIT_TOL) for k in BRANCHES}
            row['argmax_agree'] = float((guided.argmax(-1) == old['guided'].argmax(-1).to(guided.device)).float().mean())
            step_stats.append(row)
    def cache_hook(m, end):
        for li, blk in enumerate(m.blocks):
            for name in ('k','v'):
                cur = getattr(blk.attn, f'{name}_cache')[:, :, :end]
                if capture:
                    cap['cache'][(li,name)] = cur.float().cpu()
                elif reference is not None:
                    cache_stats.append(compare(cur, reference['cache'][(li,name)], APPENDIX_CACHE_TOL))
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
            tokens = r.model.sample_tokens(bsz=b, cfg=r.args.cfg, cfg_schedule=r.args.cfg_schedule,
                labels=labels, temperature=r.args.temperature, top_k=r.args.top_k, top_p=r.args.top_p,
                group_sizes=groups, attn_mask=mask, orders=orders, forced_tokens=forced,
                step_hook=step_hook if capture or reference is not None else None,
                cache_hook=cache_hook if capture or reference is not None else None)
    finally:
        r.model.disable_kv_cache()
    if reference is None:
        return tokens, cap
    stats = {}
    for k in BRANCHES:
        stats[f'{k}_mean'] = float(np.mean([e[k]['mean'] for e in step_stats]))
        stats[f'{k}_p999'] = float(np.mean([e[k]['p999'] for e in step_stats]))
        stats[f'{k}_max'] = max(e[k]['max'] for e in step_stats)
    stats['cache_mean'] = float(np.mean([c['mean'] for c in cache_stats]))
    stats['cache_p999'] = max(c['p999'] for c in cache_stats)
    stats['cache_max'] = max(c['max'] for c in cache_stats)
    stats['min_argmax_agree'] = min(e['argmax_agree'] for e in step_stats)
    stats['appendix_pass'] = (max(e[k]['appendix_over'] for e in step_stats for k in BRANCHES) <= 0
                              and max(c['appendix_over'] for c in cache_stats) <= 0)
    if not all(math.isfinite(v) for v in stats.values()):
        raise RuntimeError(f'Nonfinite replay statistics for {impl}')
    return tokens, stats


def replay(a):
    weights = checkpoint_identity(a)
    r = runner(a)
    rows = []
    b = a.replay_batch
    for seed in a.seeds:
        labels, orders = workload(r, b, seed)
        tokens, _ = replay_one(r, a.steps, b, labels, orders, 'baseline', 'indexed', seed)
        _, ref = replay_one(r, a.steps, b, labels, orders, 'baseline', 'indexed', seed,
                            bf16=False, forced=tokens, capture=True)
        accepted = []
        for impl, layout in ACCEPTED:
            _, stats = replay_one(r, a.steps, b, labels, orders, impl, layout, seed,
                                  forced=tokens, reference=ref)
            accepted.append(dict(impl=impl, layout=layout, stats=stats))
        env = {key: max(x['stats'][key] for x in accepted) for key in GATED_STATS}
        candidates = {}
        for impl in a.readers:
            _, stats = replay_one(r, a.steps, b, labels, orders, impl, 'consecutive', seed,
                                  forced=tokens, reference=ref)
            ratio = _ratio_to_envelope(stats, env)
            candidates[impl] = dict(stats=stats, ratio=ratio, passed=ratio <= GATE_SLACK)
        rows.append(dict(seed=seed, accepted=accepted, envelope=env, candidates=candidates))
        del ref
        save(a.out, dict(metadata=metadata(), steps=a.steps, batch=b, rows=rows,
                         gate_slack=GATE_SLACK, weights=weights, complete=len(rows)==len(a.seeds)))
    if not all(c['passed'] for row in rows for c in row['candidates'].values()):
        raise RuntimeError('Replay failed; see JSON. Do not treat these candidates as validated.')


def require_replay(a):
    """Fail closed: a missing, stale, incomplete or failed replay cannot authorize timing."""
    if not a.replay_dir:
        raise ValueError('--replay-dir required for full timings')
    meta = metadata()
    weights = checkpoint_identity(a)
    for b in a.batches:
        path = Path(a.replay_dir) / f'replay_b{b}.json'
        d = json.loads(path.read_text())
        if (d['metadata'] != meta or d.get('weights') != weights or d['steps'] != a.steps or d['batch'] != b
                or not d.get('complete') or d.get('gate_slack') != GATE_SLACK
                or {row['seed'] for row in d['rows']} != set(a.seeds)):
            raise RuntimeError(f'Incompatible replay: {path}')
        for row in d['rows']:
            for impl in a.readers:
                c = row['candidates'].get(impl, {})
                if not c.get('passed') or not 0 <= c.get('ratio', float('inf')) <= GATE_SLACK:
                    raise RuntimeError(f'Failed or missing replay for {impl}: {path}')
    return weights


@torch.inference_mode()
def full(a):
    weights = require_replay(a)
    r = runner(a)
    rows = []
    components = []
    for b in a.batches:
        print(f"Timing batch {b}", flush=True)
        for impl in a.readers:
            for _ in range(a.warmup):
                r.sample_and_decode(b, a.steps, impl, 'consecutive', seed=7)
        for i in range(a.repeats):
            order = list(a.readers)
            random.Random(7000 + i).shuffle(order)
            for impl in order:
                torch.cuda.synchronize()
                t = time.perf_counter()
                r.sample_and_decode(b, a.steps, impl, 'consecutive', seed=7+i)
                torch.cuda.synchronize()
                rows.append(dict(batch=b, impl=impl, block=i, seed=7+i,
                                 ms_per_image=(time.perf_counter()-t)*1000/b))
            save(a.out, dict(metadata=metadata(), steps=a.steps, rows=rows,
                             workload='sampler + VQ decode + per-request runner setup; no disk writes; seeded random spatial orders',
                             complete=False, component_rows=components,
                             expected_repeats=a.repeats, batches=a.batches, readers=a.readers, weights=weights))

        # Real pretrained full-schedule component timings in a separate pass.
        timer = ScopedTimer(torch.device('cuda'))
        timer.enabled = True
        orig_block, orig_impl = block.record_function, attn_impls.record_function
        try:
            block.record_function = timer.scope
            attn_impls.record_function = timer.scope
            for i in range(a.component_repeats):
                order = list(a.readers)
                random.Random(9000 + i).shuffle(order)
                for impl in order:
                    timer.reset()
                    r.sample_and_decode(b, a.steps, impl, 'consecutive', timer=timer, seed=7+i)
                    components.append(dict(batch=b, impl=impl, block=i, seed=7+i,
                                           scopes=timer.summarize()))
        finally:
            block.record_function, attn_impls.record_function = orig_block, orig_impl
        save(a.out, dict(metadata=metadata(), steps=a.steps, rows=rows,
                         workload='sampler + VQ decode + per-request runner setup; no disk writes; seeded random spatial orders',
                         complete=(len(rows)==len(a.batches)*len(a.readers)*a.repeats and
                                   len(components)==len(a.batches)*len(a.readers)*a.component_repeats),
                         expected_repeats=a.repeats, expected_component_repeats=a.component_repeats, layers=len(r.model.blocks),
                         batches=a.batches, readers=a.readers, weights=weights, component_rows=components))


def gate(a):
    require_replay(a)
    print('Requested batches and readers passed replay.', flush=True)


def full_ncu(a):
    if len(a.batches) != 1 or len(a.readers) != 1:
        raise ValueError('full-ncu requires exactly one batch and reader')
    weights = require_replay(a)
    r = runner(a)
    b, impl = a.batches[0], a.readers[0]
    for _ in range(a.warmup):
        r.sample_and_decode(b, a.steps, impl, 'consecutive', seed=7)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push('measure')
    try:
        r.sample_and_decode(b, a.steps, impl, 'consecutive', seed=7)
        torch.cuda.synchronize()
    finally:
        torch.cuda.nvtx.range_pop()
    save(a.out, dict(metadata=metadata(), weights=weights, shape=dict(batch=b, step=0, impl=impl, schedule_steps=a.steps, synthetic=False),
                     requested_ncu_metrics=os.environ.get('MIND_THE_CACHE_NCU_METRICS','').split(',') if os.environ.get('MIND_THE_CACHE_NCU_METRICS') else [],
                     workload='one complete pretrained generation batch including VQ decode and per-request setup'))


def make_layer(a):
    from mind_the_cache.benchmarks.profile_dram import schedule
    gs, off = schedule(a.steps)
    i = a.step - 1
    if not 0 <= i < len(gs):
        raise ValueError('step is one-based')
    nc, nq, start = (1 if i == 0 else gs[i-1]), gs[i], off[i]
    if a.prefix is not None:
        start = a.prefix
    if start < 0 or start + nc + nq > 257:
        raise ValueError('invalid prefix')
    torch.manual_seed(7)
    layer = block.Attention(1024, 16, qkv_bias=True, attn_impl=a.impl).cuda().eval()
    layer.collect_kernel_resources = False
    layer.enable_kv_cache(2*a.batch, 257, 'cuda', torch.bfloat16)
    layer.k_cache.normal_(); layer.v_cache.normal_()
    # Same synthetic inputs, weights and prefix across variants. Current context cannot see temporary keys.
    mask = torch.zeros((start+nc+nq, start+nc+nq), device='cuda', dtype=torch.bfloat16)
    mask[start:start+nc, start+nc:] = -float('inf')
    x = torch.randn(2*a.batch, nc+nq, 1024, device='cuda', dtype=torch.bfloat16)
    pos = torch.arange(start, start+nc+nq, device='cuda')
    def call():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return layer.forward_inference(x, pos, mask, nc, nq, cache_start=start)
    return layer, call, dict(batch=a.batch, step=a.step, schedule_steps=a.steps, prefix=start, context=nc, queries=nq, impl=a.impl, synthetic=True)

@torch.inference_mode()
def layer_bench(a):
    layer, call, shape = make_layer(a)
    # Check the isolated workload before timing. All paths have the same
    # weights, inputs and immutable prefix. Each call overwrites current KV.
    # This is a coarse diagnostic, not a replacement for pretrained replay.
    layer.set_attn_impl('contiguous')
    reference = call().float()
    layer.set_attn_impl(a.impl)
    test = call().float()
    if not torch.isfinite(reference).all() or not torch.isfinite(test).all():
        raise RuntimeError('Nonfinite synthetic layer output')
    diff = test - reference
    rel = float(diff.norm() / reference.norm().clamp_min(1e-12))
    diagnostic = dict(relative_l2_vs_bf16_library=rel, max_abs_vs_bf16_library=float(diff.abs().max()),
                      coarse_relative_l2_limit=0.05)
    if not math.isfinite(rel) or rel > 0.05:
        raise RuntimeError(f'Synthetic diagnostic failed: {diagnostic}')
    if a.impl in PAIR:
        # Context projection and persistent slice write must be identical.
        lo, hi = shape['prefix'], shape['prefix'] + shape['context']
        k = layer.k_cache[:, :, lo:hi].clone()
        v = layer.v_cache[:, :, lo:hi].clone()
        other = PAIR[1] if a.impl == PAIR[0] else PAIR[0]
        layer.set_attn_impl(other)
        paired = call().float()
        if not torch.equal(k, layer.k_cache[:, :, lo:hi]) or not torch.equal(v, layer.v_cache[:, :, lo:hi]):
            raise RuntimeError('Controlled pair changed committed context KV')
        diagnostic['controlled_context_kv_exact'] = True
        diagnostic['controlled_pair_max_abs'] = float((test - paired).abs().max())
        if not torch.isfinite(paired).all(): raise RuntimeError('Nonfinite controlled pair output')
        layer.set_attn_impl(a.impl)
        del k,v,paired
    del reference,test,diff
    for _ in range(a.warmup): call()
    torch.cuda.synchronize()
    if a.ncu:
        torch.cuda.nvtx.range_push('measure')
        try:
            call()
            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()
        save(a.out, dict(metadata=metadata(), shape=shape, diagnostic=diagnostic, requested_ncu_metrics=os.environ.get('MIND_THE_CACHE_NCU_METRICS','').split(',') if os.environ.get('MIND_THE_CACHE_NCU_METRICS') else [], workload='single synthetic attention layer, BF16 autocast'))
        return
    # Uninstrumented whole-layer GPU stream time; separate instrumented pass below.
    totals=[]
    for _ in range(a.repeats):
        s,e = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        s.record(); call(); e.record(); e.synchronize(); totals.append(s.elapsed_time(e))
    timer = ScopedTimer(torch.device('cuda')); timer.enabled=True
    records=[]
    orig_block, orig_impl = block.record_function, attn_impls.record_function
    try:
        block.record_function = timer.scope
        attn_impls.record_function = timer.scope
        for _ in range(a.repeats):
            timer.reset(); call(); records.append(timer.summarize())
    finally:
        block.record_function, attn_impls.record_function = orig_block, orig_impl
    layer.collect_kernel_resources = True
    call(); torch.cuda.synchronize()
    save(a.out, dict(metadata=metadata(), shape=shape, whole_layer_ms_per_batch=totals,
        component_ms_per_batch=records, diagnostic=diagnostic, resources=getattr(layer,'last_kernel_resources',None),
        workload='one synthetic attention layer; FP32 weights under BF16 autocast; warm cache; includes output projection'))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['replay','full','layer','gate','full-ncu'])
    p.add_argument('--out', required=True)
    p.add_argument('--ckpt', default=prepared('checkpoint'))
    p.add_argument('--vq', default=prepared('tokenizer'))
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--readers', nargs='+', choices=READERS+PAIR, default=list(READERS))
    p.add_argument('--batches', nargs='+', type=int, default=[1,16,24,32,40,48,64])
    p.add_argument('--seeds', nargs='+', type=int, default=[7,8,9])
    p.add_argument('--replay-batch', type=int, default=8)
    p.add_argument('--replay-dir', type=Path)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--component-repeats', type=int, default=3)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--step', type=int, default=20)
    p.add_argument('--prefix', type=int)
    p.add_argument('--impl', choices=READERS+PAIR, default='contiguous')
    p.add_argument('--ncu', action='store_true')
    a=p.parse_args(argv)
    if not torch.cuda.is_available(): p.error('CUDA GPU required')
    if min(a.batches+[a.batch,a.replay_batch,a.warmup,a.repeats,a.component_repeats]) < 1: p.error('positive counts required')
    if len(set(a.batches)) != len(a.batches) or len(set(a.readers)) != len(a.readers) or len(set(a.seeds)) != len(a.seeds): p.error('duplicate workloads or seeds')
    load_groups(256, a.steps)  # rejects schedules without released group sizes
    if a.mode != 'gate' and Path(a.out).exists(): p.error('output exists; use a fresh path')
    {'replay':replay,'full':full,'layer':layer_bench,'gate':gate,'full-ncu':full_ncu}[a.mode](a)
