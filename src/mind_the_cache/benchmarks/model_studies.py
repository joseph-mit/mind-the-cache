#!/usr/bin/env python3
"""Studies of the full LPD model on one GPU: profiles, cache layouts, kernels, replay and FID.

Each study is selected by name with --studies:

  profile             attention and cache-write share of a request at batch 1 and 8
  cache-layouts       matched head-major and token-major caches under the same reader
  kernel-matrix       every passing reader at batch 1 and 64 and at 16x20 and 16x32 steps
  fid-uncertainty     paired bootstrap interval for an FID difference from saved features
  backend-replay      PyTorch backend, eager/compile/CUDA Graphs and unseen-input replay
  last-block          query-only final layer: stage-by-stage replay and matched timing
  first-block         shared first-layer projection across guidance branches
  fixed-token-replay  every reader against an FP32 baseline with the same tokens

--quick keeps every shape and schedule but caps iteration counts above 10 at 10, which
checks the pipeline end to end before a full run.
"""

import argparse
import contextlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import mind_the_cache.attention.registry as attn_mod
from mind_the_cache.assets import prepared
from mind_the_cache.cache.schedule import group_size_table
from mind_the_cache.evaluation import interpolate_pos_embed
from mind_the_cache.model import load_state
from mind_the_cache.model.lpd import parse_group_sizes
from mind_the_cache.model.mask import block_causal_mask


def _effective_iters(server_iters: int, quick: bool) -> int:
    """With --quick, cap iteration counts above 10 at 10."""
    if quick and server_iters > 10:
        return 10
    return server_iters


# ==============================================================================
# 1. Device-Agnostic Event Timer (CUDA Events on GPU, perf_counter on CPU)
# ==============================================================================

class ScopedTimer:
    """Measures GPU stream time via CUDA events when on CUDA, or wall time on CPU."""

    def __init__(self, device: torch.device):
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.enabled = False
        self._records = []

    def reset(self):
        self._records.clear()

    @contextlib.contextmanager
    def scope(self, name: str):
        if not self.enabled:
            yield
            return
        if self.is_cuda:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            try:
                yield
            finally:
                e.record()
                self._records.append((name, s, e))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                t1 = time.perf_counter()
                self._records.append((name, (t1 - t0) * 1000.0, None))

    def summarize(self):
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        totals = defaultdict(float)
        counts = defaultdict(int)
        for name, a, b in self._records:
            ms = float(a.elapsed_time(b)) if self.is_cuda else float(a)
            totals[name] += ms
            counts[name] += 1
        return {k: {"calls": counts[k], "total_ms": totals[k]} for k in totals}


# ==============================================================================
# 2. LPD + VQGAN runner shared by every study
# ==============================================================================

class RealLPDRunner:
    """Single-GPU LPD + VQGAN runner; --quick changes iteration counts only."""

    def __init__(self, args, device, dtype):
        from mind_the_cache.model import lpd as lpd_mod
        from mind_the_cache.model.vqgan import VQModel

        self.device = device
        self.dtype = dtype
        self.args = args
        self.group_sizes_lookup = group_size_table()

        self.vqgan = VQModel(codebook_size=args.vqgan_vocab_size).to(device).eval()
        self.model = lpd_mod.__dict__[args.model](
            img_size=args.img_size,
            vqgan_stride=args.vqgan_stride,
            class_num=args.class_num,
            vqgan_vocab_size=args.vqgan_vocab_size,
            attn_impl="baseline",
        ).to(device).eval()
        if args.random_weights:
            print("Using randomly initialized LPD and VQ weights: timings only, no image or accuracy results.")
        else:
            if not (args.vqgan_path and os.path.exists(args.vqgan_path)):
                raise FileNotFoundError(f"VQ tokenizer not found: {args.vqgan_path!r} (or pass --random_weights)")
            if not (args.pretrained_ckpt and os.path.exists(args.pretrained_ckpt)):
                raise FileNotFoundError(f"LPD checkpoint not found: {args.pretrained_ckpt!r} (or pass --random_weights)")
            vq_ckpt = load_state(args.vqgan_path, trusted=args.trust_checkpoints)
            self.vqgan.load_state_dict(vq_ckpt["model"] if "model" in vq_ckpt else vq_ckpt)
            ckpt = load_state(args.pretrained_ckpt, trusted=args.trust_checkpoints)
            sd = ckpt["model"] if "model" in ckpt else ckpt
            if "pos_embed" in sd and self.model.pos_embed.shape != sd["pos_embed"].shape:
                sd["pos_embed"] = interpolate_pos_embed(sd, self.model)
            self.model.load_state_dict(sd)
        for p in self.vqgan.parameters():
            p.requires_grad = False

        self._mask_cache = {}

    def _get_schedule(self, steps: int):
        res_key = f"{self.args.img_size} resolution"
        step_key = f"{steps} steps"
        if res_key in self.group_sizes_lookup and step_key in self.group_sizes_lookup[res_key]:
            gs_list = parse_group_sizes(self.group_sizes_lookup[res_key][step_key])
        else:
            base, rem = divmod(self.model.seq_len, steps)
            gs_list = [base + (1 if i < rem else 0) for i in range(steps)]
        if steps not in self._mask_cache:
            self._mask_cache[steps] = block_causal_mask(gs_list, device=self.device)
        return gs_list, self._mask_cache[steps]

    def _configure_blocks(self, attn_impl: str, cache_layout: str):
        for blk in self.model.blocks:
            if hasattr(blk.attn, "set_attn_impl"):
                blk.attn.set_attn_impl(attn_impl)
            else:
                from mind_the_cache.attention.registry import get_attn_fn
                blk.attn.attn_impl = attn_impl
                blk.attn.attn_fn = get_attn_fn(attn_impl)
            if hasattr(blk.attn, "cache_layout"):
                blk.attn.cache_layout = cache_layout

    @torch.no_grad()
    def sample_and_decode(
        self,
        batch_size: int,
        steps: int,
        attn_impl: str,
        cache_layout: str = "indexed",
        timer: ScopedTimer = None,
        seed: int = 0,
    ):
        self._configure_blocks(attn_impl, cache_layout)
        group_sizes, attn_mask = self._get_schedule(steps)

        torch.manual_seed(seed)
        np.random.seed(seed)
        labels = torch.arange(batch_size, device=self.device) % self.args.class_num
        orders = self.model.sample_orders(bsz=batch_size)

        use_bf16 = (self.dtype == torch.bfloat16)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            with (timer.scope("LPD::SampleTokens") if timer else contextlib.nullcontext()):
                tokens = self.model.sample_tokens(
                    bsz=batch_size,
                    cfg=self.args.cfg,
                    cfg_schedule=self.args.cfg_schedule,
                    labels=labels,
                    temperature=self.args.temperature,
                    top_k=self.args.top_k,
                    top_p=self.args.top_p,
                    group_sizes=group_sizes,
                    attn_mask=attn_mask,
                    orders=orders,
                )

            side = int(tokens.shape[1] ** 0.5)
            with (timer.scope("VQGAN::Decode") if timer else contextlib.nullcontext()):
                imgs = self.vqgan.decode_code(tokens, shape=(tokens.shape[0], -1, side, side))

        return imgs


def build_runner(args, device, dtype):
    """Always uses the real LPD + VQGAN model; --quick only caps iteration counts > 10."""
    return RealLPDRunner(args, device, dtype)


def sync_device(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_mem(device: torch.device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    return 0.0


# ==============================================================================
# 3. Reference Masked Attention & Kernel Dispatcher
# ==============================================================================

def build_lpd_mask(num_new_ctx: int, num_query: int, n_ctx_total: int, device: torch.device):
    """Exact boolean mask: context queries see [0, n_ctx_total); query tokens see all KV."""
    n_q = num_new_ctx + num_query
    n_kv = n_ctx_total + num_query
    mask = torch.ones((n_q, n_kv), dtype=torch.bool, device=device)
    if num_new_ctx > 0 and num_query > 0:
        mask[:num_new_ctx, n_ctx_total:] = False
    return mask


def reference_lpd_attn_fp32(q, k, v, num_new_ctx: int, num_query: int):
    """High-precision FP32 reference for replay checks."""
    n_ctx_total = k.shape[-2] - num_query
    mask = build_lpd_mask(num_new_ctx, num_query, n_ctx_total, q.device)
    qf, kf, vf = q.float(), k.float(), v.float()
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf)


def call_attn_impl(impl_name, q, k, v, num_new_ctx, num_query, mask=None, **kwargs):
    """Dispatches to models.attn_impls if loaded, else falls back to PyTorch SDPA."""
    if attn_mod is not None and impl_name in getattr(attn_mod, "ATTN_REGISTRY", {}):
        fn = attn_mod.get_attn_fn(impl_name)
        return fn(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=0.0,
            num_new_ctx=num_new_ctx,
            num_query_tokens=num_query,
            **kwargs,
        )
    if k is None and "k_ctx" in kwargs:
        k = torch.cat([kwargs["k_ctx"], kwargs["k_qry"]], dim=-2)
        v = torch.cat([kwargs["v_ctx"], kwargs["v_qry"]], dim=-2)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)


# ==============================================================================
# Profile: Single-GPU Profile at Batch 1 and Batch 8 (Sampling + Decode Breakdown)
# ==============================================================================

def _collect_profiler_stages(runner, bsz: int, steps: int, iters: int = 2):
    """Collects exact CUDA kernel time (ms) for record_function scopes in models/block.py."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        for i in range(iters):
            runner.sample_and_decode(bsz, steps, attn_impl="baseline", cache_layout="indexed", seed=100 + i)
    torch.cuda.synchronize()

    stage_ms = {}
    for evt in prof.key_averages():
        if evt.key.startswith("LPD::") or evt.key.startswith("VQGAN::"):
            dev_us = getattr(evt, "device_time_total", getattr(evt, "cuda_time_total", 0.0))
            stage_ms[evt.key] = float(dev_us) / 1000.0 / max(iters, 1)
    return stage_ms


def run_profile(runner, args, device):
    print("\n=== Profile: Single-GPU Profile (Attention & Cache-Write Share) ===")
    batch_sizes = [1, 8]
    steps = args.generation_steps
    warmup = _effective_iters(2, args.quick)
    iters = _effective_iters(5, args.quick)
    prof_iters = _effective_iters(2, args.quick)
    default_layout = "indexed"

    results = {}
    for bsz in batch_sizes:
        for _ in range(warmup):
            runner.sample_and_decode(bsz, steps, attn_impl="baseline", cache_layout=default_layout)
        sync_device(device)

        timer = ScopedTimer(device)
        reset_peak_mem(device)
        timer.enabled = True

        t0 = time.perf_counter()
        with timer.scope("Total::SampleAndDecode"):
            for i in range(iters):
                runner.sample_and_decode(
                    bsz, steps, attn_impl="baseline", cache_layout=default_layout, timer=timer, seed=i
                )
        sync_device(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        timer.enabled = False

        stats = timer.summarize()
        total_gpu_ms = stats.get("Total::SampleAndDecode", {}).get("total_ms", wall_ms)
        total_imgs = bsz * iters
        per_batch_gpu_ms = total_gpu_ms / iters

        if device.type != "cuda":
            attn_ms = kv_ms = sdpa_ms = 0.0
            vqgan_ms = stats.get("VQGAN::Decode", {}).get("total_ms", 0.0) / iters
            prof_stages = {}
        else:
            prof_stages = _collect_profiler_stages(runner, bsz, steps, iters=prof_iters)
            kv_ms = prof_stages.get("LPD::Attn_KVCache_Update", 0.0)
            sdpa_ms = prof_stages.get("LPD::Attention_SDPA_Core", 0.0)
            qkv_ms = prof_stages.get("LPD::Attn_QKV_Proj", 0.0)
            out_ms = prof_stages.get("LPD::Attn_Out_Proj", 0.0)
            attn_ms = qkv_ms + kv_ms + sdpa_ms + out_ms
            vqgan_ms = stats.get("VQGAN::Decode", {}).get("total_ms", 0.0) / iters

        entry = {
            "batch_size": bsz,
            "steps": steps,
            "iters": iters,
            "wall_ms_per_img": wall_ms / total_imgs,
            "gpu_ms_per_img": total_gpu_ms / total_imgs,
            "attn_pct_of_gpu": 100.0 * attn_ms / max(per_batch_gpu_ms, 1e-9),
            "sdpa_core_pct_of_gpu": 100.0 * sdpa_ms / max(per_batch_gpu_ms, 1e-9),
            "kv_cache_write_pct_of_gpu": 100.0 * kv_ms / max(per_batch_gpu_ms, 1e-9),
            "vqgan_decode_pct_of_gpu": 100.0 * vqgan_ms / max(per_batch_gpu_ms, 1e-9),
            "peak_mem_mb": get_peak_mem_mb(device),
            "raw_stages": stats,
            "profiler_stages_ms_per_batch": prof_stages,
        }
        results[f"batch_{bsz}"] = entry
        print(
            f"  B={bsz:2d} | {entry['gpu_ms_per_img']:.2f} ms/img | "
            f"Attn={entry['attn_pct_of_gpu']:.1f}% (SDPA={entry['sdpa_core_pct_of_gpu']:.1f}%) | "
            f"KVCache={entry['kv_cache_write_pct_of_gpu']:.1f}% | VQGAN={entry['vqgan_decode_pct_of_gpu']:.1f}%"
        )

    return results


# ==============================================================================
# Cache layouts: Matched KV-Cache Layout Comparison for Key-Split Attention
# ==============================================================================

# Query-cache implementations. They pick their own
# write policy inside Attention, so cache_layout does not apply to them, and
# Unseen-input replay's raw-attention replay cannot exercise them (not replay-gated).
QUERY_CACHE_KERNELS = {
    "cached_triton": "consecutive",
    "query_buffer_triton": "direct_query",
    "fused_query": "direct_query_fused",
}


def run_cache_layouts(runner, args, device):
    print("\n=== Cache layouts: Matched KV-Cache Layout Comparison (Same Reader) ===")
    readers = ["baseline", "split_cq_qq_unified_fixed", "split_cq_qq_unified", "split_cq_qq_triton"]
    layouts = ["indexed", "consecutive", "direct_query"]
    configs = [(1, 20), (16, 20), (16, 32)]
    iters = _effective_iters(5, args.quick)

    rows = []
    for bsz, steps in configs:
        baseline_indexed_img = None
        for reader in readers:
            ref_img = None
            for layout in layouts:
                # Warmup
                runner.sample_and_decode(bsz, steps, attn_impl=reader, cache_layout=layout, seed=42)
                sync_device(device)

                t0 = time.perf_counter()
                out_img = None
                for i in range(iters):
                    out_img = runner.sample_and_decode(
                        bsz, steps, attn_impl=reader, cache_layout=layout, seed=42 + i
                    )
                sync_device(device)
                ms_per_img = ((time.perf_counter() - t0) * 1000.0) / (bsz * iters)

                if ref_img is None:
                    ref_img = out_img
                    max_diff = 0.0
                else:
                    max_diff = float((out_img - ref_img).abs().max().item())
                if reader == "baseline" and layout == "indexed":
                    baseline_indexed_img = out_img

                row = {
                    "batch_size": bsz,
                    "steps": steps,
                    "reader": reader,
                    "cache_layout": layout,
                    "ms_per_img": ms_per_img,
                    "replay_max_diff_vs_indexed": max_diff,
                    "replay_pass": max_diff < 1e-2,
                }
                rows.append(row)
                print(
                    f"  B={bsz:2d} S={steps:2d} | {reader:<26} | {layout:<11} | "
                    f"{ms_per_img:7.3f} ms/img | diff={max_diff:.2e} ({'PASS' if row['replay_pass'] else 'FAIL'})"
                )

        # Query-cache kernels: one row each, compared with baseline + indexed.
        for kname, policy in QUERY_CACHE_KERNELS.items():
            row = {"batch_size": bsz, "steps": steps, "reader": kname, "cache_layout": policy}
            try:
                runner.sample_and_decode(bsz, steps, attn_impl=kname, seed=42)
                sync_device(device)
                t0 = time.perf_counter()
                for i in range(iters):
                    out_img = runner.sample_and_decode(bsz, steps, attn_impl=kname, seed=42 + i)
                sync_device(device)
                row["ms_per_img"] = ((time.perf_counter() - t0) * 1000.0) / (bsz * iters)
                max_diff = float((out_img - baseline_indexed_img).abs().max().item())
                # Informational only: sampled tokens diverge from baseline after any
                # rounding difference, so this is not a replay check.
                row["image_max_diff_vs_baseline_indexed"] = max_diff
                print(
                    f"  B={bsz:2d} S={steps:2d} | {kname:<26} | {policy:<11} | "
                    f"{row['ms_per_img']:7.3f} ms/img | img_diff_vs_baseline={max_diff:.2e} (info)"
                )
            except Exception as e:  # unsupported shape/device: record, don't abort the run
                row["error"] = f"{type(e).__name__}: {e}"
                print(f"  B={bsz:2d} S={steps:2d} | {kname:<26} | SKIPPED ({row['error']})")
            rows.append(row)
    return rows


# ==============================================================================
# Kernel matrix: Common Single-H20 Kernel Matrix (B=1, 64, 16x20, 16x32)
# ==============================================================================

def run_kernel_matrix(runner, passing_kernels, args, device):
    print("\n=== Kernel matrix: Single-GPU Kernel Comparison Matrix & Ordering Check ===")
    matrix_cfgs = [
        {"label": "b1_s20_latency", "bsz": 1, "steps": 20},
        {"label": "b64_s20_throughput", "bsz": 64, "steps": 20},
        {"label": "b16_s20_ordering", "bsz": 16, "steps": 20},
        {"label": "b16_s32_ordering", "bsz": 16, "steps": 32},
    ]
    iters = _effective_iters(5, args.quick)

    results = {}
    rankings = {}
    for cfg in matrix_cfgs:
        cfg_rows = []
        for kname in list(passing_kernels) + list(QUERY_CACHE_KERNELS):
            try:
                runner.sample_and_decode(cfg["bsz"], cfg["steps"], attn_impl=kname, seed=0)
                sync_device(device)
                reset_peak_mem(device)

                t0 = time.perf_counter()
                for i in range(iters):
                    runner.sample_and_decode(cfg["bsz"], cfg["steps"], attn_impl=kname, seed=i)
                sync_device(device)
            except Exception as e:  # unsupported shape/device: record, don't abort the run
                print(f"      {kname:<26} SKIPPED ({type(e).__name__}: {e})")
                continue
            elapsed_s = time.perf_counter() - t0
            total_imgs = cfg["bsz"] * iters

            rec = {
                "kernel": kname,
                "ms_per_img": (elapsed_s * 1000.0) / total_imgs,
                "imgs_per_sec": total_imgs / max(elapsed_s, 1e-9),
                "peak_mem_mb": get_peak_mem_mb(device),
                "replay_gated": kname not in QUERY_CACHE_KERNELS,
            }
            cfg_rows.append(rec)

        cfg_rows.sort(key=lambda r: r["ms_per_img"])
        rankings[cfg["label"]] = [r["kernel"] for r in cfg_rows]
        results[cfg["label"]] = cfg_rows
        print(f"  [{cfg['label']}] rank={rankings[cfg['label']]}")
        for r in cfg_rows:
            print(
                f"      {r['kernel']:<26} {r['ms_per_img']:8.3f} ms/img | "
                f"{r['imgs_per_sec']:8.2f} img/s | peak={r['peak_mem_mb']:.1f} MB"
            )

    ordering_consistent = len({tuple(v) for v in rankings.values()}) == 1
    return {"configs": results, "rankings": rankings, "ordering_consistent": ordering_consistent}


# ==============================================================================
# Fixed-token replay: Fixed-Token Replay of Every Kernel Against an FP32 Baseline
# ==============================================================================
# Each kernel decodes the same frozen tokens; we compare guided logits, both
# guidance branches, and every layer's committed KV cache with an FP32 baseline.
# Gate: a kernel passes if its errors are no worse than the worst ACCEPTED
# implementation (BF16 baseline and the replay-passing 5.1 split kernels), using
# robust statistics (mean and 99.9th-percentile error), over several seeds.
# Each trial decodes from a freshly zeroed cache, so trials start from equal states.

ACCEPTED = ["baseline_bf16", "baseline_consecutive", "split_cq_qq_unified_fixed",
            "split_cq_qq_unified", "split_cq_qq_triton"]
GATE_SLACK = 1.05                   # may exceed the accepted envelope by at most 5%
REPLAY_SEEDS = (7, 8, 9)
APPENDIX_LOGIT_TOL = (0.15, 0.02)   # (atol, rtol), report Appendix C
APPENDIX_CACHE_TOL = (0.08, 0.02)
TUNING_CONFIGS = [(16, 4), (32, 4), (64, 4), (16, 8), (32, 8), (64, 8)]
BRANCHES = ("guided", "cond", "uncond")


def _err_stats(cur, ref, atol, rtol):
    err = (cur - ref).abs().flatten()
    q = err if err.numel() <= 2 ** 24 else err[torch.randperm(err.numel(), device=err.device)[:2 ** 24]]
    return {
        "mean": float(err.mean().item()),
        "p999": float(torch.quantile(q, 0.999).item()),
        "max": float(err.max().item()),
        "appendix_over": float((err - (atol + rtol * ref.abs().flatten())).max().item()),
    }


@torch.no_grad()
def _replay(runner, steps, bsz, labels, orders, attn_impl, cache_layout="indexed",
            bf16=True, precise=False, forced=None, ref=None, kernel_config=None):
    """One fixed-token decode. Without ref, returns captured logits and caches;
    with ref, returns error statistics against it."""
    model, args = runner.model, runner.args
    runner._configure_blocks(attn_impl, cache_layout)
    for blk in model.blocks:
        blk.attn.precise_attention = precise
        if kernel_config is not None:
            blk.attn.kernel_config = kernel_config
    group_sizes, attn_mask = runner._get_schedule(steps)
    steps_out, cache_out = [], []
    cap = {"steps": [], "cache": {}}

    def step_hook(i, guided, raw):
        g = guided.float()
        cond, uncond = raw.float().chunk(2, dim=0) if raw.shape[0] != g.shape[0] else (raw.float(), raw.float())
        cur = {"guided": g, "cond": cond, "uncond": uncond}
        if ref is None:
            cap["steps"].append({k: v.clone() for k, v in cur.items()})
            return
        r = ref["steps"][i]
        row = {k: _err_stats(cur[k], r[k], *APPENDIX_LOGIT_TOL) for k in BRANCHES}
        row["argmax_agree"] = float((g.argmax(-1) == r["guided"].argmax(-1)).float().mean().item())
        steps_out.append(row)

    def cache_hook(m, end):
        for li, blk in enumerate(m.blocks):
            for name in ("k", "v"):
                cur = getattr(blk.attn, f"{name}_cache")[:, :, :end].float()
                if ref is None:
                    cap["cache"][(li, name)] = cur.clone()
                else:
                    cache_out.append(_err_stats(cur, ref["cache"][(li, name)], *APPENDIX_CACHE_TOL))

    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
            tokens = model.sample_tokens(
                bsz=bsz, cfg=args.cfg, cfg_schedule=args.cfg_schedule, labels=labels,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                group_sizes=group_sizes, attn_mask=attn_mask, orders=orders,
                forced_tokens=forced, step_hook=step_hook, cache_hook=cache_hook,
            )
    finally:
        for blk in model.blocks:
            blk.attn.precise_attention = False
            if hasattr(blk.attn, "kernel_config"):
                del blk.attn.kernel_config
    if ref is None:
        return tokens, cap
    stats = {}
    for k in BRANCHES:
        stats[f"{k}_mean"] = float(np.mean([e[k]["mean"] for e in steps_out]))
        stats[f"{k}_p999"] = float(np.mean([e[k]["p999"] for e in steps_out]))
        stats[f"{k}_max"] = max(e[k]["max"] for e in steps_out)
    stats["cache_mean"] = float(np.mean([c["mean"] for c in cache_out]))
    stats["cache_p999"] = max(c["p999"] for c in cache_out)
    stats["cache_max"] = max(c["max"] for c in cache_out)
    stats["min_argmax_agree"] = min(e["argmax_agree"] for e in steps_out)
    stats["appendix_pass"] = (max(e[k]["appendix_over"] for e in steps_out for k in BRANCHES) <= 0
                              and max(c["appendix_over"] for c in cache_out) <= 0)
    return tokens, stats


GATED_STATS = [f"{k}_{s}" for k in BRANCHES for s in ("mean", "p999")] + ["cache_mean", "cache_p999"]


def _ratio_to_envelope(r, env):
    """Worst ratio of a kernel's statistic to the accepted envelope (<= GATE_SLACK passes)."""
    return max(r[s] / max(env[s], 1e-12) for s in GATED_STATS)


def run_fixed_token_replay(runner, args, device):
    print("\n=== Fixed-token replay: Fixed-Token Replay vs FP32 (accepted-kernel envelope gate) ===")
    bsz = 8
    candidates = [(k, p) for k in QUERY_CACHE_KERNELS for p in (False, True)]
    runs = [("baseline_bf16", "baseline", "indexed", False),
            ("baseline_bf16_repeat", "baseline", "indexed", False),
            ("baseline_consecutive", "baseline", "consecutive", False),
            ("split_cq_qq_unified_fixed", "split_cq_qq_unified_fixed", "indexed", False),
            ("split_cq_qq_unified", "split_cq_qq_unified", "indexed", False),
            ("split_cq_qq_triton", "split_cq_qq_triton", "indexed", False)]
    runs += [(k + ("_precise" if p else ""), k, "indexed", p) for k, p in candidates]

    results = {"gate": {"accepted": ACCEPTED, "slack": GATE_SLACK, "stats": GATED_STATS,
                        "seeds": list(REPLAY_SEEDS)}}
    worst = {}  # name -> worst envelope ratio over seeds and schedules
    for steps in (20, 32):
        for seed in REPLAY_SEEDS:
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            labels = torch.as_tensor(rng.integers(0, args.class_num, bsz), device=device)
            orders = torch.as_tensor(
                np.stack([rng.permutation(runner.model.seq_len) for _ in range(bsz)]), device=device
            ).long()
            tokens, _ = _replay(runner, steps, bsz, labels, orders, "baseline")
            _, ref = _replay(runner, steps, bsz, labels, orders, "baseline", bf16=False, forced=tokens)

            rows = {}
            for name, impl, layout, precise in runs:
                try:
                    _, rows[name] = _replay(runner, steps, bsz, labels, orders, impl, layout,
                                            precise=precise, forced=tokens, ref=ref)
                except Exception as e:  # unsupported shape/device: record, don't abort
                    rows[name] = {"error": f"{type(e).__name__}: {e}"}
            ok = [rows[a] for a in ACCEPTED if "error" not in rows[a]]
            env = {s: max(r[s] for r in ok) for s in GATED_STATS}

            print(f"  [steps={steps}, seed={seed}, B={bsz}] envelope from {len(ok)} accepted runs: "
                  f"guided mean={env['guided_mean']:.2e} p99.9={env['guided_p999']:.2e} | "
                  f"cache mean={env['cache_mean']:.2e} p99.9={env['cache_p999']:.2e}")
            for name, r in rows.items():
                if "error" in r:
                    print(f"    {name:<28} SKIPPED ({r['error']})")
                    continue
                ratio = _ratio_to_envelope(r, env)
                r["envelope_ratio"] = ratio
                worst[name] = max(worst.get(name, 0.0), ratio)
                print(f"    {name:<28} ratio={ratio:.3f} | guided mean={r['guided_mean']:.2e} "
                      f"p99.9={r['guided_p999']:.2e} max={r['guided_max']:.2e} | "
                      f"cond/uncond p99.9={r['cond_p999']:.2e}/{r['uncond_p999']:.2e} | "
                      f"cache p99.9={r['cache_p999']:.2e} | argmax>={r['min_argmax_agree']:.3f} | "
                      f"appendix {'PASS' if r['appendix_pass'] else 'FAIL'}")
            results[f"steps_{steps}_seed_{seed}"] = {"envelope": env, "runs": rows}

            # Tuning trials once: each tile/warp setting twice, each from a fresh cache.
            if steps == 20 and seed == REPLAY_SEEDS[0]:
                trials = {}
                print("  Tuning trials (fresh cache per trial; A vs B must match exactly):")
                for impl in QUERY_CACHE_KERNELS:
                    for cfgk in TUNING_CONFIGS:
                        key = f"{impl}_tile{cfgk[0]}_warps{cfgk[1]}"
                        try:
                            _, a = _replay(runner, steps, bsz, labels, orders, impl, forced=tokens,
                                           ref=ref, kernel_config=cfgk)
                            _, b = _replay(runner, steps, bsz, labels, orders, impl, forced=tokens,
                                           ref=ref, kernel_config=cfgk)
                        except Exception as e:
                            trials[key] = {"error": f"{type(e).__name__}: {e}"}
                            print(f"    {key:<34} SKIPPED ({trials[key]['error']})")
                            continue
                        same = all(a[s] == b[s] for s in GATED_STATS)
                        ratio = _ratio_to_envelope(a, env)
                        trials[key] = {"trials_identical": same, "envelope_ratio": ratio,
                                       "pass": same and ratio <= GATE_SLACK}
                        print(f"    {key:<34} identical={same} ratio={ratio:.3f} "
                              f"{'PASS' if trials[key]['pass'] else 'FAIL'}")
                results["tuning_trials"] = trials
            del ref

    print(f"  VERDICT (worst ratio over {len(REPLAY_SEEDS)} seeds x 2 schedules; pass <= {GATE_SLACK}):")
    verdict = {}
    for name, ratio in worst.items():
        verdict[name] = {"worst_envelope_ratio": ratio, "pass": ratio <= GATE_SLACK}
        tag = "accepted (defines envelope)" if name in ACCEPTED else ("PASS" if ratio <= GATE_SLACK else "FAIL")
        print(f"    {name:<28} worst ratio={ratio:.3f}  {tag}")
    results["verdict"] = verdict
    runner._configure_blocks("baseline", "indexed")
    return results


# ==============================================================================
# FID uncertainty: Paired Bootstrap Uncertainty Estimate for FID Difference
# ==============================================================================

def _matrix_sqrt_psd(mat: np.ndarray) -> np.ndarray:
    """Computes symmetric/PSD matrix square root (uses scipy if installed, else eigh)."""
    try:
        from scipy import linalg
        covmean, _ = linalg.sqrtm(mat, disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        return covmean
    except ImportError:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (mat + mat.T))
        eigvals = np.clip(eigvals, 0.0, None)
        return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    diff = mu1 - mu2
    s2_sqrt = _matrix_sqrt_psd(sigma2)
    inner = s2_sqrt @ sigma1 @ s2_sqrt
    covmean = _matrix_sqrt_psd(inner)
    tr_covmean = np.trace(covmean)
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


def fid_from_features(feats: np.ndarray, mu_ref: np.ndarray, sigma_ref: np.ndarray) -> float:
    mu = np.mean(feats, axis=0)
    sigma = np.cov(feats, rowvar=False)
    return frechet_distance(mu, sigma, mu_ref, sigma_ref)


def _fid_gpu_factory(mu_ref, sigma_ref, device):
    """FP64 FID on GPU. Tr(sqrt(S1 S2)) = sum sqrt(eig(R S1 R)) with R = sqrt(S2), so
    the reference square root is computed once and each call needs one eigvalsh."""
    mu_r = torch.as_tensor(mu_ref, dtype=torch.float64, device=device)
    s_r = torch.as_tensor(sigma_ref, dtype=torch.float64, device=device)
    w, v = torch.linalg.eigh(s_r)
    root_r = (v * w.clamp_min(0).sqrt()) @ v.T
    tr_r = torch.trace(s_r)

    def fid(feats):
        x = feats if torch.is_tensor(feats) else torch.as_tensor(feats, dtype=torch.float64, device=device)
        mu = x.mean(0)
        xc = x - mu
        sigma = xc.T @ xc / (x.shape[0] - 1)
        eig = torch.linalg.eigvalsh(root_r @ sigma @ root_r).clamp_min(0)
        return float(((mu - mu_r) ** 2).sum() + torch.trace(sigma) + tr_r - 2 * eig.sqrt().sum())

    return fid


def run_fid_uncertainty(args):
    print("\n=== FID uncertainty: Paired Bootstrap Uncertainty for ΔFID ===")
    if not (args.fid_feat_a and args.fid_feat_b and args.fid_stats_file):
        rng = np.random.default_rng(1234)
        n_samples, feat_dim = 400, 32
        mu_ref = np.zeros(feat_dim, dtype=np.float64)
        sigma_ref = np.eye(feat_dim, dtype=np.float64)
        base_feats = rng.normal(0.05, 1.02, size=(n_samples, feat_dim))
        feats_a = base_feats
        feats_b = base_feats + rng.normal(-0.005, 0.05, size=(n_samples, feat_dim))
        n_boot = _effective_iters(args.fid_bootstrap_samples, args.quick)
        mode = "synthetic_fallback_features"
    else:
        fa = np.load(args.fid_feat_a)
        fb = np.load(args.fid_feat_b)
        ref = np.load(args.fid_stats_file)
        feats_a = fa["features"] if "features" in fa else fa["arr_0"]
        feats_b = fb["features"] if "features" in fb else fb["arr_0"]
        for key in ("image_ids", "class_ids", "orders", "seeds"):
            if key in fa and key in fb:
                assert np.array_equal(fa[key], fb[key]), f"Pairing mismatch on '{key}'!"
        assert feats_a.shape == feats_b.shape, f"Shape mismatch: {feats_a.shape} vs {feats_b.shape}"
        mu_ref, sigma_ref = ref["mu"], ref["sigma"]
        n_boot = _effective_iters(args.fid_bootstrap_samples, args.quick)
        mode = "paired_npz_features"

    if torch.cuda.is_available() and mode == "paired_npz_features":
        # 50K x 2048 features: CPU bootstrap would take hours; FP64 on GPU takes minutes.
        dev = torch.device("cuda")
        fid_fn = _fid_gpu_factory(mu_ref, sigma_ref, dev)
        ta = torch.as_tensor(feats_a, dtype=torch.float64, device=dev)
        tb = torch.as_tensor(feats_b, dtype=torch.float64, device=dev)
        take = lambda t, idx: t[torch.as_tensor(idx, device=dev)]
        mode += "+gpu_fp64"
    else:
        fid_fn = lambda f: fid_from_features(f, mu_ref, sigma_ref)
        ta, tb = feats_a, feats_b
        take = lambda t, idx: t[idx]

    fid_a = fid_fn(ta)
    fid_b = fid_fn(tb)
    obs_delta = fid_b - fid_a

    rng = np.random.default_rng(args.seed)
    n = feats_a.shape[0]
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[b] = fid_fn(take(tb, idx)) - fid_fn(take(ta, idx))
        if (b + 1) % 100 == 0:
            print(f"    bootstrap {b + 1}/{n_boot}")

    se = float(np.std(deltas, ddof=1))
    ci_low, ci_high = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_val = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))

    res = {
        "mode": mode,
        "n_paired_samples": int(n),
        "n_bootstrap": int(n_boot),
        "fid_a": fid_a,
        "fid_b": fid_b,
        "delta_fid_b_minus_a": obs_delta,
        "bootstrap_se": se,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "two_sided_p_value": p_val,
    }
    print(
        f"  FID_A={fid_a:.4f} | FID_B={fid_b:.4f} | ΔFID={obs_delta:+.4f} "
        f"(SE={se:.4f}, 95% CI=[{ci_low:+.4f}, {ci_high:+.4f}], p={p_val:.4f})"
    )
    return res


# ==============================================================================
# Backend: Matched PyTorch Attention Backend + Eager vs Compile vs CUDA Graphs
# Unseen-input replay: Layer-by-Layer Unseen-Input Replay (First, Last, Uneven Groups)
# ==============================================================================

def detect_sdpa_backend(q, k, v, mask):
    """Identifies which PyTorch SDPA backend handles the given tensors/mask."""
    if q.device.type != "cuda":
        return "cpu_math"
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        for name, backend in [
            ("flash_attention", SDPBackend.FLASH_ATTENTION),
            ("cudnn_attention", SDPBackend.CUDNN_ATTENTION),
            ("efficient_attention", SDPBackend.EFFICIENT_ATTENTION),
            ("math", SDPBackend.MATH),
        ]:
            try:
                with sdpa_kernel(backend):
                    _ = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
                return name
            except RuntimeError:
                continue
    except Exception:
        pass
    return "unknown"


def run_backend_replay(args, device, dtype):
    print("\n=== Backend: Matched PyTorch Backend & Eager vs Compile vs CUDA Graphs ===")
    B, H, D = (16, 16, 64)
    n_ctx_total, num_new_ctx, num_query = (192, 16, 16)
    n_q = num_new_ctx + num_query
    n_kv = n_ctx_total + num_query

    q = torch.randn((B, H, n_q, D), device=device, dtype=dtype)
    k = torch.randn((B, H, n_kv, D), device=device, dtype=dtype)
    v = torch.randn((B, H, n_kv, D), device=device, dtype=dtype)
    mask = build_lpd_mask(num_new_ctx, num_query, n_ctx_total, device)

    selected_backend = detect_sdpa_backend(q, k, v, mask)
    iters = _effective_iters(200, args.quick)
    warmup = _effective_iters(30, args.quick)

    def bench_fn(fn):
        for _ in range(warmup):
            _ = fn()
        sync_device(device)
        timer = ScopedTimer(device)
        timer.enabled = True
        with timer.scope("run"):
            for _ in range(iters):
                _ = fn()
        stats = timer.summarize()
        return stats["run"]["total_ms"] / iters

    eager_ms = bench_fn(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0))

    compile_ms = None
    compile_status = "skipped"
    try:
        compiled_sdpa = torch.compile(
            lambda qq, kk, vv, mm: F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mm, dropout_p=0.0)
        )
        compile_ms = bench_fn(lambda: compiled_sdpa(q, k, v, mask))
        compile_status = "ok"
    except Exception as exc:
        compile_status = f"unavailable ({type(exc).__name__}: {exc})"

    cudagraph_ms = None
    cudagraph_status = "skipped_cpu"
    if device.type == "cuda":
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _static_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _static_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
            cudagraph_ms = bench_fn(lambda: g.replay())
            cudagraph_status = "ok"
        except Exception as exc:
            cudagraph_status = f"failed ({type(exc).__name__}: {exc})"

    part_5a = {
        "shape": {"B": B, "H": H, "N_q": n_q, "N_kv": n_kv, "D": D, "dtype": str(dtype)},
        "detected_sdpa_backend": selected_backend,
        "eager_ms": eager_ms,
        "compile_ms": compile_ms,
        "compile_status": compile_status,
        "cudagraph_ms": cudagraph_ms,
        "cudagraph_status": cudagraph_status,
    }
    print(
        f"  Backend={selected_backend} | Eager={eager_ms:.4f} ms | "
        f"Compile={f'{compile_ms:.4f} ms' if compile_ms else compile_status} | "
        f"CUDAGraph={f'{cudagraph_ms:.4f} ms' if cudagraph_ms else cudagraph_status}"
    )

    print("\n=== Unseen-input replay: Layer-by-Layer Unseen-Input Replay (First, Last, Uneven Groups) ===")
    kernels_to_check = ["split_cq_qq_unified_fixed", "split_cq_qq_unified", "split_cq_qq_triton"]
    group_cases = [
        {"name": "first_group", "n_ctx_total": 0, "num_new_ctx": 0, "num_query": 16},
        {"name": "middle_group", "n_ctx_total": 64, "num_new_ctx": 16, "num_query": 16},
        {"name": "last_group", "n_ctx_total": 240, "num_new_ctx": 16, "num_query": 16},
        {"name": "uneven_straddle_1", "n_ctx_total": 53, "num_new_ctx": 13, "num_query": 19},
        {"name": "uneven_straddle_2", "n_ctx_total": 117, "num_new_ctx": 35, "num_query": 29},
    ]
    num_layers = 24
    tol_max_abs = 2e-2 if dtype == torch.bfloat16 else 1e-4

    replay_results = []
    passing_by_kernel = defaultdict(lambda: True)

    for kname in kernels_to_check:
        for case in group_cases:
            worst_max_abs = 0.0
            worst_cos = 1.0
            for layer_idx in range(num_layers):
                gen = torch.Generator(device="cpu").manual_seed(10_000 + layer_idx * 97 + case["n_ctx_total"])
                nq = case["num_new_ctx"] + case["num_query"]
                nkv = case["n_ctx_total"] + case["num_query"]
                ql = torch.randn((2, H, nq, D), generator=gen).to(device=device, dtype=dtype)
                kl = torch.randn((2, H, nkv, D), generator=gen).to(device=device, dtype=dtype)
                vl = torch.randn((2, H, nkv, D), generator=gen).to(device=device, dtype=dtype)
                ml = build_lpd_mask(case["num_new_ctx"], case["num_query"], case["n_ctx_total"], device)

                ref = reference_lpd_attn_fp32(ql, kl, vl, case["num_new_ctx"], case["num_query"])
                out = call_attn_impl(kname, ql, kl, vl, case["num_new_ctx"], case["num_query"], mask=ml).float()

                max_abs = float((out - ref).abs().max().item())
                cos = float(F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item())
                worst_max_abs = max(worst_max_abs, max_abs)
                worst_cos = min(worst_cos, cos)

            passed = (worst_max_abs <= tol_max_abs) and (worst_cos >= 0.999)
            passing_by_kernel[kname] = passing_by_kernel[kname] and passed
            rec = {
                "kernel": kname,
                "group": case["name"],
                "layers_checked": num_layers,
                "worst_max_abs_err": worst_max_abs,
                "worst_cosine_sim": worst_cos,
                "passed": passed,
            }
            replay_results.append(rec)
            print(
                f"  {kname:<26} | {case['name']:<18} | max_err={worst_max_abs:.2e} | "
                f"min_cos={worst_cos:.6f} | {'PASS' if passed else 'FAIL'}"
            )

    passing_kernels = ["baseline"] + [k for k, ok in passing_by_kernel.items() if ok]
    return {"part_5a_library": part_5a, "part_5b_replay": replay_results, "passing_kernels": passing_kernels}


# ==============================================================================
# Last block: Final-Layer Query-Only Stage-by-Stage Replay & Matched Timing
# ==============================================================================

@torch.no_grad()
def run_last_block(runner, args, device):
    print("\n=== Last block: Final-Layer Query-Only Replay Debugger & Timing ===")
    # Earlier studies leave the last-timed kernel on every block; this study measures the baseline.
    runner._configure_blocks("baseline", "indexed")
    model = runner.model
    last_blk = model.blocks[-1]
    bsz = 16
    steps = args.generation_steps
    group_sizes, attn_mask = runner._get_schedule(steps)
    use_bf16 = (runner.dtype == torch.bfloat16)

    num_new_ctx = group_sizes[0]
    num_query = group_sizes[1]
    start_pos = 1
    end_pos = start_pos + num_new_ctx + num_query
    n_tot = num_new_ctx + num_query
    dim = model.head.in_features

    torch.manual_seed(123)
    x_in = torch.randn((bsz, n_tot, dim), device=device, dtype=runner.dtype)
    input_pos = torch.arange(start_pos, end_pos, device=device)

    # Under autocast, enable_kv_cache picks the autocast dtype, matching real sampling.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        model.enable_kv_cache(max_bs=bsz, max_seq_len=model.seq_len, n_cond_tokens=1, device=device)
    last_blk.attn.k_cache[:, :, :1] = torch.randn_like(last_blk.attn.k_cache[:, :, :1])
    last_blk.attn.v_cache[:, :, :1] = torch.randn_like(last_blk.attn.v_cache[:, :, :1])
    k_snap = last_blk.attn.k_cache.clone()
    v_snap = last_blk.attn.v_cache.clone()

    def _diff(name, a, b):
        af, bf = a.float(), b.float()
        return {
            "stage": name,
            "max_abs_err": float((af - bf).abs().max().item()),
            "mean_abs_err": float((af - bf).abs().mean().item()),
            "cosine_sim": float(F.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item()),
        }

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        # Full path
        last_blk.attn.k_cache.copy_(k_snap)
        last_blk.attn.v_cache.copy_(v_snap)
        n1_full = last_blk.norm1(x_in)
        attn_full = last_blk.attn.forward_inference(n1_full, input_pos, attn_mask, num_new_ctx, num_query)
        r1_full = x_in + last_blk.drop_path1(last_blk.ls1(attn_full))
        out_full = r1_full + last_blk.drop_path2(last_blk.ls2(last_blk.mlp(last_blk.norm2(r1_full))))
        logits_full = model.head(model.norm(out_full[:, -num_query:]))

        # Query-only path
        n1_qry = last_blk.norm1(x_in)
        B, N, C = n1_qry.shape
        H, D = last_blk.attn.num_heads, last_blk.attn.head_dim
        w_q, w_kv = last_blk.attn.qkv.weight.split([C, 2 * C], dim=0)
        b_q, b_kv = (
            last_blk.attn.qkv.bias.split([C, 2 * C], dim=0)
            if last_blk.attn.qkv.bias is not None
            else (None, None)
        )
        q_qry = F.linear(n1_qry[:, -num_query:], w_q, b_q).reshape(B, num_query, H, D).transpose(1, 2)
        kv_all = F.linear(n1_qry, w_kv, b_kv).reshape(B, N, 2, H, D).permute(2, 0, 3, 1, 4)
        k_new, v_new = kv_all.unbind(0)
        q_qry = last_blk.attn.q_norm(q_qry)
        k_new = last_blk.attn.k_norm(k_new)

        k_all = torch.cat([k_snap[:, :, :start_pos], k_new], dim=2)
        v_all = torch.cat([v_snap[:, :, :start_pos], v_new], dim=2)
        step_mask_qry = attn_mask[start_pos + num_new_ctx : end_pos, :end_pos] if attn_mask is not None else None
        attn_qry = last_blk.attn.attn_fn(
            q_qry,
            k_all,
            v_all,
            attn_mask=step_mask_qry,
            dropout_p=0.0,
            num_new_ctx=0,
            num_query_tokens=num_query,
        )
        attn_qry = last_blk.attn.proj_drop(last_blk.attn.proj(attn_qry.transpose(1, 2).reshape(B, num_query, C)))
        r1_qry = x_in[:, -num_query:] + last_blk.drop_path1(last_blk.ls1(attn_qry))
        out_qry = r1_qry + last_blk.drop_path2(last_blk.ls2(last_blk.mlp(last_blk.norm2(r1_qry))))
        logits_qry = model.head(model.norm(out_qry))

    stages = [
        _diff("1_attn_out_qry", attn_full[:, -num_query:], attn_qry),
        _diff("2_resid1_qry", r1_full[:, -num_query:], r1_qry),
        _diff("3_block_out_qry", out_full[:, -num_query:], out_qry),
        _diff("4_head_logits", logits_full, logits_qry),
    ]
    for s in stages:
        print(f"  {s['stage']:<18} | max_err={s['max_abs_err']:.2e} | cos={s['cosine_sim']:.6f}")

    warmup = _effective_iters(10, args.quick)
    iters = _effective_iters(300, args.quick)

    # Warm up under the same autocast as the timed loop (bf16 inputs, fp32 weights).
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for _ in range(warmup):
            _ = last_blk.forward_inference(x_in, input_pos, attn_mask, num_new_ctx, num_query)
    sync_device(device)

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for _ in range(iters):
            _ = last_blk.forward_inference(x_in, input_pos, attn_mask, num_new_ctx, num_query)
    sync_device(device)
    full_ms = (time.perf_counter() - t0) * 1000.0 / (bsz * iters)

    def _run_qonly():
        n1 = last_blk.norm1(x_in)
        qq = F.linear(n1[:, -num_query:], w_q, b_q).reshape(B, num_query, H, D).transpose(1, 2)
        kn, vn = F.linear(n1, w_kv, b_kv).reshape(B, N, 2, H, D).permute(2, 0, 3, 1, 4).unbind(0)
        qq, kn = last_blk.attn.q_norm(qq), last_blk.attn.k_norm(kn)
        ka = torch.cat([k_snap[:, :, :start_pos], kn], dim=2)
        va = torch.cat([v_snap[:, :, :start_pos], vn], dim=2)
        ao = last_blk.attn.attn_fn(
            qq, ka, va, attn_mask=step_mask_qry, dropout_p=0.0, num_new_ctx=0, num_query_tokens=num_query
        )
        ao = last_blk.attn.proj(ao.transpose(1, 2).reshape(B, num_query, C))
        r1 = x_in[:, -num_query:] + last_blk.ls1(ao)
        return r1 + last_blk.ls2(last_blk.mlp(last_blk.norm2(r1)))

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for _ in range(warmup):
            _ = _run_qonly()
    sync_device(device)

    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for _ in range(iters):
            _ = _run_qonly()
    sync_device(device)
    qonly_ms = (time.perf_counter() - t0) * 1000.0 / (bsz * iters)

    model.disable_kv_cache()
    print(f"  Final layer (B={bsz}): Full={full_ms:.4f} ms/img | QueryOnly={qonly_ms:.4f} ms/img")
    return {"replay_stages": stages, "full_ms_per_img": full_ms, "query_only_ms_per_img": qonly_ms}


# ==============================================================================
# First block: Matched First-Layer CFG Shared Projection Comparison
# ==============================================================================

@torch.no_grad()
def run_first_block(runner, args, device):
    print("\n=== First block: First-Layer CFG Shared Projection (Matched Baseline & Blocks) ===")
    # Earlier studies leave the last-timed kernel on every block; this study measures the baseline.
    runner._configure_blocks("baseline", "indexed")
    model = runner.model
    blk0 = model.blocks[0]
    bsz = 16
    steps = args.generation_steps
    num_timed_blocks = _effective_iters(5, args.quick)
    iters_per_block = _effective_iters(10, args.quick)
    group_sizes, _ = runner._get_schedule(steps)
    use_bf16 = (runner.dtype == torch.bfloat16)

    seq_inputs = []
    for s_idx, g in enumerate(group_sizes):
        n_ctx = 1 if s_idx == 0 else group_sizes[s_idx - 1]
        n_tok = n_ctx + g
        shared = torch.randn((bsz, n_tok, model.head.in_features), device=device, dtype=runner.dtype)
        x_cfg = torch.cat([shared, shared.clone()], dim=0)
        if s_idx == 0:
            x_cfg[:, 0] = torch.randn((2 * bsz, model.head.in_features), device=device, dtype=runner.dtype)
        seq_inputs.append((s_idx, x_cfg))

    def run_baseline_pass():
        outs = []
        for _, x_cfg in seq_inputs:
            h = blk0.norm1(x_cfg)
            qkv = blk0.attn.qkv(h)
            outs.append(qkv)
        return outs

    def run_runtime_slice_pass():
        outs = []
        for s_idx, x_cfg in seq_inputs:
            h = blk0.norm1(x_cfg)
            start = 1 if s_idx == 0 else 0
            assert torch.equal(h[:bsz, start:], h[bsz:, start:])
            shared_qkv = blk0.attn.qkv(h[:bsz, start:])
            dup = torch.cat([shared_qkv, shared_qkv], dim=0)
            if s_idx == 0:
                dup = torch.cat([blk0.attn.qkv(h[:, :1]), dup], dim=1)
            outs.append(dup)
        return outs

    def build_lookup_tables():
        tables = []
        for s_idx, x_cfg in seq_inputs:
            two_b, n_tok, _ = x_cfg.shape
            branch_ids = torch.arange(two_b, device=device)[:, None].expand(two_b, n_tok)
            pos_ids = torch.arange(n_tok, device=device)[None, :].expand(two_b, n_tok)
            eff_branch = torch.where((s_idx == 0) & (pos_ids == 0), branch_ids, branch_ids % bsz)
            keys = eff_branch * n_tok + pos_ids
            _, inv = torch.unique(keys.reshape(-1), sorted=True, return_inverse=True)
            perm = torch.arange(inv.numel(), device=device)
            first_idx = torch.full((int(inv.max().item()) + 1,), inv.numel(), device=device, dtype=torch.long)
            first_idx.scatter_reduce_(0, inv, perm, reduce="amin", include_self=True)
            tables.append((first_idx, inv, two_b, n_tok))
        return tables

    def run_lookup_pass(tables):
        outs = []
        for (_, x_cfg), (first_idx, inv, two_b, n_tok) in zip(seq_inputs, tables):
            h_flat = blk0.norm1(x_cfg).reshape(two_b * n_tok, -1)
            qkv_u = blk0.attn.qkv(h_flat[first_idx])
            outs.append(qkv_u[inv].reshape(two_b, n_tok, -1))
        return outs

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        ref_outs = run_baseline_pass()
        rt_outs = run_runtime_slice_pass()
        tbl = build_lookup_tables()
        lk_outs = run_lookup_pass(tbl)

    rt_max_diff = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(ref_outs, rt_outs))
    lk_max_diff = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(ref_outs, lk_outs))

    def time_blocks(fn):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for _ in range(3):
                _ = fn()
        sync_device(device)
        block_medians = []
        for _ in range(num_timed_blocks):
            step_times = []
            for _ in range(iters_per_block):
                t0 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _ = fn()
                sync_device(device)
                step_times.append((time.perf_counter() - t0) * 1000.0)
            block_medians.append(float(np.median(step_times)))
        return float(np.median(block_medians))

    t0 = time.perf_counter()
    tables = build_lookup_tables()
    sync_device(device)
    prep_ms = (time.perf_counter() - t0) * 1000.0

    base_ms = time_blocks(run_baseline_pass)
    rt_ms = time_blocks(run_runtime_slice_pass)
    lk_loop_ms = time_blocks(lambda: run_lookup_pass(tables))

    res = {
        "batch_size": bsz,
        "steps": steps,
        "timed_blocks": num_timed_blocks,
        "baseline_unshared_ms": base_ms,
        "runtime_slice_ms": rt_ms,
        "runtime_slice_max_diff": rt_max_diff,
        "lookup_prep_ms": prep_ms,
        "lookup_loop_ms": lk_loop_ms,
        "lookup_total_ms": prep_ms + lk_loop_ms,
        "lookup_max_diff": lk_max_diff,
    }
    print(
        f"  Baseline={base_ms:.3f} ms | RuntimeSlice={rt_ms:.3f} ms (diff={rt_max_diff:.2e}) | "
        f"LookupLoop={lk_loop_ms:.3f} ms + Prep={prep_ms:.3f} ms (diff={lk_max_diff:.2e})"
    )
    return res


# ==============================================================================
# Consolidated summary and entry point
# ==============================================================================

def print_and_build_final_summaries(summary: dict) -> dict:
    """Builds and prints concise takeaways for the backend, last-block and first-block studies at the end of the run."""
    studies = summary.get("studies", {})
    digest = {}

    print("\n" + "=" * 72)
    print("CONSOLIDATED SUMMARY (backend, last block, first block)")
    print("=" * 72)

    if "backend-replay" in studies:
        t5 = studies["backend-replay"]
        p5a = t5["part_5a_library"]
        p5b = t5["part_5b_replay"]
        failed_cases = [r for r in p5b if not r["passed"]]
        worst_err = max((r["worst_max_abs_err"] for r in p5b), default=0.0)
        min_cos = min((r["worst_cosine_sim"] for r in p5b), default=1.0)

        cg_speedup = (
            p5a["eager_ms"] / p5a["cudagraph_ms"]
            if p5a.get("cudagraph_ms") and p5a["cudagraph_ms"] > 0
            else None
        )
        digest["backend-replay"] = {
            "sdpa_backend": p5a["detected_sdpa_backend"],
            "eager_ms": p5a["eager_ms"],
            "compile_ms": p5a["compile_ms"],
            "cudagraph_ms": p5a["cudagraph_ms"],
            "cudagraph_speedup_vs_eager": cg_speedup,
            "passing_kernels": t5["passing_kernels"],
            "replay_all_passed": len(failed_cases) == 0,
            "replay_worst_max_abs_err": worst_err,
            "replay_min_cosine_sim": min_cos,
        }
        cg_str = f"{p5a['cudagraph_ms']:.4f} ms ({cg_speedup:.2f}x)" if cg_speedup else p5a["cudagraph_status"]
        comp_str = f"{p5a['compile_ms']:.4f} ms" if p5a.get("compile_ms") else p5a["compile_status"]
        print(
            f"[Backend] Backend={p5a['detected_sdpa_backend']} | "
            f"Eager={p5a['eager_ms']:.4f} ms | Compile={comp_str} | CUDAGraph={cg_str}"
        )
        print(
            f"[Unseen-input replay] Replay={'ALL PASS' if not failed_cases else f'{len(failed_cases)} FAILED'} | "
            f"Passing={t5['passing_kernels']} | worst_err={worst_err:.2e} | min_cos={min_cos:.6f}"
        )

    if "last-block" in studies:
        t6 = studies["last-block"]
        stages = t6["replay_stages"]
        logits_stage = next((s for s in stages if s["stage"] == "4_head_logits"), stages[-1])
        first_div = next(
            (s for s in stages if s["max_abs_err"] > 2e-2 or s["cosine_sim"] < 0.999),
            None,
        )
        speedup_6 = t6["full_ms_per_img"] / max(t6["query_only_ms_per_img"], 1e-9)
        digest["last-block"] = {
            "first_diverging_stage": first_div["stage"] if first_div else "none (all within tolerance)",
            "head_logits_max_abs_err": logits_stage["max_abs_err"],
            "head_logits_cosine_sim": logits_stage["cosine_sim"],
            "full_ms_per_img": t6["full_ms_per_img"],
            "query_only_ms_per_img": t6["query_only_ms_per_img"],
            "speedup": speedup_6,
        }
        print(
            f"[Last block]  Final-Layer Query-Only | FirstDivergence={digest['last-block']['first_diverging_stage']} | "
            f"LogitsErr={logits_stage['max_abs_err']:.2e} (cos={logits_stage['cosine_sim']:.6f}) | "
            f"Full={t6['full_ms_per_img']:.4f} vs QueryOnly={t6['query_only_ms_per_img']:.4f} ms/img ({speedup_6:.2f}x)"
        )

    if "first-block" in studies:
        t7 = studies["first-block"]
        rt_speedup = t7["baseline_unshared_ms"] / max(t7["runtime_slice_ms"], 1e-9)
        lk_loop_speedup = t7["baseline_unshared_ms"] / max(t7["lookup_loop_ms"], 1e-9)
        lk_total_speedup = t7["baseline_unshared_ms"] / max(t7["lookup_total_ms"], 1e-9)
        digest["first-block"] = {
            "baseline_unshared_ms": t7["baseline_unshared_ms"],
            "runtime_slice_ms": t7["runtime_slice_ms"],
            "runtime_slice_speedup": rt_speedup,
            "runtime_slice_max_diff": t7["runtime_slice_max_diff"],
            "lookup_prep_ms": t7["lookup_prep_ms"],
            "lookup_loop_ms": t7["lookup_loop_ms"],
            "lookup_total_ms": t7["lookup_total_ms"],
            "lookup_loop_speedup": lk_loop_speedup,
            "lookup_total_speedup_with_prep": lk_total_speedup,
            "lookup_max_diff": t7["lookup_max_diff"],
        }
        print(
            f"[First block]  First-Layer CFG (B={t7['batch_size']}, blocks={t7['timed_blocks']}) | "
            f"Baseline={t7['baseline_unshared_ms']:.3f} ms | "
            f"RuntimeSlice={t7['runtime_slice_ms']:.3f} ms ({rt_speedup:.2f}x, diff={t7['runtime_slice_max_diff']:.2e}) | "
            f"Lookup={t7['lookup_loop_ms']:.3f}+{t7['lookup_prep_ms']:.3f} ms ({lk_total_speedup:.2f}x total, diff={t7['lookup_max_diff']:.2e})"
        )

    print("=" * 72)
    return digest


STUDIES = ("profile", "cache-layouts", "kernel-matrix", "fid-uncertainty", "backend-replay",
           "last-block", "first-block", "fixed-token-replay")


def parse_args(argv=None):
    p = argparse.ArgumentParser("mind-the-cache model-studies", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="cap iteration counts above 10 at 10")
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=list(STUDIES))
    p.add_argument("--output_dir", type=str, default="./model_studies")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", help="use bfloat16 autocast")
    p.add_argument("--generation_steps", type=int, default=20)
    p.add_argument("--fid_feat_a", type=str, default=None, help=".npz with baseline Inception features")
    p.add_argument("--fid_feat_b", type=str, default=None, help=".npz with candidate Inception features")
    p.add_argument("--fid_stats_file", type=str, default=None, help="Reference ADM FID stats .npz")
    p.add_argument("--fid_bootstrap_samples", type=int, default=1000)

    p.add_argument("--model", type=str, default="lpd_l")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--vqgan_stride", type=int, default=16)
    p.add_argument("--vqgan_vocab_size", type=int, default=16384)
    p.add_argument("--vqgan_path", type=str, default=prepared("tokenizer"))
    p.add_argument("--pretrained_ckpt", type=str, default=prepared("checkpoint"))
    p.add_argument("--class_num", type=int, default=1000)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--cfg_schedule", type=str, default="linear")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--random_weights", action="store_true",
                   help="time randomly initialized models when the checkpoints are unavailable")
    p.add_argument("--trust_checkpoints", action="store_true",
                   help="allow a full unpickle of the checkpoints; use only for files with verified digests")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.bf16 and (device.type == "cuda" or torch.cpu.is_bf16_supported()):
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    selected = set(args.studies)
    print(f"Device: {device} | Dtype: {dtype} | Quick: {args.quick} | Studies: {', '.join(args.studies)}")

    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "quick": args.quick,
        "studies": {},
    }
    results = summary["studies"]
    needs_runner = bool(selected - {"fid-uncertainty", "backend-replay"})
    runner = build_runner(args, device, dtype) if needs_runner else None

    # The backend study decides which readers pass replay; without it, use the readers that
    # passed in the published run.
    passing_kernels = ["baseline", "split_cq_qq_unified_fixed", "split_cq_qq_unified", "split_cq_qq_triton"]
    if "backend-replay" in selected:
        results["backend-replay"] = run_backend_replay(args, device, dtype)
        passing_kernels = results["backend-replay"]["passing_kernels"]
    if "profile" in selected:
        results["profile"] = run_profile(runner, args, device)
    if "cache-layouts" in selected:
        results["cache-layouts"] = run_cache_layouts(runner, args, device)
    if "kernel-matrix" in selected:
        results["kernel-matrix"] = run_kernel_matrix(runner, passing_kernels, args, device)
    if "fid-uncertainty" in selected:
        results["fid-uncertainty"] = run_fid_uncertainty(args)
    if "last-block" in selected:
        results["last-block"] = run_last_block(runner, args, device)
    if "first-block" in selected:
        results["first-block"] = run_first_block(runner, args, device)
    if "fixed-token-replay" in selected:
        results["fixed-token-replay"] = run_fixed_token_replay(runner, args, device)

    summary["consolidated_summary"] = print_and_build_final_summaries(summary)
    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved consolidated results to: {json_path}")
