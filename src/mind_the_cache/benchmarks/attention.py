"""Profile attention implementations inside full LPD generation, with optional FID.

For each implementation this runs warmup batches (timing the first, which includes
compilation and Triton autotuning), optional unprofiled request timings, a profiled pass
that attributes CUDA time to LPD and VQGAN ranges, and optionally FID on a fixed number
of images. Results go to ``--output_dir`` as text reports, JSON and, if requested, traces.
Runs in one process or under ``torchrun``.
"""
import argparse
from collections import defaultdict
import contextlib
import functools
import gc
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile


class CudaEventTimer:
    """Asynchronous GPU stream timer using torch.cuda.Event(enable_timing=True).
    Works reliably on WSL2/Windows GPUs where CUPTI kernel tracing is blocked.
    """

    def __init__(self):
        self.enabled = False
        self.only = None  # optional set of scope names to time; None times every LPD::/VQGAN:: scope
        self._pairs = []

    def reset(self):
        self._pairs.clear()

    def add_pair(self, name, start_evt, end_evt):
        self._pairs.append((name, start_evt, end_evt))

    def summarize(self):
        """Must be called after torch.cuda.synchronize(). Returns {name: (count, total_ms)}."""
        totals_ms = defaultdict(float)
        counts = defaultdict(int)
        for name, start_evt, end_evt in self._pairs:
            totals_ms[name] += float(start_evt.elapsed_time(end_evt))
            counts[name] += 1
        return {name: (counts[name], totals_ms[name]) for name in totals_ms}


_CUDA_TIMER = CudaEventTimer()
_ORIG_RECORD_FUNCTION = torch.profiler.record_function
_ORIG_SDPA = F.scaled_dot_product_attention


class _CudaTimedRecordFunction:
    """Drop-in replacement for torch.profiler.record_function that also records
    non-blocking CUDA stream events for LPD:: and VQGAN:: scopes.
    """

    def __init__(self, name, input_values=None):
        self.name = name
        self._rf = (
            _ORIG_RECORD_FUNCTION(name, input_values)
            if input_values is not None
            else _ORIG_RECORD_FUNCTION(name)
        )
        self._start_evt = None
        self._end_evt = None

    def __enter__(self):
        self._rf.__enter__()
        if (
            _CUDA_TIMER.enabled
            and torch.cuda.is_available()
            and (self.name.startswith("LPD::") or self.name.startswith("VQGAN::"))
            and (_CUDA_TIMER.only is None or self.name in _CUDA_TIMER.only)
        ):
            self._start_evt = torch.cuda.Event(enable_timing=True)
            self._end_evt = torch.cuda.Event(enable_timing=True)
            self._start_evt.record()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._end_evt is not None:
            self._end_evt.record()
            _CUDA_TIMER.add_pair(self.name, self._start_evt, self._end_evt)
        return self._rf.__exit__(exc_type, exc_val, exc_tb)


@functools.wraps(_ORIG_SDPA)
def _profiled_sdpa(*args, **kwargs):
    with _CudaTimedRecordFunction("LPD::Attention_SDPA_Core"):
        return _ORIG_SDPA(*args, **kwargs)


@contextlib.contextmanager
def instrumented():
    """Route LPD profiler ranges and SDPA calls through CUDA-event timers while active.

    The model modules import ``record_function`` by name, so their references are swapped
    too. Everything is restored on exit.
    """
    import mind_the_cache.attention.registry as registry_module
    import mind_the_cache.model.block as block_module

    saved = [(torch.profiler, "record_function"), (F, "scaled_dot_product_attention"),
             (block_module, "record_function"), (registry_module, "record_function")]
    originals = [getattr(owner, name) for owner, name in saved]
    replacements = [_CudaTimedRecordFunction, _profiled_sdpa, _CudaTimedRecordFunction, _CudaTimedRecordFunction]
    for (owner, name), value in zip(saved, replacements):
        setattr(owner, name, value)
    try:
        yield _CUDA_TIMER
    finally:
        for (owner, name), value in zip(saved, originals):
            setattr(owner, name, value)


@contextlib.contextmanager
def _timed_requests(model, vqgan, out_s):
    """Append one wall-clock duration (seconds) per request to out_s: from the start of
    model.sample_tokens to the end of the following vqgan.decode_code, synchronized on both
    sides. Excludes evaluate()'s order loading, PNG writes and trailing sleep."""
    decode_name = "decode_code" if hasattr(vqgan, "decode_code") else "decode"
    start = []
    patched = []

    def patch(obj, name, wrapper):
        had = name in vars(obj)
        orig_attr = vars(obj).get(name)
        setattr(obj, name, wrapper(getattr(obj, name)))
        patched.append((obj, name, had, orig_attr))

    def wrap_sample(fn):
        @functools.wraps(fn)
        def w(*a, **k):
            torch.cuda.synchronize()
            start.append(time.perf_counter())
            return fn(*a, **k)
        return w

    def wrap_decode(fn):
        @functools.wraps(fn)
        def w(*a, **k):
            out = fn(*a, **k)
            torch.cuda.synchronize()
            if start:
                out_s.append(time.perf_counter() - start.pop())
            return out
        return w

    patch(model, "sample_tokens", wrap_sample)
    patch(vqgan, decode_name, wrap_decode)
    try:
        yield out_s
    finally:
        for obj, name, had, orig_attr in reversed(patched):
            if had:
                setattr(obj, name, orig_attr)
            else:
                delattr(obj, name)

from mind_the_cache.evaluation import (
    evaluate, get_args_parser, get_rank, get_world_size, init_distributed_mode, interpolate_pos_embed,
)
from mind_the_cache.model import load_state, lpd
from mind_the_cache.model.vqgan import VQModel


def get_benchmark_args(argv=None):
    base_parser = get_args_parser()
    parser = argparse.ArgumentParser(
        "LPD CUDA Profiler & Attention Benchmark (with FID & Autotune Cost)",
        parents=[base_parser],
        add_help=True,
    )
    if not any("--attn_impl" in action.option_strings for action in parser._actions):
        parser.add_argument(
            "--attn_impl",
            type=str,
            default="baseline",
            help="Single attention implementation to benchmark",
        )
    parser.add_argument(
        "--compare_attn_impls",
        nargs="+",
        default=None,
        help="List of attention implementations to benchmark side-by-side (e.g. baseline split_cq_qq_unified_fixed split_cq_qq_unified)",
    )
    parser.add_argument(
        "--warmup_batches",
        type=int,
        default=2,
        help="Number of warmup batches before profiling starts (batch 0 measures cold JIT/autotune cost)",
    )
    parser.add_argument(
        "--profile_batches",
        type=int,
        default=3,
        help="Number of batches to actively profile",
    )
    parser.add_argument(
        "--timed_batches",
        type=int,
        default=0,
        help="If >0, after warmup time this many batches (plus evaluate()'s extra one) without the "
             "profiler: full-image ms per request with no hooks, then attention-module ms with only "
             "attention CUDA events. Writes timed_metrics.json. 0 (default) skips it.",
    )
    parser.add_argument(
        "--skip_profile",
        action="store_true",
        help="Skip the profiled phase (and FID); with --timed_batches, only timed_metrics.json is written. "
             "Keeps torch.profiler out of the process so timed passes do not depend on kernel order.",
    )
    parser.add_argument(
        "--top_k_ops",
        type=int,
        default=25,
        help="Number of top ATen ops and CUDA kernels to print per variant (when CUPTI is active)",
    )
    parser.add_argument(
        "--no_chrome_trace",
        action="store_true",
        help="Disable exporting Perfetto/Chrome trace (.json.gz)",
    )

    # FID evaluation parameters
    parser.add_argument(
        "--eval_fid",
        action="store_true",
        help="Run FID evaluation (outside profiler) to verify generation correctness",
    )
    parser.add_argument(
        "--fid_num_images",
        type=int,
        default=5000,
        help="Number of images to generate for FID (e.g., 5000 for fast check, 50000 for full ImageNet FID)",
    )
    parser.add_argument(
        "--fid_batch_size",
        type=int,
        default=None,
        help="Batch size for FID generation (defaults to --eval_bsz if unset)",
    )
    parser.add_argument(
        "--fid_stats_file",
        type=str,
        default=None,
        help="Path to reference .npz FID stats (auto-detects fid_stats/adm_in{img_size}_stats.npz if present)",
    )
    parser.add_argument(
        "--fid_ref_dir",
        type=str,
        default=None,
        help="Optional directory of reference images for FID if not using --fid_stats_file",
    )
    parser.add_argument(
        "--keep_fid_images",
        action="store_true",
        help="Keep generated FID image folders on disk after computing FID",
    )
    parser.add_argument(
        "--trust_checkpoints",
        action="store_true",
        help="Allow a full unpickle of the checkpoints; use only for files with verified digests",
    )
    return parser.parse_args(argv)


def configure_eval_counts(args, target_images, orig_class_num):
    if target_images <= orig_class_num:
        args.num_images = target_images
        args.class_num = target_images
    else:
        args.class_num = orig_class_num
        args.num_images = (
            (target_images + orig_class_num - 1) // orig_class_num
        ) * orig_class_num


@contextlib.contextmanager
def suppress_internal_fidelity():
    try:
        import torch_fidelity
    except ImportError:
        yield
        return

    orig_calc = torch_fidelity.calculate_metrics
    torch_fidelity.calculate_metrics = lambda *args, **kwargs: {
        "frechet_inception_distance": float("nan"),
        "inception_score_mean": float("nan"),
    }
    try:
        yield
    finally:
        torch_fidelity.calculate_metrics = orig_calc


def resolve_fid_stats_file(args):
    if args.fid_stats_file:
        if not os.path.exists(args.fid_stats_file):
            raise FileNotFoundError(f"--fid_stats_file not found: {args.fid_stats_file}")
        return args.fid_stats_file

    default_candidate = os.path.join("fid_stats", f"adm_in{args.img_size}_stats.npz")
    if os.path.exists(default_candidate):
        return default_candidate
    return None


def _count_images(folder):
    count = 0
    for _, _, files in os.walk(folder):
        for fname in files:
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                count += 1
    return count


def compute_fid_metrics(gen_dir, stats_file=None, ref_dir=None):
    try:
        import torch_fidelity
    except ImportError as exc:
        raise ImportError(
            "torch-fidelity is required for --eval_fid. Install it with: pip install torch-fidelity"
        ) from exc

    if _count_images(gen_dir) == 0:
        raise RuntimeError(f"No generated images found anywhere under '{gen_dir}'.")

    if stats_file is not None:
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=gen_dir,
            input2=None,
            fid_statistics_file=stats_file,
            cuda=True,
            isc=True,
            fid=True,
            kid=False,
            samples_find_deep=True,
            verbose=False,
        )
        return (
            float(metrics_dict["frechet_inception_distance"]),
            float(metrics_dict.get("inception_score_mean", float("nan"))),
            f"stats:{os.path.basename(stats_file)}",
        )

    if ref_dir is not None:
        if _count_images(ref_dir) == 0:
            raise RuntimeError(f"No reference images found anywhere under '{ref_dir}'.")
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=gen_dir,
            input2=ref_dir,
            cuda=True,
            isc=True,
            fid=True,
            kid=False,
            samples_find_deep=True,
            verbose=False,
        )
        return (
            float(metrics_dict["frechet_inception_distance"]),
            float(metrics_dict.get("inception_score_mean", float("nan"))),
            "vs_baseline_imgs",
        )

    return None, None, None


def attach_module_profiler_hooks(model, vqgan):
    handles = []
    active_contexts = {}
    patched_methods = []

    def wrap_method(obj, method_name, label):
        orig_fn = getattr(obj, method_name, None)
        if orig_fn is None:
            return

        @functools.wraps(orig_fn)
        def wrapped(*args, **kwargs):
            with _CudaTimedRecordFunction(label):
                return orig_fn(*args, **kwargs)

        had_instance_attr = method_name in vars(obj)
        setattr(obj, method_name, wrapped)
        patched_methods.append((obj, method_name, orig_fn, had_instance_attr))

    def register_label(module, label):
        def pre_hook(mod, inputs):
            ctx = _CudaTimedRecordFunction(label)
            ctx.__enter__()
            active_contexts[(id(mod), label)] = ctx

        def post_hook(mod, inputs, output):
            ctx = active_contexts.pop((id(mod), label), None)
            if ctx is not None:
                ctx.__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(pre_hook))
        handles.append(module.register_forward_hook(post_hook))

        if hasattr(module, "forward_inference"):
            wrap_method(module, "forward_inference", label)

    for name, module in model.named_modules():
        if not name:
            continue
        cls_name = module.__class__.__name__.lower()
        leaf_name = name.split(".")[-1].lower()

        if isinstance(module, (torch.nn.Linear, torch.nn.Dropout, torch.nn.Identity)):
            continue

        if (
            "attention" in cls_name
            or cls_name == "attn"
            or leaf_name in ("attn", "attention", "self_attn", "cross_attn")
        ):
            register_label(module, "LPD::Attention (Full Module)")
        elif cls_name in ("mlp", "ffn", "feedforward", "swiglu") or leaf_name in (
            "mlp",
            "ffn",
            "feed_forward",
        ):
            register_label(module, "LPD::MLP (FFN)")
        elif "norm" in cls_name:
            register_label(module, "LPD::Norm")
        elif cls_name in ("block", "transformerblock", "lpdblock", "ditblock") or (
            leaf_name.isdigit() and "blocks" in name.split(".")
        ):
            register_label(module, "LPD::TransformerBlock")

    if hasattr(vqgan, "decode_code"):
        wrap_method(vqgan, "decode_code", "VQGAN::Decode")
    elif hasattr(vqgan, "decode"):
        wrap_method(vqgan, "decode", "VQGAN::Decode")

    def cleanup():
        for h in handles:
            h.remove()
        for obj, method_name, orig_fn, had_instance_attr in reversed(patched_methods):
            # Restoring a bound method as an instance attribute (obj.f = obj.f) makes a
            # module <-> method cycle that keeps the whole model on the GPU until gc runs,
            # inflating the next implementation's peak memory. Drop the override instead.
            if had_instance_attr:
                setattr(obj, method_name, orig_fn)
            else:
                delattr(obj, method_name)
        patched_methods.clear()
        for ctx in list(active_contexts.values()):
            ctx.__exit__(None, None, None)
        active_contexts.clear()

    return cleanup


def _dev_time_us(evt):
    val = getattr(evt, "device_time_total", None)
    return float(val if val is not None else getattr(evt, "cuda_time_total", 0.0))


def _self_dev_time_us(evt):
    val = getattr(evt, "self_device_time_total", None)
    return float(val if val is not None else getattr(evt, "self_cuda_time_total", 0.0))


def extract_metrics_and_report(
    prof,
    cuda_event_stats,
    total_gpu_event_ms,
    args,
    attn_impl,
    wall_time_s,
    peak_mem_mb,
    world_size,
    warmup_batch0_ms=0.0,
    fid_score=None,
    is_score=None,
    fid_mode=None,
    fid_n_imgs=None,
):
    events = prof.key_averages()
    cpu_events = [e for e in events if e.device_type == DeviceType.CPU]
    cuda_events = [e for e in events if e.device_type == DeviceType.CUDA]

    cupti_cuda_us = sum(_self_dev_time_us(e) for e in cuda_events)
    cupti_available = cupti_cuda_us > 0

    total_gpu_ms = total_gpu_event_ms if total_gpu_event_ms > 0 else (cupti_cuda_us / 1000.0)

    total_images = args.num_images
    actual_batches = max(total_images // max(args.eval_bsz * world_size, 1), 1)
    ms_per_batch = (wall_time_s * 1000.0) / actual_batches
    ms_per_image = (wall_time_s * 1000.0) / max(total_images, 1)
    imgs_per_sec = total_images / max(wall_time_s, 1e-9)

    autotune_overhead_ms = (
        max(warmup_batch0_ms - ms_per_batch, 0.0) if warmup_batch0_ms > 0 else 0.0
    )

    cpu_event_map = {e.key: e for e in cpu_events}

    def get_stage_stats(key):
        if key in cuda_event_stats:
            cnt, gpu_ms = cuda_event_stats[key]
            cpu_evt = cpu_event_map.get(key)
            cpu_ms = (cpu_evt.cpu_time_total / 1000.0) if cpu_evt is not None else 0.0
            return cnt, gpu_ms, cpu_ms
        cpu_evt = cpu_event_map.get(key)
        if cpu_evt is not None:
            return (
                cpu_evt.count,
                _dev_time_us(cpu_evt) / 1000.0,
                cpu_evt.cpu_time_total / 1000.0,
            )
        return 0, 0.0, 0.0

    _, full_attn_ms, _ = get_stage_stats("LPD::Attention (Full Module)")
    _, sdpa_core_ms, _ = get_stage_stats("LPD::Attention_SDPA_Core")

    metrics = {
        "attn_impl": attn_impl,
        "ms_per_batch": ms_per_batch,
        "ms_per_image": ms_per_image,
        "imgs_per_sec": imgs_per_sec,
        "total_cuda_ms": total_gpu_ms,
        "full_attn_ms": full_attn_ms,
        "attn_pct": (100.0 * full_attn_ms / total_gpu_ms) if total_gpu_ms > 0 else 0.0,
        "sdpa_core_ms": sdpa_core_ms,
        "peak_mem_mb": peak_mem_mb,
        "warmup_b0_ms": warmup_batch0_ms,
        "autotune_overhead_ms": autotune_overhead_ms,
        "fid": fid_score,
        "is": is_score,
        "fid_mode": fid_mode,
    }

    lines = []
    sep = "=" * 118
    subsep = "-" * 118

    lines.append(sep)
    lines.append(f"LPD CUDA PROFILING SUMMARY | attn_impl = {attn_impl}")
    lines.append(sep)
    lines.append(f"GPU Device         : {torch.cuda.get_device_name(0)}")
    lines.append(f"PyTorch / CUDA     : {torch.__version__} / {torch.version.cuda}")
    lines.append(
        f"Model / Precision  : {args.model} | {'bf16' if args.bf16 else 'fp32'} | "
        f"img_size={args.img_size} | steps={args.generation_steps} | order={args.order}"
    )
    lines.append(
        f"Wall-Clock Latency : {ms_per_batch:.2f} ms/batch | {ms_per_image:.2f} ms/image | "
        f"{imgs_per_sec:.2f} images/sec"
    )
    if warmup_batch0_ms > 0:
        lines.append(
            f"Cold Batch-0 Time  : {warmup_batch0_ms:.2f} ms | "
            f"Est. Compile/Autotune Overhead: {autotune_overhead_ms:.2f} ms "
            f"({autotune_overhead_ms / 1000.0:.2f} s)"
        )
    lines.append(
        f"Active GPU Time    : {total_gpu_ms:.2f} ms across {actual_batches} batches "
        f"({total_gpu_ms / actual_batches:.2f} ms/batch) | Peak VRAM: {peak_mem_mb:.1f} MB"
    )
    if fid_score is not None:
        is_part = f" | IS = {is_score:.4f}" if not np.isnan(is_score) else ""
        lines.append(
            f"Quality (FID)      : FID = {fid_score:.4f}{is_part} "
            f"(N={fid_n_imgs}, ref={fid_mode})"
        )
    elif fid_mode == "baseline_ref_self":
        lines.append(
            f"Quality (FID)      : Reference baseline images generated (N={fid_n_imgs})"
        )
    lines.append("")

    ordered_stages = [
        "LPD::TransformerBlock",
        "LPD::Attention (Full Module)",
        "LPD::Attn_QKV_Proj",
        "LPD::Attn_KVCache_Update",
        "LPD::Attention_SDPA_Core",
        "LPD::Attn_Joint_SDPA",
        "LPD::Attn_Unified_Split_Triton",
        "LPD::Attn_Unified_Split_Triton_Fixed",
        "LPD::Attn_Context_Only",
        "LPD::Attn_Context_Context",
        "LPD::Attn_Context_Query",
        "LPD::Attn_Query_Query",
        "LPD::Attn_LSE_Merge",
        "LPD::Attn_Out_Proj",
        "LPD::MLP (FFN)",
        "LPD::Norm",
        "VQGAN::Decode",
    ]
    all_seen_keys = set(cuda_event_stats.keys()) | set(cpu_event_map.keys())
    for k in sorted(all_seen_keys):
        if k.startswith("LPD::Attn_") and k not in ordered_stages:
            ordered_stages.append(k)

    lines.append(sep)
    lines.append("1. MODULE & ATTENTION SUB-STAGE GPU BREAKDOWN (CUDA Stream Events - Inclusive)")
    lines.append(sep)
    lines.append(
        f"{'Module / Sub-Stage':<38} {'Calls':>8} {'GPU Time (ms)':>15} "
        f"{'Avg/Call (ms)':>15} {'% GPU Time':>12} {'CPU Time (ms)':>15}"
    )
    lines.append(subsep)
    for key in ordered_stages:
        cnt, gpu_ms, cpu_ms = get_stage_stats(key)
        if cnt > 0:
            avg_ms = gpu_ms / max(cnt, 1)
            pct = (100.0 * gpu_ms / total_gpu_ms) if total_gpu_ms > 0 else 0.0
            lines.append(
                f"{key:<38} {cnt:>8d} {gpu_ms:>15.3f} {avg_ms:>15.4f} {pct:>11.2f}% {cpu_ms:>15.3f}"
            )
    lines.append("")

    lines.append(sep)
    lines.append(f"2. TOP {args.top_k_ops} PYTORCH / ATEN OPERATORS")
    lines.append(sep)
    if cupti_available:
        aten_ops = [
            e
            for e in cpu_events
            if not e.key.startswith("LPD::")
            and not e.key.startswith("VQGAN::")
            and (_self_dev_time_us(e) > 0 or _dev_time_us(e) > 0)
        ]
        aten_ops.sort(key=_self_dev_time_us, reverse=True)
        lines.append(
            f"{'Operator':<44} {'Calls':>8} {'Self CUDA (ms)':>15} {'Total CUDA (ms)':>16} {'% Self GPU':>11}"
        )
        lines.append(subsep)
        for evt in aten_ops[: args.top_k_ops]:
            self_ms = _self_dev_time_us(evt) / 1000.0
            tot_ms = _dev_time_us(evt) / 1000.0
            pct = (100.0 * _self_dev_time_us(evt) / cupti_cuda_us) if cupti_cuda_us > 0 else 0.0
            op_name = evt.key if len(evt.key) <= 43 else evt.key[:40] + "..."
            lines.append(
                f"{op_name:<44} {evt.count:>8d} {self_ms:>15.3f} {tot_ms:>16.3f} {pct:>10.2f}%"
            )
    else:
        lines.append(
            "CUPTI hardware kernel telemetry unavailable (blocked by WSL2/Windows GPU driver permissions)."
        )
        lines.append(
            "All GPU timings above in Section 1 were measured accurately via torch.cuda.Event stream timers."
        )
    lines.append("")

    if cupti_available:
        cuda_events.sort(key=_self_dev_time_us, reverse=True)
        lines.append(sep)
        lines.append(f"3. TOP {args.top_k_ops} RAW HARDWARE CUDA KERNELS")
        lines.append(sep)
        lines.append(
            f"{'CUDA Kernel':<52} {'Calls':>8} {'CUDA (ms)':>13} {'Avg (us)':>12} {'% GPU Time':>11}"
        )
        lines.append(subsep)
        for evt in cuda_events[: args.top_k_ops]:
            tot_us = _self_dev_time_us(evt)
            tot_ms = tot_us / 1000.0
            avg_us = tot_us / max(evt.count, 1)
            pct = (100.0 * tot_us / cupti_cuda_us) if cupti_cuda_us > 0 else 0.0
            k_name = evt.key if len(evt.key) <= 51 else evt.key[:48] + "..."
            lines.append(
                f"{k_name:<52} {evt.count:>8d} {tot_ms:>13.3f} {avg_us:>12.2f} {pct:>10.2f}%"
            )
        lines.append(sep)

    return metrics, "\n".join(lines)


def build_comparison_table(all_metrics, has_fid=False):
    has_tune = any(m.get("warmup_b0_ms", 0.0) > 0 for m in all_metrics)
    width = 134 + (24 if has_tune else 0) + (22 if has_fid else 0)
    sep = "=" * width
    subsep = "-" * width
    base_ms = all_metrics[0]["ms_per_image"]
    base_attn_ms = all_metrics[0]["full_attn_ms"]
    base_tune_ms = all_metrics[0].get("autotune_overhead_ms", 0.0)
    base_fid = all_metrics[0].get("fid")

    header = (
        f"{'attn_impl':<26} {'ms/img':>9} {'img/s':>9} {'E2E Speedup':>12} "
        f"{'Attn (ms)':>11} {'Attn Speedup':>13} {'Attn %GPU':>10} {'Peak MB':>9} {'MaxImgDiff':>11}"
    )
    if has_tune:
        header += f" {'TuneCost(s)':>11} {'BreakEven':>11}"
    if has_fid:
        header += f" {'FID':>10} {'ΔFID':>10}"

    lines = [
        "",
        sep,
        f"SIDE-BY-SIDE ATTENTION IMPLEMENTATION COMPARISON (Baseline = '{all_metrics[0]['attn_impl']}')",
        sep,
        header,
        subsep,
    ]
    for m in all_metrics:
        e2e_sp = base_ms / max(m["ms_per_image"], 1e-9)
        attn_sp = (base_attn_ms / m["full_attn_ms"]) if m["full_attn_ms"] > 0 else 0.0
        diff_str = f"{m['max_img_diff']:.4f}" if m.get("max_img_diff") is not None else "ref"
        row = (
            f"{m['attn_impl']:<26} {m['ms_per_image']:>9.2f} {m['imgs_per_sec']:>9.2f} "
            f"{e2e_sp:>11.2f}x {m['full_attn_ms']:>11.2f} {attn_sp:>12.2f}x "
            f"{m['attn_pct']:>9.1f}% {m['peak_mem_mb']:>9.1f} {diff_str:>11}"
        )
        if has_tune:
            tune_ms = m.get("autotune_overhead_ms", 0.0)
            extra_tune_s = max(tune_ms - base_tune_ms, 0.0) / 1000.0
            saved_s_per_img = (base_ms - m["ms_per_image"]) / 1000.0
            if m is all_metrics[0]:
                be_str = "ref"
            elif saved_s_per_img > 0:
                be_str = f"{int(math.ceil(extra_tune_s / saved_s_per_img))} imgs"
            else:
                be_str = "never"
            row += f" {extra_tune_s:>10.2f}s {be_str:>11}"
        if has_fid:
            fid_val = m.get("fid")
            if fid_val is not None and not np.isnan(fid_val):
                fid_str = f"{fid_val:.4f}"
                if base_fid is not None and not np.isnan(base_fid):
                    dfid_str = f"{fid_val - base_fid:+.4f}" if m is not all_metrics[0] else "0.0000"
                else:
                    dfid_str = "vs_base"
            else:
                fid_str = "ref" if m.get("fid_mode") == "baseline_ref_self" else "N/A"
                dfid_str = "ref" if m.get("fid_mode") == "baseline_ref_self" else "N/A"
            row += f" {fid_str:>10} {dfid_str:>10}"
        lines.append(row)
    lines.append(sep)
    return "\n".join(lines)


def save_autotune_cost_plot(all_metrics, output_dir, eval_bsz=1):
    """Generates a cumulative cost-per-image amortization curve comparing
    fixed vs. Triton-autotuned kernels (and baseline if present).
    """
    import json

    # Save raw metrics so the plot can also be regenerated/customized offline
    metrics_json_path = os.path.join(output_dir, "cuda_benchmark_metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump({"eval_bsz": eval_bsz, "variants": all_metrics}, f, indent=2)

    # Filter to relevant variants (or all variants if fixed/autotuned pair is present)
    target_names = {"baseline", "split_cq_qq_unified_fixed", "split_cq_qq_unified"}
    selected = [m for m in all_metrics if m["attn_impl"] in target_names]
    if len(selected) < 2:
        selected = all_metrics

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed; skipping autotune cost plot generation.")
        return

    # Determine x-axis range up to 2x the break-even point (defaulting to [1, 5000])
    fixed_m = next((m for m in selected if m["attn_impl"] == "split_cq_qq_unified_fixed"), None)
    auto_m = next((m for m in selected if m["attn_impl"] == "split_cq_qq_unified"), None)

    max_n = 2000
    be_n = None
    if fixed_m is not None and auto_m is not None:
        extra_tune_ms = max(auto_m.get("autotune_overhead_ms", 0.0) - fixed_m.get("autotune_overhead_ms", 0.0), 0.0)
        saved_ms_per_img = fixed_m["ms_per_image"] - auto_m["ms_per_image"]
        if saved_ms_per_img > 0 and extra_tune_ms > 0:
            be_n = extra_tune_ms / saved_ms_per_img
            max_n = max(int(be_n * 2.5), 100)

    n_imgs = np.geomspace(1, max_n, num=300)

    style_map = {
        "baseline": {"label": "Baseline (Joint Masked SDPA)", "color": "#555555", "ls": ":"},
        "split_cq_qq_unified_fixed": {"label": "Unified Triton (Fixed Tiles)", "color": "#d95f02", "ls": "--"},
        "split_cq_qq_unified": {"label": "Unified Triton (Autotuned)", "color": "#1b9e77", "ls": "-"},
    }

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=300)
    for m in selected:
        name = m["attn_impl"]
        tune_ms = m.get("autotune_overhead_ms", 0.0)
        steady_ms = m["ms_per_image"]
        cost_per_img = (tune_ms / n_imgs) + steady_ms

        st = style_map.get(name, {"label": name, "color": None, "ls": "-"})
        ax.plot(
            n_imgs,
            cost_per_img,
            label=f"{st['label']} (steady: {steady_ms:.2f} ms, tune: {tune_ms/1000.0:.2f} s)",
            color=st["color"],
            linestyle=st["ls"],
            linewidth=2.0,
        )

    if be_n is not None and fixed_m is not None and auto_m is not None:
        be_cost = (auto_m.get("autotune_overhead_ms", 0.0) / be_n) + auto_m["ms_per_image"]
        ax.scatter([be_n], [be_cost], color="#1b9e77", zorder=5, s=45)
        ax.axvline(be_n, color="#1b9e77", linestyle=":", alpha=0.6, linewidth=1.2)
        ax.annotate(
            f"Break-even\n({int(math.ceil(be_n)):,} imgs)",
            xy=(be_n, be_cost),
            xytext=(be_n * 1.25, be_cost * 1.35),
            arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.0),
            fontsize=8.5,
            color="#1b9e77",
            fontweight="bold",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Total Generated Images ($N$, log scale)", fontsize=10)
    ax.set_ylabel("Amortized Cost per Image (ms, log scale)", fontsize=10)
    ax.set_title("Amortized Cost per Image: Fixed vs. Triton Autotuned", fontsize=11, pad=10)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    fig.tight_layout()

    png_path = os.path.join(output_dir, "autotune_cost_per_image.png")
    pdf_path = os.path.join(output_dir, "autotune_cost_per_image.pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved autotune cost plot to: {png_path} and {pdf_path}")

def load_first_generated_image(folder):
    from PIL import Image

    for root, _, files in os.walk(folder):
        for fname in sorted(files):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                arr = np.asarray(Image.open(os.path.join(root, fname)), dtype=np.float32) / 255.0
                return arr
    return None


def main(argv=None):
    args = get_benchmark_args(argv)
    with instrumented():
        run(args)


def run(args):
    orig_output_dir = args.output_dir
    orig_class_num = args.class_num
    Path(orig_output_dir).mkdir(parents=True, exist_ok=True)
    args.log_dir = orig_output_dir

    init_distributed_mode(args)
    device = torch.device(args.device)
    world_size = get_world_size()
    global_rank = get_rank()
    cudnn.benchmark = True

    impl_list = args.compare_attn_impls if args.compare_attn_impls else [args.attn_impl]
    fid_stats_file = resolve_fid_stats_file(args) if args.eval_fid else None
    fid_ref_dir = args.fid_ref_dir
    generated_baseline_fid_dir = None

    vqgan = VQModel(codebook_size=args.vqgan_vocab_size).to(device).eval()
    vqgan_ckpt = load_state(args.vqgan_path, trusted=args.trust_checkpoints)
    vqgan.load_state_dict(vqgan_ckpt["model"] if "model" in vqgan_ckpt else vqgan_ckpt)
    for param in vqgan.parameters():
        param.requires_grad = False

    ckpt_state = None
    if args.pretrained_ckpt is not None:
        checkpoint = load_state(args.pretrained_ckpt, trusted=args.trust_checkpoints)
        ckpt_state = checkpoint["model"]

    all_metrics = []
    timed_metrics = {}
    ref_image = None

    try:
        for idx, impl_name in enumerate(impl_list):
            seed = args.seed + global_rank
            torch.manual_seed(seed)
            np.random.seed(seed)

            args.attn_impl = impl_name
            model_kwargs = dict(
                img_size=args.img_size,
                vqgan_stride=args.vqgan_stride,
                label_drop_prob=args.label_drop_prob,
                class_num=orig_class_num,
                attn_dropout=args.attn_dropout,
                proj_dropout=args.proj_dropout,
                grad_checkpointing=args.grad_checkpointing,
                vqgan_vocab_size=args.vqgan_vocab_size,
            )
            try:
                model = lpd.__dict__[args.model](attn_impl=impl_name, **model_kwargs).to(device)
            except TypeError:
                if impl_name != "baseline":
                    raise RuntimeError(
                        f"models/lpd.py does not accept `attn_impl` yet. "
                        f"Wire `attn_impl` into {args.model} first."
                    )
                model = lpd.__dict__[args.model](**model_kwargs).to(device)

            if ckpt_state is not None:
                state_copy = dict(ckpt_state)
                if "pos_embed" in state_copy and model.pos_embed.shape != state_copy["pos_embed"].shape:
                    state_copy["pos_embed"] = interpolate_pos_embed(state_copy, model)
                model.load_state_dict(state_copy)

            model.eval()
            model_without_ddp = model
            if args.distributed:
                model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
                model_without_ddp = model.module

            cleanup_hooks = attach_module_profiler_hooks(model_without_ddp, vqgan)
            warmup_dir = os.path.join(orig_output_dir, f"_bench_warmup_{impl_name}")
            profile_dir = os.path.join(orig_output_dir, f"_bench_profile_{impl_name}")
            fid_dir = os.path.join(orig_output_dir, f"_bench_fid_{impl_name}")
            timed_dir = os.path.join(orig_output_dir, f"_bench_timed_{impl_name}")
            keep_this_fid_dir = args.keep_fid_images

            try:
                # 1. Warmup Phase (isolates batch-0 JIT / Triton autotuning cost)
                _CUDA_TIMER.enabled = False
                _CUDA_TIMER.reset()
                warmup_batch0_ms = 0.0

                if args.warmup_batches > 0:
                    if global_rank == 0:
                        print(
                            f"\n[{impl_name}] Running {args.warmup_batches} warmup batch(es) "
                            f"(timing batch 0 for compile/autotune overhead)..."
                        )
                    os.makedirs(warmup_dir, exist_ok=True)
                    args.output_dir = warmup_dir

                    # Batch 0: captures cold JIT compilation & Triton autotuning sweep
                    configure_eval_counts(args, args.eval_bsz * world_size * 1, orig_class_num)
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    t_w0 = time.perf_counter()
                    with suppress_internal_fidelity():
                        evaluate(
                            model_without_ddp,
                            vqgan,
                            args,
                            0,
                            batch_size=args.eval_bsz,
                            log_writer=None,
                            cfg=args.cfg,
                        )
                    torch.cuda.synchronize()
                    warmup_batch0_ms = (time.perf_counter() - t_w0) * 1000.0

                    # Remaining warmup batches (stabilizes GPU clocks & allocator caches)
                    if args.warmup_batches > 1:
                        rem_batches = args.warmup_batches - 1
                        configure_eval_counts(
                            args, args.eval_bsz * world_size * rem_batches, orig_class_num
                        )
                        with suppress_internal_fidelity():
                            evaluate(
                                model_without_ddp,
                                vqgan,
                                args,
                                0,
                                batch_size=args.eval_bsz,
                                log_writer=None,
                                cfg=args.cfg,
                            )
                        torch.cuda.synchronize()

                # 1b. Optional unprofiled timing (--timed_batches). The profiled phase's ms/img
                # divides evaluate()'s wall time (order-file load, an extra batch, PNG writes and
                # a 10 s sleep) by the image count, and the CPU profiler inflates launch-bound
                # batch-1 kernels. Here each request (sample_tokens + decode_code) is timed on
                # its own with no profiler: pass A with every timing hook removed gives the
                # full-image time, pass B with only the attention-module CUDA events gives the
                # attention time.
                if args.timed_batches > 0:
                    os.makedirs(timed_dir, exist_ok=True)
                    args.output_dir = timed_dir
                    timed_imgs = args.eval_bsz * world_size * args.timed_batches

                    cleanup_hooks()  # pass A: no hooks, no CUDA events
                    _CUDA_TIMER.enabled = False
                    request_s = []
                    with _timed_requests(model_without_ddp, vqgan, request_s):
                        configure_eval_counts(args, timed_imgs, orig_class_num)
                        with suppress_internal_fidelity():
                            evaluate(model_without_ddp, vqgan, args, 0, batch_size=args.eval_bsz,
                                     log_writer=None, cfg=args.cfg)
                        torch.cuda.synchronize()

                    cleanup_hooks = attach_module_profiler_hooks(model_without_ddp, vqgan)
                    _CUDA_TIMER.reset()  # pass B: attention-module events only
                    _CUDA_TIMER.only = {"LPD::Attention (Full Module)"}
                    _CUDA_TIMER.enabled = True
                    attn_request_s = []
                    try:
                        with _timed_requests(model_without_ddp, vqgan, attn_request_s):
                            configure_eval_counts(args, timed_imgs, orig_class_num)
                            with suppress_internal_fidelity():
                                evaluate(model_without_ddp, vqgan, args, 0, batch_size=args.eval_bsz,
                                         log_writer=None, cfg=args.cfg)
                            torch.cuda.synchronize()
                        attn_stats = _CUDA_TIMER.summarize()
                    finally:
                        _CUDA_TIMER.enabled = False
                        _CUDA_TIMER.only = None
                        _CUDA_TIMER.reset()

                    # evaluate() runs one more batch than it counts; every batch here is warm
                    # (after warmup), so all of them are used, batch for batch in both passes.
                    n_img_a = len(request_s) * args.eval_bsz
                    n_img_b = len(attn_request_s) * args.eval_bsz
                    attn_total_ms = attn_stats.get("LPD::Attention (Full Module)", (0, 0.0))[1]
                    timed_metrics[impl_name] = {
                        "eval_bsz": args.eval_bsz,
                        "requests": len(request_s),
                        "ms_per_image": 1000.0 * sum(request_s) / max(n_img_a, 1),
                        "request_ms": [round(1000.0 * t, 3) for t in request_s],
                        "attn_ms_per_image": attn_total_ms / max(n_img_b, 1),
                        "attn_pass_ms_per_image": 1000.0 * sum(attn_request_s) / max(n_img_b, 1),
                    }
                    if global_rank == 0:
                        m = timed_metrics[impl_name]
                        print(f"[{impl_name}] Unprofiled: {m['ms_per_image']:.2f} ms/img full image over "
                              f"{m['requests']} requests; attention module {m['attn_ms_per_image']:.2f} ms/img")

                if args.skip_profile:
                    # No torch.profiler session anywhere in this process, so a later kernel's timed
                    # passes are not run after an earlier kernel's profiling. The finally block
                    # below still cleans up this model.
                    continue

                # 2. Profiled Phase (CUDA stream events + low-memory CPU profiler)
                if global_rank == 0:
                    print(f"[{impl_name}] Profiling {args.profile_batches} batch(es)...")
                os.makedirs(profile_dir, exist_ok=True)
                args.output_dir = profile_dir
                configure_eval_counts(
                    args, args.eval_bsz * world_size * args.profile_batches, orig_class_num
                )

                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()

                _CUDA_TIMER.reset()
                _CUDA_TIMER.enabled = True
                total_start_evt = torch.cuda.Event(enable_timing=True)
                total_end_evt = torch.cuda.Event(enable_timing=True)

                t0 = time.perf_counter()
                with suppress_internal_fidelity(), profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                ) as prof:
                    total_start_evt.record()
                    evaluate(
                        model_without_ddp,
                        vqgan,
                        args,
                        0,
                        batch_size=args.eval_bsz,
                        log_writer=None,
                        cfg=args.cfg,
                    )
                    total_end_evt.record()
                    torch.cuda.synchronize()

                _CUDA_TIMER.enabled = False
                wall_time_s = time.perf_counter() - t0
                total_gpu_event_ms = float(total_start_evt.elapsed_time(total_end_evt))
                cuda_event_stats = _CUDA_TIMER.summarize()
                _CUDA_TIMER.reset()

                peak_mem_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                profiled_num_images = args.num_images

                cur_img = load_first_generated_image(profile_dir) if global_rank == 0 else None

                # 3. FID Evaluation Phase
                fid_score, is_score, fid_mode, fid_n_imgs = None, None, None, None
                if args.eval_fid:
                    cleanup_hooks()
                    fid_bsz = args.fid_batch_size if args.fid_batch_size is not None else args.eval_bsz
                    configure_eval_counts(args, args.fid_num_images, orig_class_num)
                    fid_n_imgs = args.num_images

                    torch.manual_seed(seed)
                    np.random.seed(seed)

                    if global_rank == 0:
                        print(
                            f"[{impl_name}] Generating {fid_n_imgs} images for FID "
                            f"(batch_size={fid_bsz})..."
                        )
                    os.makedirs(fid_dir, exist_ok=True)
                    args.output_dir = fid_dir
                    torch.cuda.empty_cache()

                    with suppress_internal_fidelity():
                        evaluate(
                            model_without_ddp,
                            vqgan,
                            args,
                            0,
                            batch_size=fid_bsz,
                            log_writer=None,
                            cfg=args.cfg,
                        )
                    torch.cuda.synchronize()
                    if args.distributed:
                        torch.distributed.barrier()

                    if global_rank == 0:
                        if fid_stats_file is not None or fid_ref_dir is not None:
                            fid_score, is_score, fid_mode = compute_fid_metrics(
                                fid_dir, stats_file=fid_stats_file, ref_dir=fid_ref_dir
                            )
                        elif len(impl_list) > 1:
                            if idx == 0:
                                fid_ref_dir = fid_dir
                                generated_baseline_fid_dir = fid_dir
                                keep_this_fid_dir = True
                                fid_mode = "baseline_ref_self"
                            else:
                                fid_score, is_score, fid_mode = compute_fid_metrics(
                                    fid_dir, ref_dir=fid_ref_dir
                                )
                        else:
                            print(
                                f"[{impl_name}] Warning: No fid_stats/adm_in{args.img_size}_stats.npz "
                                f"found and no --fid_ref_dir provided; skipping FID calculation."
                            )

                if global_rank == 0:
                    args.num_images = profiled_num_images
                    metrics, report = extract_metrics_and_report(
                        prof,
                        cuda_event_stats,
                        total_gpu_event_ms,
                        args,
                        impl_name,
                        wall_time_s,
                        peak_mem_mb,
                        world_size,
                        warmup_batch0_ms=warmup_batch0_ms,
                        fid_score=fid_score,
                        is_score=is_score,
                        fid_mode=fid_mode,
                        fid_n_imgs=fid_n_imgs,
                    )

                    if cur_img is not None:
                        if ref_image is None:
                            ref_image = cur_img
                            metrics["max_img_diff"] = None
                        else:
                            metrics["max_img_diff"] = float(np.max(np.abs(cur_img - ref_image)))

                    all_metrics.append(metrics)
                    print("\n" + report)

                    report_path = os.path.join(orig_output_dir, f"cuda_report_{impl_name}.txt")
                    with open(report_path, "w") as f:
                        f.write(report + "\n")

                    if not args.no_chrome_trace:
                        trace_path = os.path.join(orig_output_dir, f"cuda_trace_{impl_name}.json.gz")
                        prof.export_chrome_trace(trace_path)

            finally:
                _CUDA_TIMER.enabled = False
                _CUDA_TIMER.reset()
                cleanup_hooks()
                del model, model_without_ddp
                gc.collect()
                torch.cuda.empty_cache()
                if global_rank == 0:
                    shutil.rmtree(warmup_dir, ignore_errors=True)
                    shutil.rmtree(profile_dir, ignore_errors=True)
                    shutil.rmtree(timed_dir, ignore_errors=True)
                    if not keep_this_fid_dir:
                        shutil.rmtree(fid_dir, ignore_errors=True)

        if global_rank == 0 and timed_metrics:
            import json
            timed_path = os.path.join(orig_output_dir, "timed_metrics.json")
            with open(timed_path, "w") as f:
                json.dump({"order": impl_list, "skip_profile": bool(args.skip_profile),
                           "timed_batches": args.timed_batches, "kernels": timed_metrics}, f, indent=2)
            print(f"Saved unprofiled timings to: {timed_path}")

        if global_rank == 0 and len(all_metrics) > 1:
            comp_table = build_comparison_table(all_metrics, has_fid=args.eval_fid)
            print(comp_table)
            comp_path = os.path.join(orig_output_dir, "cuda_attention_comparison.txt")
            with open(comp_path, "w") as f:
                f.write(comp_table + "\n")
            print(f"\nSaved side-by-side comparison to: {comp_path}")
            save_autotune_cost_plot(all_metrics, orig_output_dir, eval_bsz=args.eval_bsz)

    finally:
        args.class_num = orig_class_num
        torch.profiler.record_function = _ORIG_RECORD_FUNCTION
        F.scaled_dot_product_attention = _ORIG_SDPA
        if (
            global_rank == 0
            and generated_baseline_fid_dir is not None
            and not args.keep_fid_images
        ):
            shutil.rmtree(generated_baseline_fid_dir, ignore_errors=True)
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
