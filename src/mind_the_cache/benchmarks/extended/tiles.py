"""Measure how the height of the marker projection affects one LPD attention layer."""

import argparse
import json
import random
from pathlib import Path
from statistics import median


def summarize(timings):
    """Compare the same two implementations within each timing block."""
    pairs = zip(timings["current"], timings["compact"], strict=True)
    savings = [100 * (1 - packed / original) for original, packed in pairs]
    return dict(paired_saving_pct=median(savings), faster_blocks=sum(x > 0 for x in savings))


def setup(batch, total, prefix):
    import torch
    from mind_the_cache.benchmarks.extended.tile_kernel import run_attention
    from mind_the_cache.model.block import Attention

    context = total - 20
    torch.manual_seed(7)
    layer = Attention(1024, 16, qkv_bias=True).cuda().eval()
    layer.enable_kv_cache(2 * batch, 257, "cuda", torch.bfloat16)
    layer.k_cache.normal_()
    layer.v_cache.normal_()
    mask = torch.zeros((prefix + total, prefix + total), device="cuda", dtype=torch.bfloat16)
    mask[prefix:prefix + context, prefix + context:] = -torch.inf
    x = torch.randn(2 * batch, total, 1024, device="cuda", dtype=torch.bfloat16)
    step_mask = mask[prefix:, :]

    def request():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            projected = layer.qkv(x[:, :context]).reshape(2 * batch, context, 3, 16, 64)
            q, k, v = projected.permute(2, 0, 3, 1, 4).unbind(0)
            layer.k_cache[:, :, prefix:prefix + context].copy_(k)
            layer.v_cache[:, :, prefix:prefix + context].copy_(v)
            result = run_attention(layer, x, prefix, context, step_mask, (q, k, v), query_only=True)
            return layer.proj(result.transpose(1, 2).reshape(x.shape))

    return layer, request


def measure(batch, total, profile=None):
    import torch

    prefix = 217 if total == 40 else 192
    layer, request = setup(batch, total, prefix)
    versions = ("current", "compact")
    resources, outputs, caches = {}, {}, {}
    for version in versions:
        layer.compact_query_projection = version == "compact"
        layer.collect_kernel_resources = True
        outputs[version] = request().float()
        resources[version] = dict(layer.last_kernel_resources)
        caches[version] = [x[:, :, prefix:prefix + total - 20].clone() for x in (layer.k_cache, layer.v_cache)]
    if not all(torch.equal(a, b) for a, b in zip(caches["current"], caches["compact"])):
        raise RuntimeError("Committed cache entries differ")
    ref, alt = outputs["current"], outputs["compact"]
    error = alt - ref
    gate = dict(relative_l2=float(error.norm() / ref.norm().clamp_min(1e-12)),
                max_abs=float(error.abs().max()), committed_context_kv_exact=True,
                output_bitwise_equal=torch.equal(ref, alt))
    if not 0 <= gate["relative_l2"] <= .005:
        raise RuntimeError(f"Output check failed at {total} rows: {gate}")

    layer.collect_kernel_resources = False
    timings = {}
    if profile:
        layer.compact_query_projection = profile == "compact"
        for _ in range(5):
            request()
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range("measure"):
            request()
            torch.cuda.synchronize()
    else:
        for version in versions:
            layer.compact_query_projection = version == "compact"
            for _ in range(12):
                request()
            timings[version] = []
        torch.cuda.synchronize()
        rng = random.Random(7)
        for _ in range(11):
            order = list(versions)
            rng.shuffle(order)
            for version in order:
                layer.compact_query_projection = version == "compact"
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(32):
                    request()
                end.record()
                end.synchronize()
                timings[version].append(start.elapsed_time(end) * 1000 / 32)
    return dict(device=torch.cuda.get_device_name(), batch=batch, total_rows=total, queries=20, prefix=prefix,
                torch=str(torch.__version__), cuda=torch.version.cuda, gate=gate, resources=resources, profile=profile,
                timed_gpu_us=timings, median_gpu_us={k: median(v) for k, v in timings.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(16, 24, 32))
    parser.add_argument("--rows", type=int, choices=(31, 32, 33, 40))
    parser.add_argument("--profile", choices=("current", "compact"), help="Trace one call per shape in Nsight Compute")
    args = parser.parse_args()
    import torch

    args.out.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for b in ([args.batch] if args.batch else (16, 24, 32)):
            for n in ([args.rows] if args.rows else (31, 32, 33, 40)):
                record = measure(b, n, args.profile)
                if not args.profile:
                    record.update(summarize(record["timed_gpu_us"]))
                dest = args.out / f"timing-b{b}-n{n}.json"
                dest.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
                if args.profile:
                    print(dest, args.profile, flush=True)
                else:
                    print(f"{dest}  paired saving {record['paired_saving_pct']:+.1f}% "
                          f"({record['faster_blocks']}/11 blocks faster)", flush=True)


if __name__ == "__main__":
    main()
