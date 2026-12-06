"""Measure layout writes and repeated attention reads on fixed CUDA stage shapes."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np
from mind_the_cache.cache.layouts import Cache, CELLS, read_attention, unpack
from mind_the_cache.cache.schedule import Step, load_groups, steps


def fit_line(read_counts, times):
    if len(read_counts) != len(times) or len(set(read_counts)) < 2:
        raise ValueError("Fit requires equal-length observations at two distinct read counts")
    if not all(np.isfinite(x) and x >= 0 for x in [*read_counts, *times]):
        raise ValueError("Read counts and measured times must be finite and nonnegative")
    slope, intercept = np.polyfit(read_counts, times, 1)
    residuals = [float(t - (intercept + slope * r)) for r, t in zip(read_counts, times)]
    error = max(map(abs, residuals))
    relative = error / max(max(times), np.finfo(float).eps)
    return dict(write_us=float(intercept), read_us=float(slope), max_residual_us=float(error),
                residuals_us=residuals, rmse_us=float(np.sqrt(np.mean(np.square(residuals)))),
                max_relative_residual=float(relative), nonlinear=relative > 0.10)


def break_even(base, alternative, maximum_reads=8, tolerance_us=1e-9):
    """Positive delta_write costs extra; positive delta_read saves per read.

    The fixed-shape linear assumption is r * delta_read > delta_write. An
    equality is a tie, not a win. This is not a decoding-sequence traffic model.
    """
    dw = alternative["write_us"] - base["write_us"]
    dr = base["read_us"] - alternative["read_us"]
    if not all(np.isfinite(x) for x in (dw, dr, maximum_reads)) or maximum_reads < 0:
        raise ValueError("Break-even inputs must be finite and the read range nonnegative")
    result = dict(delta_write_us=dw, saved_per_read_us=dr, tested_reads_max=maximum_reads,
                  nonlinear=bool(base.get("nonlinear") or alternative.get("nonlinear")),
                  threshold_reads=None, extrapolated=False)
    if abs(dr) <= tolerance_us:
        result["status"] = "tied" if abs(dw) <= tolerance_us else ("always_wins" if dw < 0 else "never_wins")
    elif dr > 0:
        threshold = dw / dr
        result.update(status="wins_above_threshold", threshold_reads=threshold,
                      extrapolated=threshold > maximum_reads)
    else:
        # A cheaper write can win at low read count but loses as reads accumulate.
        result["status"] = "wins_below_threshold" if dw < 0 else "never_wins"
        if dw < 0:
            result.update(threshold_reads=dw / dr, extrapolated=dw / dr > maximum_reads)
    return result


def contrasts(times):
    if set(times) != {"HH", "NH", "HN", "NN"} or not all(np.isfinite(x) and x >= 0 for x in times.values()):
        raise ValueError("Four finite nonnegative HH/NH/HN/NN times are required")
    return dict(interaction_us=times["NH"] + times["HN"] - times["HH"] - times["NN"],
                native_saving_us=times["HH"] - times["NN"])


def measure(torch, fn, repetitions):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        fn()
    end.record()
    end.synchronize()
    return 1000.0 * start.elapsed_time(end) / repetitions


def single_shape(torch, step, cell, batch, repetitions, blocks, seed, capacity):
    import torch.nn.functional as F
    writer, reader, kind = unpack(cell)
    heads, dim = 16, 64
    tensor = lambda shape: torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    cache = Cache(tensor, batch, heads, capacity, dim, writer, reader)
    # Fill every older live row. The tensor strides mirror an unpacked fused QKV projection.
    for arr in cache.read:
        arr.normal_()
    src = tensor((batch, step.added + step.queries, 3, heads, dim)).normal_()
    q, k, v = src.permute(2, 0, 3, 1, 4).unbind(0)
    mask = torch.zeros((step.added + step.queries, step.end), dtype=torch.float32, device="cuda")
    mask[:step.added, step.live:] = -torch.inf
    def one(r):
        def run():
            cache.append(step, k, v)
            visible_k, visible_v = cache.visible(step)
            for _ in range(r):
                read_attention(F.scaled_dot_product_attention, torch.cat, kind,
                               q, visible_k, visible_v, step, mask)
        return run
    counts = [0, 1, 2, 4, 8]
    fns = {r: one(r) for r in counts}
    raw = {r: [] for r in counts}
    for r in counts:
        fns[r]()
    torch.cuda.synchronize()
    rng = random.Random(seed)
    for _ in range(blocks):
        ordering = counts.copy()
        rng.shuffle(ordering)
        for r in ordering:
            raw[r].append(measure(torch, fns[r], repetitions))
    est = fit_line(counts, [statistics.median(raw[r]) for r in counts])
    est["observations_us"] = raw
    est["write_only_us"] = statistics.median(raw[0])
    est["adapter_only_us"] = 0.0
    if writer != reader:
        est["adapter_only_us"] = statistics.median(
            measure(torch, lambda: cache.adapt(step), repetitions) for _ in range(blocks))
    return est


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1, help="Output images, with two CFG branches")
    ap.add_argument("--family", choices=("all", "masked-layouts"), default="all")
    ap.add_argument("--anchors", type=int, default=4)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--out", type=Path, required=True)
    opt = ap.parse_args(argv)
    if min(opt.batch, opt.reps, opt.blocks) < 1 or not 2 <= opt.anchors <= opt.steps:
        ap.error("Expected positive repetitions and 2 <= anchors <= steps")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        ap.error("A CUDA GPU with BF16 support is required")
    group = load_groups(opt.resolution, opt.steps)
    plan = steps(group)
    cells = [cell for cell in CELLS if opt.family == "all" or cell.endswith("-masked")]
    ids = np.linspace(0, len(plan) - 1, opt.anchors).round().astype(int).tolist()
    result = dict(source_steps=opt.steps, resolution=opt.resolution, output_batch=opt.batch,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  seed=opt.seed, repetitions=opt.reps, blocks=opt.blocks, cells=cells, scope="one layer, projected QKV",
                  anchors=[], complete=False)
    rng = random.Random(opt.seed)
    start = time.perf_counter()
    for i in ids:
        s = plan[i]
        anchor = dict(step=i + 1, past=s.past, added=s.added, queries=s.queries, cells={})
        result["anchors"].append(anchor)
        order = list(cells)
        rng.shuffle(order)
        for cell in order:
            # A common input seed per stage and geometry. Shape and read count are separate interventions.
            begin = time.perf_counter()
            torch.manual_seed(opt.seed + i)
            full = single_shape(torch, s, cell, 2 * opt.batch, opt.reps, opt.blocks, opt.seed+i, 1+sum(group))
            shorter = Step(s.past // 2, s.added, s.queries)
            short = full
            if shorter.past != s.past:
                torch.manual_seed(opt.seed + i)
                short = single_shape(torch, shorter, cell, 2 * opt.batch, opt.reps, opt.blocks,
                                      opt.seed+i+1, 1+sum(group))
            anchor["cells"][cell] = dict(full=full, short=short, short_past=shorter.past,
                                         diagnostic_wall_s=time.perf_counter()-begin)
            # A partial file is readable after interruption. rank.py requires all cells.
            opt.out.write_text(json.dumps(result, indent=2))
    result["diagnostic_wall_s"] = time.perf_counter() - start
    result["complete"] = True
    opt.out.write_text(json.dumps(result, indent=2))
