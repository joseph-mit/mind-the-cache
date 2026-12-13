"""Time a complete image request (sampler plus VQ decode) for several cache implementations.

Every candidate first replays the released path with the same sampled tokens. Candidates
whose logits or cache rows leave the tolerances are recorded as failed and are not timed.
The remaining cells are timed in shuffled order within each matched block, after two
warmups per cell per block. Loading and file writes are outside the timed region.

The default ``three-way`` preset compares released LPD, the head-major indexed writer and
the head-major range writer, which differ only in how cache destinations are addressed.
The ``search`` preset times the three frozen whole-program winners against the range
writer (see :mod:`mind_the_cache.search.winners`).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from importlib import metadata
import math
from pathlib import Path
import platform
import random
import statistics
import time
import traceback

from mind_the_cache.assets import orders_for, resolve, sha256_file
from mind_the_cache.cache.harness import (
    CELL_CONTROLS, FLEX_CELL, MODEL_VARIANTS, TABLE_CELL, install, parity, variant_options,
)
from mind_the_cache.cache.layouts import CELLS
from mind_the_cache.cache.schedule import GROUP_ORDERS, run_groups, steps
from mind_the_cache.records import read, write

PROGRAM_CELLS = {"whole-41": 41, "whole-42": 42, "whole-43": 43, "search-base": "search-base",
                 "write-only": "write-only"}
PRESETS = {
    "three-way": ("HH-indexed", "HH-masked"),
    "search": ("HH-masked", "whole-41", "whole-42", "whole-43"),
    "layouts": ("HH-masked", "HN-masked", "NH-masked", "NN-masked", "HH-indexed"),
    "all": (*CELLS, TABLE_CELL),
}
CHOICES = (*CELLS, TABLE_CELL, FLEX_CELL, *MODEL_VARIANTS, *CELL_CONTROLS, *PROGRAM_CELLS)
DEFAULT_CFG = {(256, 20): 4.8, (256, 32): 5.4}
SOURCES = ("model/lpd.py", "model/block.py", "model/mask.py", "cache/group_sizes_lookup.json",
           "attention/registry.py", "cache/harness.py", "cache/layouts.py", "cache/reductions.py",
           "cache/schedule.py", "search/winners.py", "benchmarks/request.py")


def program_scope(cell, model):
    """Install a frozen search program for ``cell``; yields its cache writer, or None."""
    if cell not in PROGRAM_CELLS:
        return nullcontext(None)
    from mind_the_cache.search.winners import installed

    return installed(model, PROGRAM_CELLS[cell])


def cell_options(cell, writer):
    if cell in PROGRAM_CELLS:
        return dict(variant_options("HH-masked"), cache_writer=writer)
    return variant_options(cell)


def source_digests():
    root = Path(__file__).resolve().parents[1]
    return {name: sha256_file(root / name) for name in SOURCES}


def environment():
    import torch

    versions = {}
    for name in ("torch", "triton", "timm", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                cuda=torch.version.cuda, python=platform.python_version(), packages=versions)


def manifest(opt, files, groups):
    """Describe the inputs and settings of a run; checks the chosen orders first."""
    from mind_the_cache.model.orders import validate_orders

    chosen = read(files["orders"])[opt.order_offset:opt.order_offset + opt.batch]
    if len(chosen) != opt.batch:
        raise ValueError("The order file has too few orders for this batch and offset")
    validate_orders(chosen, sum(groups))
    return dict(
        schema="mind-the-cache.request.manifest.v1",
        model="LPD-L", model_dimensions=dict(width=1024, heads=16, head_dim=64, layers=24),
        dtype="CUDA BF16 autocast",
        inputs={name: dict(filename=Path(files[name]).name, sha256=sha256_file(files[name]))
                for name in ("checkpoint", "tokenizer", "orders")},
        run=dict(resolution=opt.resolution, steps=opt.steps, groups=groups, group_order=opt.group_order,
                 cfg=opt.cfg, cfg_schedule="linear", output_batch=opt.batch,
                 internal_batch=opt.batch * (1 + (opt.cfg != 1)), seed=opt.seed, order_offset=opt.order_offset,
                 blocks=opt.blocks, warmups=opt.warmups, cells=["released", *opt.cells],
                 logit_atol=opt.logit_atol, cache_atol=opt.cache_atol, rtol=opt.rtol),
        source_sha256=source_digests(),
        environment=environment(),
        timing_scope="synchronized sampler plus VQ decoder, excluding loading and file I/O; "
                     "CUDA-event stage intervals reported separately")


def evaluate(opt, files):
    """Run parity gates then matched timing blocks; writes ``opt.out`` after every cell."""
    import torch

    from mind_the_cache.attention.registry import fallback_counts
    from mind_the_cache.model import load_lpd, load_tokenizer
    from mind_the_cache.model import lpd as lpd_module
    from mind_the_cache.model.mask import block_causal_mask, step_masks
    from mind_the_cache.model.orders import load_orders

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The request benchmark needs a CUDA GPU with BF16 support")
    group = run_groups(opt.resolution, opt.steps, None, opt.group_order)
    plan = steps(group)
    model = load_lpd(files["checkpoint"], img_size=opt.resolution, trusted=opt.trusted).cuda()
    vq = load_tokenizer(files["tokenizer"], trusted=opt.trusted).cuda()
    orders = load_orders(files["orders"], sum(group), opt.batch, opt.order_offset, device="cuda")
    labels = torch.tensor([(opt.order_offset + i) % model.num_classes for i in range(opt.batch)],
                          device="cuda", dtype=torch.long)
    mask = block_causal_mask(group, device="cuda")
    masks = step_masks(plan, mask)

    def generate():
        return model.sample_tokens(bsz=opt.batch, cfg=opt.cfg, cfg_schedule="linear", labels=labels,
                                   temperature=1.0, group_sizes=group, orders=orders, attn_mask=mask,
                                   top_k=0, top_p=1.0)

    def decode(ids):
        side = opt.resolution // 16
        return vq.decode_code(ids, (opt.batch, -1, side, side))

    names = list(dict.fromkeys(["released", *opt.cells]))
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  dtype="bf16_autocast", output_batch=opt.batch, internal_batch=opt.batch * (1 + (opt.cfg != 1)),
                  cfg=opt.cfg, steps=opt.steps, resolution=opt.resolution, seed=opt.seed,
                  groups=group, group_order=opt.group_order, order_offset=opt.order_offset,
                  warmups_per_cell_per_block=opt.warmups,
                  tolerances=dict(logit_atol=opt.logit_atol, cache_atol=opt.cache_atol, rtol=opt.rtol),
                  parity={}, parity_wall_s={}, timings=[], failures={}, failed_trial_wall_s={},
                  reader_fallbacks={}, complete=False)

    def save():
        write(opt.out, result)

    rng = random.Random(opt.seed)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        flex_options = None
        if FLEX_CELL in names:
            try:
                from torch.nn.attention.flex_attention import create_block_mask, flex_attention
                begin = time.perf_counter()

                def visibility(added, live):
                    return lambda batch, head, row, key: (row >= added) | (key < live)

                blocks = [create_block_mask(visibility(s.added, s.live), B=None, H=None,
                                            Q_LEN=s.added + s.queries, KV_LEN=s.end, device="cuda") for s in plan]
                flex_options = (torch.compile(flex_attention, dynamic=True), blocks)
                torch.cuda.synchronize()
                result["flex_preparation_wall_s"] = time.perf_counter() - begin
            except (ImportError, RuntimeError, ValueError) as exc:
                names.remove(FLEX_CELL)
                result["failures"][FLEX_CELL] = str(exc)

        reference = None
        order = names[1:].copy()
        rng.shuffle(order)
        for cell in ["released", *order]:
            torch.manual_seed(opt.seed)
            begin = time.perf_counter()
            try:
                with program_scope(cell, model) as writer:
                    base = "HH-masked" if cell in PROGRAM_CELLS else cell
                    data, gate = parity(torch, lpd_module, model, plan, masks, orders, generate, base, opt.batch,
                                        reference, opt.logit_atol, opt.cache_atol, opt.rtol, flex_options,
                                        install_options=dict(cache_writer=writer) if writer else None)
                if cell == "released":
                    reference = data
                result["parity"][cell] = gate
            except (RuntimeError, ValueError) as exc:
                result["failures"][cell] = str(exc)
                if cell == "released":
                    save()
                    raise
            torch.cuda.synchronize()
            result["parity_wall_s"][cell] = time.perf_counter() - begin
            if cell in result["parity"]:
                result["parity"][cell]["wall_s"] = result["parity_wall_s"][cell]
            save()
        del reference

        eligible = [c for c in names if result["parity"].get(c, {}).get("passed")]
        for block in range(opt.blocks):
            order = eligible.copy()
            rng.shuffle(order)
            for cell in order:
                if cell in result["failures"]:
                    continue
                begin = time.perf_counter()
                try:
                    setup = time.perf_counter()
                    with program_scope(cell, model) as writer, install(
                            torch, model, plan, masks, orders=orders, flex_options=flex_options,
                            **cell_options(cell, writer)):
                        torch.cuda.synchronize()
                        setup_s = time.perf_counter() - setup
                        for _ in range(opt.warmups):
                            decode(generate())
                        before = fallback_counts()
                        torch.manual_seed(opt.seed + block)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                        start = time.perf_counter()
                        a.record()
                        ids = generate()
                        b.record()
                        images = decode(ids)
                        c.record()
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                        fallbacks = {k: v - before.get(k, 0) for k, v in fallback_counts().items()
                                     if v != before.get(k, 0)}
                        if fallbacks:
                            result["reader_fallbacks"][cell] = fallbacks
                        result["timings"].append(dict(
                            block=block, cell=cell, full_wall_ms=1000 * elapsed,
                            token_stage_ms=a.elapsed_time(b), vq_stage_ms=b.elapsed_time(c),
                            images_per_s=opt.batch / elapsed,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            trial_wall_s=time.perf_counter() - begin, setup_s=setup_s,
                            image_shape=list(images.shape)))
                        del ids, images
                except (RuntimeError, ValueError) as exc:
                    result["failures"][cell] = str(exc)
                    result["failed_trial_wall_s"][cell] = time.perf_counter() - begin
                save()
    result["complete"] = True
    result["median_full_ms"] = {
        cell: statistics.median(r["full_wall_ms"] for r in result["timings"] if r["cell"] == cell)
        for cell in eligible
        if cell not in result["failures"] and sum(r["cell"] == cell for r in result["timings"]) == opt.blocks}
    save()
    return result


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, required=True, help="JSON record to create; must not exist")
    parser.add_argument("--assets", type=Path, help="asset manifest (default: the one written by 'prepare')")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="three-way")
    parser.add_argument("--cells", nargs="+", choices=CHOICES, help="explicit cells; overrides --preset")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20, choices=(20, 32))
    parser.add_argument("--group-order", choices=GROUP_ORDERS, default="released")
    parser.add_argument("--cfg", type=float, help="default: 4.8 for 20 steps, 5.4 for 32 steps")
    parser.add_argument("--batch", type=int, default=1, help="output images per request")
    parser.add_argument("--order-offset", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=7, help="matched timing blocks")
    parser.add_argument("--warmups", type=int, default=2, help="warmups per cell per block")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--logit-atol", type=float, default=0.15)
    parser.add_argument("--cache-atol", type=float, default=0.08)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--require-all", action="store_true", help="Fail if any requested measurement is missing")
    parser.add_argument("--dry-run", action="store_true", help="write the manifest and stop")


def run(opt) -> int:
    opt.cells = list(opt.cells or PRESETS[opt.preset])
    if opt.cfg is None:
        opt.cfg = DEFAULT_CFG.get((opt.resolution, opt.steps))
        if opt.cfg is None:
            raise ValueError("Specify --cfg for this resolution and schedule")
    if opt.cfg <= 0 or not math.isfinite(opt.cfg):
        raise ValueError("Use a positive finite guidance scale")
    if min(opt.blocks, opt.warmups, opt.batch) < 1 or opt.order_offset < 0:
        raise ValueError("Use positive batch, blocks and warmups and a nonnegative order offset")
    manifest_path = opt.out.with_suffix(".manifest.json")
    if opt.out.exists() or manifest_path.exists():
        raise FileExistsError("Use a new output path; earlier records are never overwritten")
    paths = resolve(opt.assets, names=("checkpoint", "tokenizer", "orders", "orders_32"), check=True)
    files = dict(paths, orders=orders_for(opt.steps, paths))
    opt.trusted = True  # every file was just checked against its recorded digest
    groups = run_groups(opt.resolution, opt.steps, None, opt.group_order)
    record = manifest(opt, files, groups)
    record["status"] = "dry run" if opt.dry_run else "running"
    write(manifest_path, record, exclusive=True)
    if opt.dry_run:
        print(f"Wrote {manifest_path}")
        return 0
    start = time.perf_counter()
    try:
        result = evaluate(opt, files)
        missing = sorted({"released", *opt.cells}.difference(result["median_full_ms"]))
        record.update(status="incomplete" if missing else "complete", missing=missing,
                      runner_wall_s=time.perf_counter() - start)
    except Exception as exc:
        record.update(status="failed", error=str(exc), traceback=traceback.format_exc(),
                      runner_wall_s=time.perf_counter() - start)
        write(manifest_path, record)
        raise
    write(manifest_path, record)
    for cell, value in result["median_full_ms"].items():
        print(f"{cell:<22} {value:9.2f} ms median over {opt.blocks} blocks")
    for cell, reason in result["failures"].items():
        print(f"{cell:<22} failed: {reason}")
    if missing:
        print(f"Missing measurements for {', '.join(missing)}. Inspect parity and failures in {opt.out}.")
        if opt.require_all:
            return 1
    return 0
