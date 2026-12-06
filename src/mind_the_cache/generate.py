"""Generate class-conditioned images from a fixed seed with a chosen implementation.

``--implementation`` takes a cache cell (``released``, ``HH-indexed``, ``HH-masked`` and the
other layout cells), a frozen search program (``whole-41``, ``whole-42``, ``whole-43``) or an
attention reader from the registry (for example ``fused_query``). Cache cells and programs
must first pass the parity gate against released LPD on the same request.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import time

from mind_the_cache.assets import orders_for, resolve
from mind_the_cache.benchmarks.request import CHOICES, PROGRAM_CELLS, cell_options, program_scope
from mind_the_cache.demo.trace import resolve_class


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from mind_the_cache.attention.registry import available_impls

    parser.add_argument("--class", dest="classes", nargs="+", required=True,
                        help="ImageNet class IDs or exact names, one image each")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, choices=(20, 32), default=20)
    parser.add_argument("--implementation", default="released",
                        choices=sorted({*CHOICES, "released", *available_impls()}))
    parser.add_argument("--order-offset", type=int, default=0, help="first released order to use")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="PNG file to create (a grid for several classes)")


def run(opt) -> int:
    import numpy as np
    import torch
    from PIL import Image

    from mind_the_cache.attention.registry import ATTN_REGISTRY
    from mind_the_cache.cache.harness import install, parity
    from mind_the_cache.cache.schedule import load_groups, steps
    from mind_the_cache.model import load_lpd, load_tokenizer
    from mind_the_cache.model import lpd as lpd_module
    from mind_the_cache.model.mask import block_causal_mask, step_masks
    from mind_the_cache.model.orders import load_orders

    if opt.out.exists():
        raise FileExistsError(f"{opt.out} exists")
    if not torch.cuda.is_available():
        raise RuntimeError("Image generation needs a CUDA GPU; 'mind-the-cache results' works without one")
    classes = [resolve_class(c) for c in opt.classes]
    paths = resolve(opt.assets, check=True)
    groups = load_groups(256, opt.steps)
    plan = steps(groups)
    batch = len(classes)
    model = load_lpd(paths["checkpoint"], trusted=True).cuda()
    vq = load_tokenizer(paths["tokenizer"], trusted=True).cuda()
    orders = load_orders(orders_for(opt.steps, paths), 256, batch, opt.order_offset, device="cuda")
    labels = torch.tensor([c for c, _ in classes], device="cuda")
    mask = block_causal_mask(groups, device="cuda")
    masks = step_masks(plan, mask)
    cfg = {20: 4.8, 32: 5.4}[opt.steps]
    cell = opt.implementation
    is_cell = cell in CHOICES or cell in PROGRAM_CELLS

    def generate():
        return model.sample_tokens(bsz=batch, cfg=cfg, cfg_schedule="linear", labels=labels, temperature=1.0,
                                   group_sizes=groups, orders=orders, attn_mask=mask)

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16), ExitStack() as stack:
        if is_cell:
            torch.manual_seed(opt.seed)
            reference, _ = parity(torch, lpd_module, model, plan, masks, orders, generate, "released", batch)
            writer = stack.enter_context(program_scope(cell, model))
            base = "HH-masked" if cell in PROGRAM_CELLS else cell
            torch.manual_seed(opt.seed)
            _, gate = parity(torch, lpd_module, model, plan, masks, orders, generate, base, batch, reference,
                             install_options=dict(cache_writer=writer) if writer else None)
            if not gate["passed"]:
                raise RuntimeError(f"{cell} failed the parity gate: {gate['failed_checks'][:3]}")
            stack.enter_context(install(torch, model, plan, masks, orders=orders, **cell_options(cell, writer)))
        elif cell in ATTN_REGISTRY and cell != "baseline":
            model.set_attn_impl(cell)
        torch.manual_seed(opt.seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        images = vq.decode_code(generate(), (batch, -1, 16, 16))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    pixels = ((images.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    grid = np.concatenate(list(pixels), axis=1)
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(opt.out)
    names = ", ".join(name for _, name in classes)
    print(f"{opt.out}: {names}; {cell}; {elapsed * 1000:.1f} ms for one request (first call, includes warmup)")
    return 0
