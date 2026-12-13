"""Record a demo trace on a CUDA GPU: one image per cache implementation, same class, seed and order.

Every implementation passes the cache parity gate against released LPD before it is
recorded, then runs one untimed warmup. Runs follow in shuffled order, each timed on its
own CUDA-event clock. Tokens can differ between runs because sampling is not forced; the
trace states which pairs produced identical tokens.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import random

from mind_the_cache import __version__
from mind_the_cache.assets import orders_for, resolve
from mind_the_cache.cache.harness import install, parity, variant_options
from mind_the_cache.cache.schedule import load_groups, steps as schedule_steps
from mind_the_cache.demo.trace import SCHEMA, resolve_class, validate
from mind_the_cache.records import write

LABELS = {"released": "Released LPD", "HH-indexed": "Index-list writes", "HH-masked": "Range writes"}


def png_base64(image) -> str:
    """Encode one decoded image in [-1, 1], shape [3, h, w], as base64 PNG."""
    import numpy as np
    from PIL import Image

    array = ((image.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def record(opt) -> dict:
    import torch

    from mind_the_cache.model import load_lpd, load_tokenizer
    from mind_the_cache.model import lpd as lpd_module
    from mind_the_cache.model.mask import block_causal_mask, step_masks
    from mind_the_cache.model.orders import load_orders

    if not torch.cuda.is_available():
        raise RuntimeError("Recording needs a CUDA GPU; the viewer itself runs anywhere")
    class_id, class_name = resolve_class(opt.class_name)
    paths = resolve(opt.assets, check=True)
    groups = load_groups(256, opt.steps)
    plan = schedule_steps(groups)
    model = load_lpd(paths["checkpoint"], trusted=True).cuda()
    vq = load_tokenizer(paths["tokenizer"], trusted=True).cuda()
    orders = load_orders(orders_for(opt.steps, paths), 256, 1, opt.order_offset, device="cuda")
    labels = torch.tensor([class_id], device="cuda")
    mask = block_causal_mask(groups, device="cuda")
    masks = step_masks(plan, mask)
    cfg = {20: 4.8, 32: 5.4}[opt.steps]

    def generate(after_sample=None):
        return model.sample_tokens(bsz=1, cfg=cfg, cfg_schedule="linear", labels=labels, temperature=1.0,
                                   group_sizes=groups, orders=orders, attn_mask=mask, after_sample=after_sample)

    runs, tokens = [], {}
    order = list(opt.implementations)
    random.Random(opt.seed).shuffle(order)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        reference = None
        for name in ["released", *[n for n in order if n != "released"]]:
            torch.manual_seed(opt.seed)
            data, gate = parity(torch, lpd_module, model, plan, masks, orders, generate, name, 1, reference)
            if name == "released":
                reference = data
            elif not gate["passed"]:
                raise RuntimeError(f"{name} failed the parity gate: {gate['failed_checks'][:3]}")
        for name in order:
            with install(torch, model, plan, masks, orders=orders, **variant_options(name)):
                torch.manual_seed(opt.seed)
                vq.decode_code(generate(), (1, -1, 16, 16))  # warmup, untimed
                events = [torch.cuda.Event(enable_timing=True) for _ in range(len(groups) + 2)]
                torch.manual_seed(opt.seed)
                torch.cuda.synchronize()
                events[0].record()
                ids = generate(after_sample=lambda i: events[i + 1].record())
                images = vq.decode_code(ids, (1, -1, 16, 16))
                events[-1].record()
                torch.cuda.synchronize()
            times = [events[0].elapsed_time(e) for e in events[1:]]
            tokens[name] = ids.cpu()
            runs.append(dict(implementation=name, label=LABELS.get(name, name), step_end_ms=times[:-1],
                             decode_end_ms=times[-1],
                             tokens=ids[0].cpu().tolist(),
                             tokens_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                             image_png_base64=png_base64(images[0])))
    names = [run["implementation"] for run in runs]
    agreement = {f"{a}|{b}": bool(torch.equal(tokens[a], tokens[b]))
                 for i, a in enumerate(names) for b in names[i + 1:]}
    trace = dict(schema=SCHEMA, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), package_version=__version__,
                 class_id=class_id, class_name=class_name, seed=opt.seed, order_offset=opt.order_offset,
                 steps=opt.steps, cfg=cfg, groups=groups, order=orders[0].tolist(), runs=runs,
                 token_agreement=agreement,
                 step_boundary="after_sample",
                 timing="CUDA events after each sample and image decoding, batch 1, BF16 autocast, one warmup")
    return validate(trace)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--class", dest="class_name", required=True, help="ImageNet class ID or exact name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, choices=(20, 32), default=20)
    parser.add_argument("--order-offset", type=int, default=0)
    parser.add_argument("--implementations", nargs="+", default=["released", "HH-indexed", "HH-masked"])
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="trace file to create")


def run(opt) -> int:
    if opt.out.exists():
        raise FileExistsError(f"{opt.out} exists; traces are never overwritten")
    trace = record(opt)
    write(opt.out, trace, exclusive=True)
    for run_ in trace["runs"]:
        print(f"{run_['label']:<20} {run_['decode_end_ms']:8.1f} ms")
    print(f"Wrote {opt.out}")
    return 0
