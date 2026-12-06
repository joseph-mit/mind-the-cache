"""One LPD-L attention step per cache policy, for Nsight Compute DRAM counters.

Measures how much of the calculated K/V data movement reaches device memory for
separate and fused writes. Profile only the NVTX range "measure", for example:

  ncu --nvtx --nvtx-include "measure/" --metrics dram__bytes_read.sum,dram__bytes_write.sum \
      python -m mind_the_cache profile-dram --impl contiguous
"""
import argparse
import json

import torch

from mind_the_cache.cache.schedule import load_groups
from mind_the_cache.model.block import Attention


def schedule(steps):
    gs = load_groups(256, steps)
    offsets = [0, 1]
    for g in gs:
        offsets.append(offsets[-1] + g)
    return gs, offsets


def step_mask(groups, device):
    n = sum(groups)
    mask = torch.zeros(n, n, dtype=torch.bool, device=device)
    start = 0
    for g in groups:
        mask[start:start + g, :start + g] = True
        start += g
    return mask


@torch.inference_mode()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", required=True)
    p.add_argument("--images", type=int, default=8, help="images; CFG doubles the batch")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--step", type=int, default=-1, help="decoding step to profile (-1 = last)")
    a = p.parse_args(argv)

    dev = torch.device("cuda")
    gs, off = schedule(a.steps)
    i = a.step % len(gs)
    nc = 1 if i == 0 else gs[i - 1]
    nq = gs[i]
    start = off[i]
    b = 2 * a.images

    torch.manual_seed(0)
    # LPD-L attention: width 1024, 16 heads of 64, qkv bias.
    attn = Attention(1024, 16, qkv_bias=True, attn_impl=a.impl).to(dev, torch.bfloat16).eval()
    attn.collect_kernel_resources = False
    attn.enable_kv_cache(b, off[-1], dev, torch.bfloat16)
    attn.k_cache.normal_()
    attn.v_cache.normal_()
    mask = step_mask([1] + gs, dev)
    x = torch.randn(b, nc + nq, 1024, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(start, start + nc + nq, device=dev)

    def run():
        attn.forward_inference(x, pos, mask, nc, nq, cache_start=start)

    for _ in range(3):  # compile and warm up outside the profiled range
        run()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("measure")
    run()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    print(json.dumps({"impl": a.impl, "step": i, "new_context": nc, "queries": nq,
                      "cache_start": start, "batch_rows": b}))
