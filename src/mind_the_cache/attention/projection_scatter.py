"""Experimental tiled QKV GEMM with matched materialize/scatter epilogues.

The grid spans flattened image/token rows and all projection columns, allowing
batch reuse of weights. This is a GEMM candidate, not a claim to match cuBLAS.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, Bias, Q, K, V, KC, VC,
             N: tl.constexpr, B: tl.constexpr, C: tl.constexpr, H: tl.constexpr,
             D: tl.constexpr, NC: tl.constexpr, START: tl.constexpr, CAP: tl.constexpr,
             SCATTER: tl.constexpr, BIAS: tl.constexpr,
             BM: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BO + tl.arange(0, BO)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BO), 0., tl.float32)
    for base in range(tl.cdiv(C, BK)):
        ci = base * BK + ks
        a = tl.load(X + rows[:, None] * C + ci[None, :],
                    (rows[:, None] < B * N) & (ci[None, :] < C), other=0)
        w = tl.load(W + cols[None, :] * C + ci[:, None],
                    (cols[None, :] < 3 * C) & (ci[:, None] < C), other=0)
        acc += tl.dot(a, w)
    if BIAS:
        acc += tl.load(Bias + cols, cols < 3 * C, other=0).to(tl.float32)[None, :]
    result = acc.to(Q.dtype.element_ty)
    image, token = rows // N, rows % N
    section, feature = cols // C, cols % C
    head, dim = feature // D, feature % D
    valid = (rows[:, None] < B * N) & (cols[None, :] < 3 * C)
    qoff = ((image[:, None] * H + head[None, :]) * N + token[:, None]) * D + dim[None, :]
    tl.store(Q + qoff, result, valid & (section[None, :] == 0))
    if SCATTER:
        cacheoff = ((image[:, None] * H + head[None, :]) * CAP + START + token[:, None]) * D + dim[None, :]
        context = valid & (token[:, None] < NC)
        tl.store(KC + cacheoff, result, context & (section[None, :] == 1))
        tl.store(VC + cacheoff, result, context & (section[None, :] == 2))
        localoff = ((image[:, None] * H + head[None, :]) * (N - NC) + token[:, None] - NC) * D + dim[None, :]
        query = valid & (token[:, None] >= NC)
        tl.store(K + localoff, result, query & (section[None, :] == 1))
        tl.store(V + localoff, result, query & (section[None, :] == 2))
    else:
        tl.store(K + qoff, result, valid & (section[None, :] == 1))
        tl.store(V + qoff, result, valid & (section[None, :] == 2))


def project(module, x, start, nc, scatter):
    if torch.is_autocast_enabled('cuda'):
        x = x.to(torch.get_autocast_dtype('cuda'))
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError('Projection experiment requires NVIDIA CUDA and FP16/BF16')
    if torch.is_grad_enabled() or not x.is_contiguous():
        raise ValueError('Projection experiment requires contiguous inference inputs')
    weight = getattr(module, 'abc_weight', None)
    if weight is None or weight.device != x.device or weight.dtype != x.dtype:
        raise ValueError('Prepare projection weights outside measurement first')
    if module.abc_weight_version != module.qkv.weight._version:
        raise ValueError('Projection weights changed after preparation')
    b, n, c = x.shape
    if not 0 < nc < n or module.head_dim != 64:
        raise ValueError('Expected nonempty context/query groups and head dimension 64')
    q = torch.empty((b, module.num_heads, n, 64), device=x.device, dtype=x.dtype)
    local_n = n - nc if scatter else n
    k = torch.empty((b, module.num_heads, local_n, 64), device=x.device, dtype=x.dtype)
    v = torch.empty_like(k)
    bm, bo, bk, warps = getattr(module, 'projection_config', (32, 64, 32, 4))
    if bm not in (16, 32, 64) or bo not in (64, 128) or bk not in (32, 64) or warps not in (4, 8):
        raise ValueError('Unsupported projection configuration')
    compiled = _project[(triton.cdiv(b*n, bm), triton.cdiv(3*c, bo))](
        x, weight, module.abc_bias if module.abc_bias is not None else x,
        q, k, v, module.k_cache, module.v_cache,
        n, b, c, module.num_heads, 64, nc, start, module.k_cache.shape[2],
        scatter, module.abc_bias is not None, bm, bo, bk, num_warps=warps, num_stages=2)
    if getattr(module, 'collect_kernel_resources', False):
        module.abc_projection_resources = dict(registers_per_thread=compiled.n_regs,
            spill_slots=compiled.n_spills, shared_memory_bytes=compiled.metadata.shared,
            projection_config=[bm, bo, bk, warps], weight_dtype=str(weight.dtype))
    return q, k, v
