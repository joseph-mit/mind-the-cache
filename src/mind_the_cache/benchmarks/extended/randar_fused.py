"""Experimental inference-only Triton kernels; imported only on explicit selection.

One program per image/head. Persistent context is streamed in tiles; current
Q/K/V remain live in the program. Compiler spills must be checked on target GPUs.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _masked_scores(
    scores,
    Mask,
    rows,
    cols,
    N: tl.constexpr,
    END: tl.constexpr,
    MS0: tl.constexpr,
    MS1: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BOOL_MASK: tl.constexpr,
):
    valid = (rows[:, None] < N) & (cols[None, :] < END)
    if HAS_MASK:
        mask = tl.load(Mask + rows[:, None] * MS0 + cols[None, :] * MS1, valid, other=0)
        if BOOL_MASK:
            valid = valid & mask
        else:
            scores += mask
    return tl.where(valid, scores, -float("inf"))


@triton.jit
def _update(scores, values, maximum, denominator, output, PRECISE: tl.constexpr):
    new_max = tl.maximum(maximum, tl.max(scores, axis=1))
    # All-masked rows must produce zero, including padded rows in the last tile.
    safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
    alpha = tl.exp(maximum - safe_max)
    p = tl.exp(scores - safe_max[:, None])
    if PRECISE:
        contribution = tl.dot(p, values.to(tl.float32), input_precision="ieee")
    else:
        contribution = tl.dot(p.to(values.dtype), values)
    output = output * alpha[:, None] + contribution
    denominator = denominator * alpha + tl.sum(p, axis=1)
    return new_max, denominator, output


@triton.jit
def _rotate(t, cosine, sine, P: tl.constexpr, D: tl.constexpr):
    even, odd = tl.split(tl.reshape(t.to(tl.float32), (P, D // 2, 2)))
    real = even * cosine - odd * sine
    imag = odd * cosine + even * sine
    return tl.reshape(tl.join(real, imag), (P, D)).to(t.dtype)


@triton.jit
def _kernel(
    X,
    W,
    Bias,
    Q,
    K,
    V,
    KC,
    VC,
    Mask,
    Out,
    Q2,
    K2,
    V2,
    Freq,
    FB: tl.constexpr,
    FN: tl.constexpr,
    FD: tl.constexpr,
    FP: tl.constexpr,
    N: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    CAP: tl.constexpr,
    START: tl.constexpr,
    NC: tl.constexpr,
    XB: tl.constexpr,
    XN: tl.constexpr,
    Q2B: tl.constexpr,
    Q2H: tl.constexpr,
    Q2N: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QN: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KN: tl.constexpr,
    VB: tl.constexpr,
    VH: tl.constexpr,
    VN: tl.constexpr,
    MS0: tl.constexpr,
    MS1: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BOOL_MASK: tl.constexpr,
    FUSED: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PRECISE: tl.constexpr,
    LPD_MASK: tl.constexpr,
    SEGMENTED: tl.constexpr,
    QUERY_ONLY: tl.constexpr,
    SPLIT_PROJECTED: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
    P: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.arange(0, M)
    d = tl.arange(0, D)
    if FUSED:
        # Projection tile covers only query rows for the controlled variant.
        pr = tl.arange(0, P)
        row_ok = pr[:, None] < N
        if QUERY_ONLY:
            # Project only query rows; context rows come from the external projection.
            row_ok = row_ok & (pr[:, None] >= NC)
        aq = tl.full((P, D), 0.0, tl.float32)
        ak = tl.full((P, D), 0.0, tl.float32)
        av = tl.full((P, D), 0.0, tl.float32)
        for base in range(tl.cdiv(C, 32)):
            c = base * 32 + tl.arange(0, 32)
            x = tl.load(X + b * XB + pr[:, None] * XN + c[None, :], row_ok & (c[None, :] < C), other=0)
            wp = (h * D + d[None, :]) * C + c[:, None]
            wq = tl.load(W + wp, c[:, None] < C, other=0).to(x.dtype)
            wk = tl.load(W + C * C + wp, c[:, None] < C, other=0).to(x.dtype)
            wv = tl.load(W + 2 * C * C + wp, c[:, None] < C, other=0).to(x.dtype)
            aq += tl.dot(x, wq)
            ak += tl.dot(x, wk)
            av += tl.dot(x, wv)
        if HAS_BIAS:
            aq += tl.load(Bias + h * D + d).to(X.dtype.element_ty).to(tl.float32)[None, :]
            ak += tl.load(Bias + C + h * D + d).to(X.dtype.element_ty).to(tl.float32)[None, :]
            av += tl.load(Bias + 2 * C + h * D + d).to(X.dtype.element_ty).to(tl.float32)[None, :]
        q = aq.to(X.dtype.element_ty)
        k = ak.to(X.dtype.element_ty)
        v = av.to(X.dtype.element_ty)
        pair = tl.arange(0, D // 2)
        fp = Freq + b * FB + pr[:, None] * FN + pair[None, :] * FD
        cosine = tl.load(fp, pr[:, None] < N, other=0).to(tl.float32)
        sine = tl.load(fp + FP, pr[:, None] < N, other=0).to(tl.float32)
        q = _rotate(q, cosine, sine, P, D)
        k = _rotate(k, cosine, sine, P, D)
        if QUERY_ONLY:
            # Query rows were projected in place above; take context rows from the external projection.
            ctx_q = tl.load(Q + b * QB + h * QH + r[:, None] * QN + d[None, :], r[:, None] < NC, other=0)
            ctx_k = tl.load(K + b * KB + h * KH + r[:, None] * KN + d[None, :], r[:, None] < NC, other=0)
            ctx_v = tl.load(V + b * VB + h * VH + r[:, None] * VN + d[None, :], r[:, None] < NC, other=0)
            q = tl.where(r[:, None] < NC, ctx_q, q)
            k = tl.where(r[:, None] < NC, ctx_k, k)
            v = tl.where(r[:, None] < NC, ctx_v, v)
        else:
            # Store only durable context; local attention uses k/v above directly.
            store_offsets = ((b * H + h) * CAP + START + r[:, None]) * D + d[None, :]
            tl.store(KC + store_offsets, k, r[:, None] < NC)
            tl.store(VC + store_offsets, v, r[:, None] < NC)
    elif SPLIT_PROJECTED:
        ctx_q = tl.load(Q + b * QB + h * QH + r[:, None] * QN + d[None, :], r[:, None] < NC, other=0)
        ctx_k = tl.load(K + b * KB + h * KH + r[:, None] * KN + d[None, :], r[:, None] < NC, other=0)
        ctx_v = tl.load(V + b * VB + h * VH + r[:, None] * VN + d[None, :], r[:, None] < NC, other=0)
        qp = b * Q2B + h * Q2H + (r[:, None] - NC) * Q2N + d[None, :]
        valid = (r[:, None] >= NC) & (r[:, None] < N)
        qq = tl.load(Q2 + qp, valid, other=0)
        qk = tl.load(K2 + qp, valid, other=0)
        qv = tl.load(V2 + qp, valid, other=0)
        q = tl.where(r[:, None] < NC, ctx_q, qq)
        k = tl.where(r[:, None] < NC, ctx_k, qk)
        v = tl.where(r[:, None] < NC, ctx_v, qv)
    else:
        q = tl.load(Q + b * QB + h * QH + r[:, None] * QN + d[None, :], r[:, None] < N, other=0)
        if SEGMENTED:
            # Local tiles have M rows; prefix tiles below have T rows. Keep
            # their names distinct so Triton does not infer loop-carried state
            # whose tensor shape changes when M != T.
            local_cache_offsets = ((b * H + h) * CAP + START + r[:, None]) * D + d[None, :]
            local_context_k = tl.load(KC + local_cache_offsets, r[:, None] < NC, other=0)
            local_context_v = tl.load(VC + local_cache_offsets, r[:, None] < NC, other=0)
            lk = tl.load(
                K + b * KB + h * KH + (r[:, None] - NC) * KN + d[None, :],
                (r[:, None] >= NC) & (r[:, None] < N),
                other=0,
            )
            lv = tl.load(
                V + b * VB + h * VH + (r[:, None] - NC) * VN + d[None, :],
                (r[:, None] >= NC) & (r[:, None] < N),
                other=0,
            )
            k = tl.where(r[:, None] < NC, local_context_k, lk)
            v = tl.where(r[:, None] < NC, local_context_v, lv)
        else:
            k = tl.load(K + b * KB + h * KH + r[:, None] * KN + d[None, :], r[:, None] < N, other=0)
            v = tl.load(V + b * VB + h * VH + r[:, None] * VN + d[None, :], r[:, None] < N, other=0)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denominator = tl.full((M,), 0.0, tl.float32)
    output = tl.full((M, D), 0.0, tl.float32)
    for base in range(tl.cdiv(START, T)):
        cols = base * T + tl.arange(0, T)
        cp = ((b * H + h) * CAP + cols[:, None]) * D + d[None, :]
        ck = tl.load(KC + cp, cols[:, None] < START, other=0).to(q.dtype)
        cv = tl.load(VC + cp, cols[:, None] < START, other=0).to(q.dtype)
        if PRECISE:
            scores = tl.dot(q.to(tl.float32), tl.trans(ck.to(tl.float32)), input_precision="ieee") * (D**-0.5)
        else:
            scores = tl.dot(q, tl.trans(ck)) * (D**-0.5)
        if LPD_MASK:
            scores = tl.where(r[:, None] < N, scores, -float("inf"))
        else:
            scores = _masked_scores(scores, Mask, r, cols, N, START + N, MS0, MS1, HAS_MASK, BOOL_MASK)
        scores = tl.where(cols[None, :] < START, scores, -float("inf"))
        maximum, denominator, output = _update(scores, cv, maximum, denominator, output, PRECISE)
    if PRECISE:
        scores = tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32)), input_precision="ieee") * (D**-0.5)
    else:
        scores = tl.dot(q, tl.trans(k)) * (D**-0.5)
    if LPD_MASK:
        visible = (r[:, None] < N) & (r[None, :] < N) & ((r[:, None] >= NC) | (r[None, :] < NC))
        scores = tl.where(visible, scores, -float("inf"))
    else:
        scores = _masked_scores(scores, Mask, r, START + r, N, START + N, MS0, MS1, HAS_MASK, BOOL_MASK)
    maximum, denominator, output = _update(scores, v, maximum, denominator, output, PRECISE)
    output /= tl.where(denominator > 0, denominator, 1.0)[:, None]
    op = ((b * H + h) * N + r[:, None]) * D + d[None, :]
    tl.store(Out + op, output, r[:, None] < N)


def run_attention(
    module,
    x,
    start,
    num_context,
    mask,
    qkv=None,
    *,
    lpd_mask=False,
    segmented=False,
    query_only=False,
    query_qkv=None,
    freqs_cis=None,
):
    """Explicitly reject unsupported inputs rather than silently timing a fallback."""
    if torch.is_autocast_enabled("cuda"):
        x = x.to(torch.get_autocast_dtype("cuda"))
    b, n, c = x.shape
    if lpd_mask and not getattr(module, "lpd_mask_contract", False):
        raise ValueError("Arithmetic masking requires an explicitly verified LPD mask contract")
    if query_qkv is not None and (
        qkv is None
        or query_only
        or segmented
        or any(t.shape[-2] != num_context for t in qkv)
        or any(
            t.shape[-2] != n - num_context
            or t.stride() != query_qkv[0].stride()
            or t.stride(-1) != 1
            or t.dtype != x.dtype
            for t in query_qkv
        )
    ):
        raise ValueError("Expected separate context and query projections with shared query strides")
    if query_only and not 0 < num_context < n:
        raise ValueError("query-only projection requires both row types")
    if query_only and (qkv is None or segmented or any(t.shape[-2] != num_context for t in qkv)):
        raise ValueError("query_only requires projected context QKV")
    if segmented and (qkv is None or qkv[1].shape[-2] != n - num_context):
        raise ValueError("Segmented K/V must contain only temporary query rows")
    h, d = module.num_heads, module.head_dim
    if qkv is not None or freqs_cis is None or freqs_cis.shape != (b, n, d // 2, 2):
        raise ValueError("Expected internal projection and per-example rotary frequencies")
    if freqs_cis.device != x.device or c != h * d or module.qkv.weight.shape != (3 * c, c):
        raise ValueError("Invalid RandAR projection or rotary tensor")
    if not 0 < num_context <= n or start < 0 or start + n > module.k_cache.shape[2]:
        raise ValueError("Invalid RandAR cache bounds")
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError("Triton variants require an NVIDIA CUDA GPU")
    if torch.is_grad_enabled():
        raise ValueError("Triton variants require torch.no_grad() or inference_mode()")
    if x.dtype not in (torch.float16, torch.bfloat16) or d != 64 or not 0 < n <= 64:
        raise ValueError("Triton variants require FP16/BF16 inputs, head_dim=64, 1..64 current tokens")
    if x.stride(-1) != 1 or not module.qkv.weight.is_contiguous():
        raise ValueError("Expected contiguous projection weights and input features")
    if mask is not None and (mask.ndim != 2 or mask.shape != (n, start + n) or mask.device != x.device):
        raise ValueError("Expected a 2D step mask on the input device")
    for cache in (module.k_cache, module.v_cache):
        if not cache.is_contiguous() or cache.device != x.device or cache.dtype != x.dtype:
            raise ValueError("Expected contiguous caches matching input device and dtype")
    if qkv is not None and any(t.dtype != x.dtype or t.stride(-1) != 1 for t in qkv):
        raise ValueError("Projection buffers must match input dtype and have contiguous features")
    out = torch.empty((b, h, n, d), device=x.device, dtype=x.dtype)
    q, k, v = qkv if qkv is not None else (x, x, x)
    strides = [t.stride()[:3] for t in (q, k, v)]
    tile, warps = getattr(module, "kernel_config", (32, 4))
    if tile not in (16, 32, 64) or warps not in (4, 8):
        raise ValueError("Unsupported tuning configuration")
    q2, k2, v2 = query_qkv if query_qkv is not None else (q, k, v)
    q2strides = q2.stride()[:3] if query_qkv is not None else (0, 0, 0)
    m = max(16, triton.next_power_of_2(n))
    p = m  # query-only projects in place in the full tile (no row permutation)
    compiled = _kernel[(b, h)](
        x,
        module.qkv.weight,
        module.qkv.bias if module.qkv.bias is not None else x,
        q,
        k,
        v,
        module.k_cache,
        module.v_cache,
        mask if mask is not None else x,
        out,
        q2,
        k2,
        v2,
        freqs_cis,
        *freqs_cis.stride(),
        n,
        c,
        h,
        d,
        module.k_cache.shape[2],
        start,
        num_context,
        x.stride(0),
        x.stride(1),
        *q2strides,
        *strides[0],
        *strides[1],
        *strides[2],
        *(mask.stride() if mask is not None else (0, 0)),
        mask is not None,
        mask is not None and mask.dtype == torch.bool,
        qkv is None or query_only,
        module.qkv.bias is not None,
        getattr(module, "precise_attention", False),
        lpd_mask,
        segmented,
        query_only,
        query_qkv is not None,
        m,
        tile,
        p,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if not getattr(module, "collect_kernel_resources", True):
        return out
    module.last_kernel_resources = {
        "precise_attention": getattr(module, "precise_attention", False),
        "projection_tile_rows": p if qkv is None or query_only else 0,
        "attention_tile_rows": m,
        "context_tile": tile,
        "num_warps": warps,
        "registers_per_thread": compiled.n_regs,
        "spill_slots": compiled.n_spills,
        "shared_memory_bytes": compiled.metadata.shared,
        "query_kv_logical_bytes": 2 * (n - num_context) * d * x.element_size(),
        "current_qkv_logical_bytes": 3 * n * d * x.element_size(),
        "projection_input_tile_logical_bytes": p * 32 * x.element_size() if qkv is None or query_only else 0,
        "projection_weight_tiles_logical_bytes": 3 * 32 * d * x.element_size() if qkv is None or query_only else 0,
        "projection_accumulators_logical_bytes": 3 * p * d * 4 if qkv is None or query_only else 0,
        "softmax_reductions_logical_bytes": 2 * max(16, triton.next_power_of_2(n)) * 4,
        "score_tile_logical_bytes": max(16, triton.next_power_of_2(n)) * max(tile, triton.next_power_of_2(n)) * 4,
        "output_accumulator_logical_bytes": max(16, triton.next_power_of_2(n)) * d * 4,
    }
    return out
