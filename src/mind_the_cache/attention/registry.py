"""Attention readers for scheduled LPD inference.

Every reader takes per-head ``q, k, v`` of shape [batch, heads, tokens, head_dim] and
returns the attention output with the shape of ``q``. The step's first ``num_new_ctx``
query rows are context rows; the rest are position queries.

Readers with Triton kernels fall back to a PyTorch path when Triton, CUDA or the step
counts are unavailable. Each fallback is counted in :data:`FALLBACK_CALLS` and recorded
under its own profiler range, so a benchmark can report what actually ran.
"""
import math
from collections import Counter

import torch
import torch.nn.functional as F
from torch.profiler import record_function

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

ATTN_REGISTRY = {}
FALLBACK_CALLS = Counter()


def register_attn(name):
    def decorator(fn):
        ATTN_REGISTRY[name] = fn
        return fn
    return decorator


def get_attn_fn(name):
    if name not in ATTN_REGISTRY:
        raise ValueError(f"Unknown attn_impl={name!r}. Available: {sorted(ATTN_REGISTRY)}")
    return ATTN_REGISTRY[name]


def available_impls():
    return sorted(ATTN_REGISTRY)


def fallback_counts():
    """Copy of the fallback counters, keyed by the implementation that fell back."""
    return dict(FALLBACK_CALLS)


def _note_fallback(name):
    FALLBACK_CALLS[name] += 1
    return record_function(f"LPD::Fallback_{name}")


# ==============================================================================
# Baseline: Joint Masked SDPA (`baseline`)
# ==============================================================================

@register_attn("baseline")
def baseline_attn(q, k, v, attn_mask=None, dropout_p=0.0, **kwargs):
    """Original joint SDPA over [context, query] tokens."""
    if attn_mask is not None and attn_mask.is_floating_point() and attn_mask.dtype != q.dtype:
        attn_mask = attn_mask.to(dtype=q.dtype)
    with record_function("LPD::Attn_Joint_SDPA"):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
        )


# ==============================================================================
# Reference Unfused Split Attention (`split_cq_qq`)
# ==============================================================================

def _sdpa_with_lse(q, k, v, scale):
    """Unfused reference SDPA + LSE (retained for numerical comparison)."""
    scores = torch.matmul(q, k.transpose(-2, -1)).float() * scale
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)
    probs = torch.exp(scores - lse).to(v.dtype)
    out = torch.matmul(probs, v)
    return out, lse


@register_attn("split_cq_qq")
def split_context_query_attn(
    q,
    k,
    v,
    attn_mask=None,
    dropout_p=0.0,
    num_new_ctx=None,
    num_query_tokens=None,
    k_ctx=None,
    v_ctx=None,
    k_qry=None,
    v_qry=None,
    **kwargs,
):
    """Original unfused reference split attention."""
    has_split_buffers = (k_ctx is not None and v_ctx is not None and k_qry is not None and v_qry is not None)

    if dropout_p > 0.0 or num_new_ctx is None or num_query_tokens is None:
        if has_split_buffers and k is None:
            k = torch.cat([k_ctx, k_qry], dim=-2)
            v = torch.cat([v_ctx, v_qry], dim=-2)
        with _note_fallback("split_cq_qq"):
            return baseline_attn(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)

    B, H, _, D = q.shape
    scale = 1.0 / math.sqrt(D)

    q_ctx, q_qry = q[:, :, :num_new_ctx, :], q[:, :, num_new_ctx:, :]
    if not has_split_buffers:
        N_ctx_total = k.shape[-2] - num_query_tokens
        k_ctx, v_ctx = k[:, :, :N_ctx_total, :], v[:, :, :N_ctx_total, :]
        k_qry, v_qry = k[:, :, N_ctx_total:, :], v[:, :, N_ctx_total:, :]
    else:
        N_ctx_total = k_ctx.shape[-2]

    if num_new_ctx > 0:
        with record_function("LPD::Attn_Context_Context"):
            out_ctx = F.scaled_dot_product_attention(q_ctx, k_ctx, v_ctx, dropout_p=0.0)
    else:
        out_ctx = q.new_empty((B, H, 0, D))

    if num_query_tokens > 0:
        if N_ctx_total > 0:
            with record_function("LPD::Attn_Context_Query"):
                out_qc, lse_qc = _sdpa_with_lse(q_qry, k_ctx, v_ctx, scale)
            with record_function("LPD::Attn_Query_Query"):
                out_qq, lse_qq = _sdpa_with_lse(q_qry, k_qry, v_qry, scale)
            with record_function("LPD::Attn_LSE_Merge"):
                max_lse = torch.maximum(lse_qc, lse_qq)
                w_qc = torch.exp(lse_qc - max_lse)
                w_qq = torch.exp(lse_qq - max_lse)
                out_qry = ((w_qc * out_qc + w_qq * out_qq) / (w_qc + w_qq)).to(q.dtype)
        else:
            with record_function("LPD::Attn_Query_Query"):
                out_qry = F.scaled_dot_product_attention(q_qry, k_qry, v_qry, dropout_p=0.0)
    else:
        out_qry = q.new_empty((B, H, 0, D))

    if num_new_ctx > 0 and num_query_tokens > 0:
        return torch.cat([out_ctx, out_qry], dim=-2)
    return out_qry if num_new_ctx == 0 else out_ctx


split_context_query_attn.supports_split_kv = True


# ==============================================================================
# Speedup 1A: Torch-Compiled / Fused Elementwise Split Attention (`split_cq_qq_fast`)
# ==============================================================================

def _compiled_split_query_core(q_qry, k_ctx, v_ctx, k_qry, v_qry, scale: float):
    """
    Fuses score scaling, online softmax reduction, and LSE merging into minimal
    inductor-generated Triton kernels without materializing intermediate merges.
    """
    # Q -> C block
    scores_qc = torch.matmul(q_qry, k_ctx.transpose(-2, -1)).float() * scale
    m_qc = scores_qc.amax(dim=-1, keepdim=True)
    p_qc = torch.exp(scores_qc - m_qc)
    l_qc = p_qc.sum(dim=-1, keepdim=True)
    out_qc = torch.matmul(p_qc.to(v_ctx.dtype), v_ctx).float()

    # Q -> Q block
    scores_qq = torch.matmul(q_qry, k_qry.transpose(-2, -1)).float() * scale
    m_qq = scores_qq.amax(dim=-1, keepdim=True)
    p_qq = torch.exp(scores_qq - m_qq)
    l_qq = p_qq.sum(dim=-1, keepdim=True)
    out_qq = torch.matmul(p_qq.to(v_qry.dtype), v_qry).float()

    # Single-step rescaled merge in fp32
    m = torch.maximum(m_qc, m_qq)
    alpha_qc = torch.exp(m_qc - m)
    alpha_qq = torch.exp(m_qq - m)
    denom = alpha_qc * l_qc + alpha_qq * l_qq
    out = (alpha_qc * out_qc + alpha_qq * out_qq) / denom
    return out.to(q_qry.dtype)


if hasattr(torch, "compile"):
    _compiled_split_query_core = torch.compile(
        _compiled_split_query_core, dynamic=True, fullgraph=True
    )


@register_attn("split_cq_qq_fast")
def split_context_query_fast_attn(
    q,
    k,
    v,
    attn_mask=None,
    dropout_p=0.0,
    num_new_ctx=None,
    num_query_tokens=None,
    k_ctx=None,
    v_ctx=None,
    k_qry=None,
    v_qry=None,
    **kwargs,
):
    """
    Speedup over split_cq_qq using dynamic torch.compile kernel fusion for the
    Q->C, Q->Q, and online-softmax merge pipeline, plus Flash/SDPA for C->C.
    """
    has_split_buffers = (k_ctx is not None and v_ctx is not None and k_qry is not None and v_qry is not None)

    if dropout_p > 0.0 or num_new_ctx is None or num_query_tokens is None:
        if has_split_buffers and k is None:
            k = torch.cat([k_ctx, k_qry], dim=-2)
            v = torch.cat([v_ctx, v_qry], dim=-2)
        with _note_fallback("split_cq_qq_fast"):
            return baseline_attn(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)

    B, H, _, D = q.shape
    scale = 1.0 / math.sqrt(D)

    q_ctx, q_qry = q[:, :, :num_new_ctx, :], q[:, :, num_new_ctx:, :]
    if not has_split_buffers:
        N_ctx_total = k.shape[-2] - num_query_tokens
        k_ctx, v_ctx = k[:, :, :N_ctx_total, :], v[:, :, :N_ctx_total, :]
        k_qry, v_qry = k[:, :, N_ctx_total:, :], v[:, :, N_ctx_total:, :]
    else:
        N_ctx_total = k_ctx.shape[-2]

    if num_new_ctx > 0:
        with record_function("LPD::Attn_Context_Context"):
            out_ctx = F.scaled_dot_product_attention(q_ctx, k_ctx, v_ctx, dropout_p=0.0)
    else:
        out_ctx = None

    if num_query_tokens > 0:
        if N_ctx_total > 0:
            with record_function("LPD::Attn_Context_Query"):
                out_qry = _compiled_split_query_core(q_qry, k_ctx, v_ctx, k_qry, v_qry, scale)
        else:
            with record_function("LPD::Attn_Query_Query"):
                out_qry = F.scaled_dot_product_attention(q_qry, k_qry, v_qry, dropout_p=0.0)
    else:
        out_qry = None

    if out_ctx is not None and out_qry is not None:
        return torch.cat([out_ctx, out_qry], dim=-2)
    return out_qry if out_ctx is None else out_ctx


split_context_query_fast_attn.supports_split_kv = True


# ==============================================================================
# Speedup 1B: Two-Kernel Split (SDPA for C->C + Triton for Q->C & Q->Q)
# ==============================================================================

if HAS_TRITON:
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        ],
        key=["N_ctx", "N_qry", "HEAD_DIM", "DOT_PRECISION"],
    )
    @triton.jit
    def _fused_split_qc_qq_3d_kernel(
        Q_ptr, K_ctx_ptr, V_ctx_ptr, K_qry_ptr, V_qry_ptr, Out_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kcb, stride_kch, stride_kcn, stride_kcd,
        stride_vcb, stride_vch, stride_vcn, stride_vcd,
        stride_kqb, stride_kqh, stride_kqn, stride_kqd,
        stride_vqb, stride_vqh, stride_vqn, stride_vqd,
        stride_ob, stride_oh, stride_om, stride_od,
        N_ctx, N_qry,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        """
        Fuses Q->C and Q->Q attention with online softmax inside SRAM/registers:
        1. Loops over [0, N_ctx) tiles from K_ctx, V_ctx.
        2. Continues accumulating the SAME online softmax state (m_i, l_i, acc)
           over [0, N_qry) tiles from K_qry, V_qry.
        3. Writes the final normalized output once to HBM.
        """
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < N_qry

        q_ptrs = (
            Q_ptr
            + pid_b * stride_qb
            + pid_h * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        qk_scale = sm_scale * 1.4426950408889634

        # Pass 1: Context K/V blocks [0, N_ctx)
        for start_n in range(0, N_ctx, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N_ctx

            k_ptrs = (
                K_ctx_ptr
                + pid_b * stride_kcb
                + pid_h * stride_kch
                + offs_d[:, None] * stride_kcd
                + offs_n[None, :] * stride_kcn
            )
            v_ptrs = (
                V_ctx_ptr
                + pid_b * stride_vcb
                + pid_h * stride_vch
                + offs_n[:, None] * stride_vcn
                + offs_d[None, :] * stride_vcd
            )
            k = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, k, input_precision=DOT_PRECISION) * qk_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=DOT_PRECISION)
            m_i = m_ij

        # Pass 2: Query K/V blocks [0, N_qry) merged seamlessly into (m_i, l_i, acc)
        for start_n in range(0, N_qry, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N_qry

            k_ptrs = (
                K_qry_ptr
                + pid_b * stride_kqb
                + pid_h * stride_kqh
                + offs_d[:, None] * stride_kqd
                + offs_n[None, :] * stride_kqn
            )
            v_ptrs = (
                V_qry_ptr
                + pid_b * stride_vqb
                + pid_h * stride_vqh
                + offs_n[:, None] * stride_vqn
                + offs_d[None, :] * stride_vqd
            )
            k = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, k, input_precision=DOT_PRECISION) * qk_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=DOT_PRECISION)
            m_i = m_ij

        out = (acc / l_i[:, None]).to(Out_ptr.dtype.element_ty)
        out_ptrs = (
            Out_ptr
            + pid_b * stride_ob
            + pid_h * stride_oh
            + offs_m[:, None] * stride_om
            + offs_d[None, :] * stride_od
        )
        tl.store(out_ptrs, out, mask=mask_m[:, None])


def _triton_fused_split_query(q_qry, k_ctx, v_ctx, k_qry, v_qry, scale):
    B, H, N_qry, D = q_qry.shape
    N_ctx = k_ctx.shape[-2]
    out = torch.empty_like(q_qry)
    dot_precision = "ieee" if q_qry.dtype == torch.float32 else "tf32"

    grid = lambda META: (triton.cdiv(N_qry, META["BLOCK_M"]), H, B)
    _fused_split_qc_qq_3d_kernel[grid](
        q_qry, k_ctx, v_ctx, k_qry, v_qry, out,
        *q_qry.stride(),
        *k_ctx.stride(),
        *v_ctx.stride(),
        *k_qry.stride(),
        *v_qry.stride(),
        *out.stride(),
        N_ctx=N_ctx,
        N_qry=N_qry,
        sm_scale=scale,
        HEAD_DIM=D,
        DOT_PRECISION=dot_precision,
    )
    return out


@register_attn("split_cq_qq_triton")
def split_context_query_triton_attn(
    q,
    k,
    v,
    attn_mask=None,
    dropout_p=0.0,
    num_new_ctx=None,
    num_query_tokens=None,
    k_ctx=None,
    v_ctx=None,
    k_qry=None,
    v_qry=None,
    **kwargs,
):
    """
    Single-pass fused Triton online-softmax attention for Q->C + Q->Q,
    paired with unmasked Flash/SDPA for C->C.
    Supports zero-copy separate (k_ctx, v_ctx) and (k_qry, v_qry) buffers.
    """
    has_split_buffers = (k_ctx is not None and v_ctx is not None and k_qry is not None and v_qry is not None)

    if (
        not HAS_TRITON
        or not q.is_cuda
        or dropout_p > 0.0
        or num_new_ctx is None
        or num_query_tokens is None
    ):
        if has_split_buffers and k is None:
            k = torch.cat([k_ctx, k_qry], dim=-2)
            v = torch.cat([v_ctx, v_qry], dim=-2)
        FALLBACK_CALLS["split_cq_qq_triton"] += 1
        return split_context_query_fast_attn(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            num_new_ctx=num_new_ctx,
            num_query_tokens=num_query_tokens,
            **kwargs,
        )

    B, H, _, D = q.shape
    scale = 1.0 / math.sqrt(D)

    q_ctx, q_qry = q[:, :, :num_new_ctx, :], q[:, :, num_new_ctx:, :]
    if not has_split_buffers:
        N_ctx_total = k.shape[-2] - num_query_tokens
        k_ctx, v_ctx = k[:, :, :N_ctx_total, :], v[:, :, :N_ctx_total, :]
        k_qry, v_qry = k[:, :, N_ctx_total:, :], v[:, :, N_ctx_total:, :]
    else:
        N_ctx_total = k_ctx.shape[-2]

    if num_new_ctx > 0 and num_query_tokens > 0:
        out = torch.empty_like(q)
        with record_function("LPD::Attn_Context_Context"):
            out[:, :, :num_new_ctx, :] = F.scaled_dot_product_attention(
                q_ctx, k_ctx, v_ctx, dropout_p=0.0
            )
        with record_function("LPD::Attn_Context_Query"):
            if N_ctx_total > 0:
                out[:, :, num_new_ctx:, :] = _triton_fused_split_query(
                    q_qry, k_ctx, v_ctx, k_qry, v_qry, scale
                )
            else:
                out[:, :, num_new_ctx:, :] = F.scaled_dot_product_attention(
                    q_qry, k_qry, v_qry, dropout_p=0.0
                )
        return out

    if num_new_ctx > 0:
        with record_function("LPD::Attn_Context_Context"):
            return F.scaled_dot_product_attention(q_ctx, k_ctx, v_ctx, dropout_p=0.0)

    if num_query_tokens > 0:
        with record_function("LPD::Attn_Query_Query"):
            if N_ctx_total > 0:
                return _triton_fused_split_query(
                    q_qry, k_ctx, v_ctx, k_qry, v_qry, scale
                )
            return F.scaled_dot_product_attention(q_qry, k_qry, v_qry, dropout_p=0.0)

    return q.new_empty((B, H, 0, D))


split_context_query_triton_attn.supports_split_kv = True


# ==============================================================================
# Speedup 1C: Unified Single-Launch Triton Kernel (`split_cq_qq_unified` / `_fixed`)
# ==============================================================================

if HAS_TRITON:
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 128}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        ],
        key=["N_q_total", "N_ctx_total", "N_kv_total", "HEAD_DIM", "DOT_PRECISION"],
    )
    @triton.jit
    def _unified_lpd_attn_kernel(
        Q_ptr, K_ptr, V_ptr, Out_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        N_q_total,
        N_kv_total,
        N_ctx_total,
        N_new_ctx,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        """
        Single-kernel LPD attention over contiguous [q_ctx, q_qry] and [k_ctx, k_qry]:
          - All query blocks attend to [0, N_ctx_total) (unmasked context).
          - Blocks purely in q_ctx (block_start + BLOCK_M <= N_new_ctx) finish immediately.
          - Blocks containing q_qry rows (offs_m >= N_new_ctx) continue online softmax
            over [N_ctx_total, N_kv_total) without loading any attention mask.
        """
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        block_start = pid_m * BLOCK_M
        offs_m = block_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < N_q_total

        q_ptrs = (
            Q_ptr
            + pid_b * stride_qb
            + pid_h * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        qk_scale = sm_scale * 1.4426950408889634

        k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
        v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh

        # Pass 1: Context keys/values [0, N_ctx_total) — attended by both q_ctx and q_qry
        for start_n in range(0, N_ctx_total, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N_ctx_total

            k = tl.load(
                k_base + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kn,
                mask=mask_n[None, :],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )

            qk = tl.dot(q, k, input_precision=DOT_PRECISION) * qk_scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=DOT_PRECISION)
            m_i = m_ij

        # Pass 2: Query keys/values [N_ctx_total, N_kv_total) — only for q_qry rows
        if block_start + BLOCK_M > N_new_ctx:
            is_qry_row = offs_m >= N_new_ctx
            for start_n in range(N_ctx_total, N_kv_total, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N_kv_total

                k = tl.load(
                    k_base + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kn,
                    mask=mask_n[None, :],
                    other=0.0,
                )
                v = tl.load(
                    v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                    mask=mask_n[:, None],
                    other=0.0,
                )

                qk = tl.dot(q, k, input_precision=DOT_PRECISION) * qk_scale
                valid = is_qry_row[:, None] & mask_n[None, :]
                qk = tl.where(valid, qk, float("-inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                # Guard against -inf - (-inf) = NaN on context rows in straddling blocks
                m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
                p = tl.math.exp2(qk - m_ij_safe[:, None])
                p = tl.where(valid, p, 0.0)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_ij_safe))

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=DOT_PRECISION)
                m_i = m_ij

        # Normalize & write directly to contiguous output
        out = (acc / l_i[:, None]).to(Out_ptr.dtype.element_ty)
        out_ptrs = (
            Out_ptr
            + pid_b * stride_ob
            + pid_h * stride_oh
            + offs_m[:, None] * stride_om
            + offs_d[None, :] * stride_od
        )
        tl.store(out_ptrs, out, mask=mask_m[:, None])


def _run_unified_triton(q, k, v, num_new_ctx, num_query_tokens, use_autotune=True):
    B, H, N_q_total, D = q.shape
    N_kv_total = k.shape[-2]
    N_ctx_total = N_kv_total - num_query_tokens

    if N_ctx_total == 0 and num_new_ctx == 0:
        with record_function("LPD::Attn_Query_Query"):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)

    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(D)
    dot_precision = "ieee" if q.dtype == torch.float32 else "tf32"

    if use_autotune:
        with record_function("LPD::Attn_Unified_Split_Triton"):
            grid = lambda META: (triton.cdiv(N_q_total, META["BLOCK_M"]), H, B)
            _unified_lpd_attn_kernel[grid](
                q, k, v, out,
                *q.stride(), *k.stride(), *v.stride(), *out.stride(),
                N_q_total=N_q_total,
                N_kv_total=N_kv_total,
                N_ctx_total=N_ctx_total,
                N_new_ctx=num_new_ctx,
                sm_scale=scale,
                HEAD_DIM=D,
                DOT_PRECISION=dot_precision,
            )
    else:
        # Bypass @triton.autotune via .fn using fixed tile/warp settings
        FIXED_BLOCK_M = 32
        FIXED_BLOCK_N = 64
        with record_function("LPD::Attn_Unified_Split_Triton_Fixed"):
            grid = (triton.cdiv(N_q_total, FIXED_BLOCK_M), H, B)
            _unified_lpd_attn_kernel.fn[grid](
                q, k, v, out,
                *q.stride(), *k.stride(), *v.stride(), *out.stride(),
                N_q_total=N_q_total,
                N_kv_total=N_kv_total,
                N_ctx_total=N_ctx_total,
                N_new_ctx=num_new_ctx,
                sm_scale=scale,
                HEAD_DIM=D,
                BLOCK_M=FIXED_BLOCK_M,
                BLOCK_N=FIXED_BLOCK_N,
                DOT_PRECISION=dot_precision,
                num_warps=4,
                num_stages=2,
            )
    return out


@register_attn("split_cq_qq_unified_fixed")
def split_context_query_unified_fixed_attn(
    q, k, v, attn_mask=None, dropout_p=0.0, num_new_ctx=None, num_query_tokens=None, **kwargs
):
    if not HAS_TRITON or not q.is_cuda or dropout_p > 0.0 or num_new_ctx is None or num_query_tokens is None:
        with _note_fallback("split_cq_qq_unified_fixed"):
            return baseline_attn(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)
    return _run_unified_triton(q, k, v, num_new_ctx, num_query_tokens, use_autotune=False)


@register_attn("split_cq_qq_unified")
def split_context_query_unified_attn(
    q, k, v, attn_mask=None, dropout_p=0.0, num_new_ctx=None, num_query_tokens=None, **kwargs
):
    if not HAS_TRITON or not q.is_cuda or dropout_p > 0.0 or num_new_ctx is None or num_query_tokens is None:
        with _note_fallback("split_cq_qq_unified"):
            return baseline_attn(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)
    return _run_unified_triton(q, k, v, num_new_ctx, num_query_tokens, use_autotune=True)


# Implementations dispatched by Attention.forward_inference. They own their cache writes;
# the registry entry is only the reader used when a variant delegates to the library path.
#   projection_separate / projection_fused: the controlled projection pair (one kernel each).
#   split_rows_triton, split_projection_control, query_only_fused: two kernels, one per row type.
QUERY_CACHE_IMPLS = ("indexed_control", "contiguous", "cached_triton",
                     "query_buffer", "query_buffer_triton", "fused_query",
                     "projection_separate", "projection_fused")
ABC_IMPLS = ("abc_projection_control", "abc_projection_scatter", "abc_projection_scatter_mask",
             "abc_query_mask", "abc_split_sdpa", "abc_hybrid")
FUSION_IMPLS = ("split_rows_triton", "split_projection_control", "query_only_fused", *ABC_IMPLS)
for _name in (*QUERY_CACHE_IMPLS, *FUSION_IMPLS):
    ATTN_REGISTRY[_name] = baseline_attn

# Names used in archived records.
LEGACY_NAMES = {"s54_separate": "projection_separate", "s54_query_fused": "projection_fused"}


@register_attn("sdpa_math")
def math_attn(q, k, v, attn_mask=None, dropout_p=0.0, **kwargs):
    """Joint SDPA restricted to PyTorch's math backend."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        return baseline_attn(q, k, v, attn_mask, dropout_p)


def buffer_attention(q, context_k, context_v, local_k, local_v, mask=None):
    """Portable correctness reference; never concatenate or cache local K/V.

    The FP32 score/probability buffers make this a reference, not a guaranteed
    speedup. The Triton backend streams the same two sources on chip.
    """
    scale = q.shape[-1] ** -0.5
    scores = torch.cat((q.float() @ context_k.float().transpose(-2, -1),
                        q.float() @ local_k.float().transpose(-2, -1)), dim=-1) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, -float("inf")) if mask.dtype == torch.bool else scores + mask
    probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    split = context_k.shape[-2]
    return (probs[..., :split] @ context_v.float()
            + probs[..., split:] @ local_v.float()).to(q.dtype)
