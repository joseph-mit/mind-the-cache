#!/usr/bin/env python3
"""
Attention & KV-cache readers for RandAR parallel decoding:
  - released        : Unmodified RandAR attention + full KV cache writes.
  - direct          : Exact released wqkv + 2D RoPE; writes only committed tokens to KV
                      cache and streams ephemeral next_query K/V directly.
  - fused           : Fused Triton QKV projection + 2D RoPE + causal online-softmax
                      attention for all current rows; writes only committed tokens to cache.
  - selective_fused : Exact released wqkv + 2D RoPE + KV cache write for committed tokens
                      (anything a later step will read), and fused Triton QKV + 2D RoPE +
                      online-softmax attention only for ephemeral next_query tokens.
"""

import contextlib
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

from RandAR.model.generate import sample
from RandAR.model.randar_gpt import batch_apply_rotary_emb
from RandAR.model.utils import calculate_num_query_tokens_for_parallel_decoding

# ==============================================================================
# Triton Kernel: Fused QKV Projection + 2D RoPE + Causal Online Softmax
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _randar_fused_qkv_rope_attn_kernel(
        X,
        W,
        Freqs,
        KC,
        VC,
        Out,
        N: tl.constexpr,
        C: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        START,
        NC: tl.constexpr,
        ROW_OFFSET: tl.constexpr,
        WRITE_CACHE: tl.constexpr,
        XB,
        XN,
        FB,
        FN,
        FD,
        KCB,
        KCH,
        KCN,
        VCB,
        VCH,
        VCN,
        OB,
        OH,
        ON,
        M: tl.constexpr,
        T: tl.constexpr,
    ):
        """
        Projects rows [ROW_OFFSET, N) from X via W, applies 2D RoPE from Freqs,
        optionally writes rows < NC into KC/VC at START + r, and computes causal
        online-softmax attention over cached [0, START) and current [ROW_OFFSET, N).
        """
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)

        r_local = tl.arange(0, M)
        r = ROW_OFFSET + r_local
        r64 = r.to(tl.int64)
        row_ok = r < N

        d = tl.arange(0, D)
        d64 = d.to(tl.int64)
        is_odd = (d % 2) == 1

        # 1. Fused V linear projection for rows [ROW_OFFSET, N)
        av = tl.zeros((M, D), dtype=tl.float32)

        for base in range(tl.cdiv(C, 32)):
            c = base * 32 + tl.arange(0, 32)
            c64 = c.to(tl.int64)
            x_tile = tl.load(
                X + b * XB + r64[:, None] * XN + c64[None, :],
                mask=row_ok[:, None] & (c[None, :] < C),
                other=0.0,
            )
            wp = (h * D + d64[None, :]) * C + c64[:, None]
            wv = tl.load(W + 2 * C * C + wp, mask=c[:, None] < C, other=0.0).to(x_tile.dtype)
            av += tl.dot(x_tile, wv)

        # 2. Apply 2D RoPE in FP32 (matching batch_apply_rotary_emb)

        # Swap even/odd elements via gather from temporary register-backed logic
        # Using two half-loads for even/odd indices cleanly avoids cross-lane shuffles
        d_half = tl.arange(0, D // 2)
        d_half64 = d_half.to(tl.int64)
        f_ptr = Freqs + b * FB + r64[:, None] * FN + d_half64[None, :] * FD
        c_h = tl.load(f_ptr, mask=row_ok[:, None], other=1.0).to(tl.float32)
        s_h = tl.load(f_ptr + 1, mask=row_ok[:, None], other=0.0).to(tl.float32)

        # Re-accumulate even and odd halves directly for exact paired rotation
        aq_e = tl.zeros((M, D // 2), dtype=tl.float32)
        aq_o = tl.zeros((M, D // 2), dtype=tl.float32)
        ak_e = tl.zeros((M, D // 2), dtype=tl.float32)
        ak_o = tl.zeros((M, D // 2), dtype=tl.float32)
        for base in range(tl.cdiv(C, 32)):
            c = base * 32 + tl.arange(0, 32)
            c64 = c.to(tl.int64)
            x_tile = tl.load(
                X + b * XB + r64[:, None] * XN + c64[None, :],
                mask=row_ok[:, None] & (c[None, :] < C),
                other=0.0,
            )
            wp_e = (h * D + (2 * d_half64)[None, :]) * C + c64[:, None]
            wp_o = (h * D + (2 * d_half64 + 1)[None, :]) * C + c64[:, None]
            aq_e += tl.dot(x_tile, tl.load(W + wp_e, mask=c[:, None] < C, other=0.0).to(x_tile.dtype))
            aq_o += tl.dot(x_tile, tl.load(W + wp_o, mask=c[:, None] < C, other=0.0).to(x_tile.dtype))
            ak_e += tl.dot(x_tile, tl.load(W + C * C + wp_e, mask=c[:, None] < C, other=0.0).to(x_tile.dtype))
            ak_o += tl.dot(x_tile, tl.load(W + C * C + wp_o, mask=c[:, None] < C, other=0.0).to(x_tile.dtype))

        rq_e = aq_e * c_h - aq_o * s_h
        rq_o = aq_o * c_h + aq_e * s_h
        rk_e = ak_e * c_h - ak_o * s_h
        rk_o = ak_o * c_h + ak_e * s_h

        # Interleave even/odd back into [M, D]
        q_rot = tl.where(
            is_odd[None, :],
            tl.broadcast_to(tl.reshape(rq_o, (M, D // 2, 1)), (M, D // 2, 2)).reshape(M, D),
            tl.broadcast_to(tl.reshape(rq_e, (M, D // 2, 1)), (M, D // 2, 2)).reshape(M, D),
        )
        k_rot = tl.where(
            is_odd[None, :],
            tl.broadcast_to(tl.reshape(rk_o, (M, D // 2, 1)), (M, D // 2, 2)).reshape(M, D),
            tl.broadcast_to(tl.reshape(rk_e, (M, D // 2, 1)), (M, D // 2, 2)).reshape(M, D),
        )

        q = tl.where(row_ok[:, None], q_rot, 0.0).to(X.dtype.element_ty)
        k = tl.where(row_ok[:, None], k_rot, 0.0).to(X.dtype.element_ty)
        v = tl.where(row_ok[:, None], av, 0.0).to(X.dtype.element_ty)

        if WRITE_CACHE:
            write_mask = row_ok[:, None] & (r[:, None] < NC)
            tl.store(KC + b * KCB + h * KCH + (START + r64[:, None]) * KCN + d64[None, :], k, mask=write_mask)
            tl.store(VC + b * VCB + h * VCH + (START + r64[:, None]) * VCN + d64[None, :], v, mask=write_mask)

        # 3. Online softmax over cached prefix [0, START + ROW_OFFSET)
        PREFIX_LEN = START + ROW_OFFSET
        maximum = tl.full((M,), -float("inf"), tl.float32)
        denominator = tl.zeros((M,), tl.float32)
        output = tl.zeros((M, D), tl.float32)
        scale = D**-0.5

        kc_base = KC + b * KCB + h * KCH
        vc_base = VC + b * VCB + h * VCH

        for base in range(tl.cdiv(PREFIX_LEN, T)):
            cols = base * T + tl.arange(0, T)
            cols64 = cols.to(tl.int64)
            col_ok = cols < PREFIX_LEN
            ck = tl.load(kc_base + cols64[:, None] * KCN + d64[None, :], mask=col_ok[:, None], other=0.0).to(q.dtype)
            cv = tl.load(vc_base + cols64[:, None] * VCN + d64[None, :], mask=col_ok[:, None], other=0.0).to(q.dtype)
            scores = tl.dot(q, tl.trans(ck)) * scale
            scores = tl.where(row_ok[:, None] & col_ok[None, :], scores, -float("inf"))

            new_max = tl.maximum(maximum, tl.max(scores, axis=1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp(maximum - safe_max)
            p = tl.exp(scores - safe_max[:, None])
            output = output * alpha[:, None] + tl.dot(p.to(cv.dtype), cv)
            denominator = denominator * alpha + tl.sum(p, axis=1)
            maximum = new_max

        # 4. Online softmax over current active tile [ROW_OFFSET, N) with causal mask
        scores_cur = tl.dot(q, tl.trans(k)) * scale
        causal_ok = row_ok[:, None] & row_ok[None, :] & (r[None, :] <= r[:, None])
        scores_cur = tl.where(causal_ok, scores_cur, -float("inf"))

        new_max = tl.maximum(maximum, tl.max(scores_cur, axis=1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp(maximum - safe_max)
        p_cur = tl.exp(scores_cur - safe_max[:, None])
        output = output * alpha[:, None] + tl.dot(p_cur.to(v.dtype), v)
        denominator = denominator * alpha + tl.sum(p_cur, axis=1)

        output = output / tl.where(denominator > 0.0, denominator, 1.0)[:, None]
        tl.store(
            Out + b * OB + h * OH + r_local.to(tl.int64)[:, None] * ON + d64[None, :],
            output.to(Out.dtype.element_ty),
            mask=row_ok[:, None],
        )


def _launch_randar_triton(
    attn_mod,
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    start_pos: int,
    n_ctx: int,
    row_offset: int,
    write_cache: bool,
) -> torch.Tensor:
    """Runs fused QKV + 2D RoPE + causal attention on rows [row_offset, N)."""
    bsz, n, c = x.shape
    h, d = attn_mod.n_head, attn_mod.head_dim
    n_rows = n - row_offset
    out = torch.empty((bsz, h, n_rows, d), device=x.device, dtype=x.dtype)
    m = max(16, triton.next_power_of_2(n_rows))
    tile = 32
    k_cache = attn_mod.kv_cache.k_cache[:bsz]
    v_cache = attn_mod.kv_cache.v_cache[:bsz]

    _randar_fused_qkv_rope_attn_kernel[(bsz, h)](
        x,
        attn_mod.wqkv.weight,
        freqs_cis,
        k_cache,
        v_cache,
        out,
        n,
        c,
        h,
        d,
        start_pos,
        n_ctx,
        row_offset,
        write_cache,
        x.stride(0),
        x.stride(1),
        freqs_cis.stride(0),
        freqs_cis.stride(1),
        freqs_cis.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        M=m,
        T=tile,
        num_warps=4,
        num_stages=1,
    )
    return out


# ==============================================================================
# Portable PyTorch Reference Implementations (CPU/CUDA Fallback & Direct Reader)
# ==============================================================================


def _randar_direct_attention(
    attn_mod,
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    input_pos: torch.Tensor,
    mask: Optional[torch.Tensor],
    num_committed: int,
) -> torch.Tensor:
    """
    Exact released wqkv + 2D RoPE, writing ONLY committed tokens [:num_committed]
    into kv_cache and streaming ephemeral query K/V [num_committed:] without cache writes.
    """
    bsz, seqlen, _ = x.shape
    kv_size = attn_mod.n_kv_head * attn_mod.head_dim
    xq, xk, xv = attn_mod.wqkv(x).split([attn_mod.dim, kv_size, kv_size], dim=-1)
    xq = xq.view(bsz, seqlen, attn_mod.n_head, attn_mod.head_dim)
    xk = xk.view(bsz, seqlen, attn_mod.n_kv_head, attn_mod.head_dim)
    xv = xv.view(bsz, seqlen, attn_mod.n_kv_head, attn_mod.head_dim)

    xq = batch_apply_rotary_emb(xq, freqs_cis).transpose(1, 2)
    xk = batch_apply_rotary_emb(xk, freqs_cis).transpose(1, 2)
    xv = xv.transpose(1, 2)

    start_pos = int(input_pos[0].item())
    ctx_end = start_pos + num_committed
    if num_committed > 0:
        attn_mod.kv_cache.k_cache[:bsz, :, start_pos:ctx_end] = xk[:, :, :num_committed]
        attn_mod.kv_cache.v_cache[:bsz, :, start_pos:ctx_end] = xv[:, :, :num_committed]

    k_ctx = attn_mod.kv_cache.k_cache[:bsz, :, :ctx_end]
    v_ctx = attn_mod.kv_cache.v_cache[:bsz, :, :ctx_end]
    if num_committed < seqlen:
        keys = torch.cat([k_ctx, xk[:, :, num_committed:]], dim=2)
        values = torch.cat([v_ctx, xv[:, :, num_committed:]], dim=2)
    else:
        keys, values = k_ctx, v_ctx

    keys = keys.repeat_interleave(attn_mod.n_head // attn_mod.n_kv_head, dim=1)
    values = values.repeat_interleave(attn_mod.n_head // attn_mod.n_kv_head, dim=1)

    max_pos = start_pos + seqlen
    step_mask = mask[:, :, :, :max_pos] if mask is not None else None
    out = F.scaled_dot_product_attention(
        xq,
        keys,
        values,
        attn_mask=step_mask,
        is_causal=(step_mask is None),
        dropout_p=0.0,
    )
    out = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn_mod.dim)
    return attn_mod.resid_dropout(attn_mod.wo(out))


def _randar_selective_fused_attention(
    attn_mod,
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    input_pos: torch.Tensor,
    mask: Optional[torch.Tensor],
    num_committed: int,
) -> torch.Tensor:
    """
    Computes anything a later step will read (rows [:num_committed]) identically to
    released RandAR, and fuses projection + 2D RoPE + attention only on temporary
    query rows [num_committed:].
    """
    bsz, seqlen, _ = x.shape
    start_pos = int(input_pos[0].item())
    ctx_end = start_pos + num_committed

    # 1. Exact released path for committed context tokens [:num_committed]
    if num_committed > 0:
        kv_size = attn_mod.n_kv_head * attn_mod.head_dim
        cq, ck, cv = attn_mod.wqkv(x[:, :num_committed]).split([attn_mod.dim, kv_size, kv_size], dim=-1)
        cq = batch_apply_rotary_emb(
            cq.view(bsz, num_committed, attn_mod.n_head, attn_mod.head_dim),
            freqs_cis[:, :num_committed],
        ).transpose(1, 2)
        ck = batch_apply_rotary_emb(
            ck.view(bsz, num_committed, attn_mod.n_kv_head, attn_mod.head_dim),
            freqs_cis[:, :num_committed],
        ).transpose(1, 2)
        cv = cv.view(bsz, num_committed, attn_mod.n_kv_head, attn_mod.head_dim).transpose(1, 2)

        attn_mod.kv_cache.k_cache[:bsz, :, start_pos:ctx_end] = ck
        attn_mod.kv_cache.v_cache[:bsz, :, start_pos:ctx_end] = cv

        k_ctx = attn_mod.kv_cache.k_cache[:bsz, :, :ctx_end].repeat_interleave(
            attn_mod.n_head // attn_mod.n_kv_head, dim=1
        )
        v_ctx = attn_mod.kv_cache.v_cache[:bsz, :, :ctx_end].repeat_interleave(
            attn_mod.n_head // attn_mod.n_kv_head, dim=1
        )
        ctx_mask = mask[:, :, :num_committed, :ctx_end] if mask is not None else None
        out_ctx = F.scaled_dot_product_attention(
            cq,
            k_ctx,
            v_ctx,
            attn_mask=ctx_mask,
            is_causal=(ctx_mask is None),
            dropout_p=0.0,
        )
    else:
        out_ctx = None

    # 2. Fused Triton kernel for temporary query tokens [num_committed:]
    num_qry = seqlen - num_committed
    if num_qry > 0:
        can_triton = (
            HAS_TRITON
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and attn_mod.head_dim == 64
            and attn_mod.n_head == attn_mod.n_kv_head
            and num_qry <= 128
        )
        if can_triton:
            out_qry = _launch_randar_triton(
                attn_mod,
                x,
                freqs_cis,
                start_pos=start_pos,
                n_ctx=num_committed,
                row_offset=num_committed,
                write_cache=False,
            )
        else:
            # Portable exact-math fallback on CPU or FP32
            return _randar_direct_attention(attn_mod, x, freqs_cis, input_pos, mask, num_committed)
    else:
        out_qry = None

    if out_ctx is not None and out_qry is not None:
        out = torch.cat([out_ctx, out_qry], dim=2)
    else:
        out = out_ctx if out_ctx is not None else out_qry

    out = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn_mod.dim)
    return attn_mod.resid_dropout(attn_mod.wo(out))


def _randar_full_fused_attention(
    attn_mod,
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    input_pos: torch.Tensor,
    mask: Optional[torch.Tensor],
    num_committed: int,
) -> torch.Tensor:
    """Full fused QKV + 2D RoPE + causal online-softmax across all current rows."""
    bsz, seqlen, _ = x.shape
    start_pos = int(input_pos[0].item())
    can_triton = (
        HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and attn_mod.head_dim == 64
        and attn_mod.n_head == attn_mod.n_kv_head
        and seqlen <= 128
    )
    if not can_triton:
        return _randar_direct_attention(attn_mod, x, freqs_cis, input_pos, mask, num_committed)

    out = _launch_randar_triton(
        attn_mod,
        x,
        freqs_cis,
        start_pos=start_pos,
        n_ctx=num_committed,
        row_offset=0,
        write_cache=True,
    )
    out = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn_mod.dim)
    return attn_mod.resid_dropout(attn_mod.wo(out))


# ==============================================================================
# RandAR Generation Driver with Replay Hooks & Reader Modes
# ==============================================================================


@contextlib.contextmanager
def use_randar_reader(model, mode: str):
    """Temporarily patches RandAR layers to use `released`, `direct`, `fused`, or `selective_fused`."""
    assert mode in ("released", "direct", "fused", "selective_fused"), f"Unknown RandAR mode: {mode}"
    if mode == "released":
        yield
        return

    orig_forwards = []
    for layer in model.layers:
        attn = layer.attention
        orig_forwards.append((attn, attn.forward))

        def _make_fwd(a):
            def _fwd(x, freqs_cis=None, input_pos=None, mask=None):
                num_committed = getattr(a, "_num_committed", x.shape[1])
                # In RandAR, the first query token (pos_inst_{lo}) remains in kv_cache
                # at start_pos + num_committed for all future steps; only the trailing
                # (K - 1) position instructions are overwritten on the next step.
                num_cache_write = min(x.shape[1], num_committed + 1)
                if mode == "direct":
                    return _randar_direct_attention(a, x, freqs_cis, input_pos, mask, num_cache_write)
                if mode == "selective_fused":
                    return _randar_selective_fused_attention(a, x, freqs_cis, input_pos, mask, num_cache_write)
                return _randar_full_fused_attention(a, x, freqs_cis, input_pos, mask, num_cache_write)

            return _fwd

        attn.forward = _make_fwd(attn)

    try:
        yield
    finally:
        for attn, orig in orig_forwards:
            attn.forward = orig


@torch.no_grad()
def randar_generate_with_hooks(
    model,
    cond: torch.Tensor,
    token_order: torch.Tensor,
    mode: str = "released",
    cfg_scales: Tuple[float, float] = (1.0, 4.0),
    num_inference_steps: int = 88,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    forced_tokens: Optional[torch.Tensor] = None,
    step_hook=None,
    cache_hook=None,
) -> torch.Tensor:
    """
    Deterministic RandAR parallel decoding matching RandARTransformer.generate()
    with per-step committed/temporary row counts and replay hooks.
    """
    bs = cond.shape[0]
    assert token_order.shape == (bs, model.block_size)
    result_indices = torch.zeros((bs, model.block_size), dtype=torch.long, device=cond.device)
    forced_ordered = (
        torch.gather(forced_tokens.unsqueeze(-1), 1, token_order.unsqueeze(-1)).squeeze(-1)
        if forced_tokens is not None
        else None
    )

    position_instruction_tokens = model.get_position_instruction_tokens(token_order)
    img_token_freq_cis = model.freqs_cis[model.cls_token_num :].clone().to(token_order.device)[token_order]

    use_cfg = cfg_scales[-1] > 1.0
    if use_cfg:
        cond_null = torch.ones_like(cond) * model.num_classes
        cond_combined = torch.cat([cond, cond_null])
        img_token_freq_cis = torch.cat([img_token_freq_cis, img_token_freq_cis])
        position_instruction_tokens = torch.cat([position_instruction_tokens, position_instruction_tokens])
        bs_eff = bs * 2
    else:
        cond_combined = cond
        bs_eff = bs

    cond_combined_tokens = model.cls_embedding(cond_combined, train=False)
    max_seq_len = cond_combined_tokens.shape[1] + model.block_size * 2
    with torch.device(cond.device):
        model.setup_caches(max_batch_size=bs_eff, max_seq_length=max_seq_len, dtype=cond_combined_tokens.dtype)

    if num_inference_steps == -1:
        num_inference_steps = model.block_size

    cur_inference_step = 0
    num_query_token_cur_step = 1
    query_token_idx_cur_step = 0
    num_committed_cur_step = cond_combined_tokens.shape[1]

    x = torch.cat(
        [
            cond_combined_tokens,
            position_instruction_tokens[:, :num_query_token_cur_step],
        ],
        dim=1,
    )
    cur_freqs_cis = torch.cat(
        [
            model.freqs_cis[: model.cls_token_num].unsqueeze(0).repeat(bs_eff, 1, 1, 1),
            img_token_freq_cis[:, :num_query_token_cur_step],
        ],
        dim=1,
    )
    input_pos = torch.arange(0, x.shape[1], device=cond.device)

    with use_randar_reader(model, mode):
        while (
            query_token_idx_cur_step <= model.block_size - num_query_token_cur_step
            and query_token_idx_cur_step <= model.block_size - 1
        ):
            for layer in model.layers:
                layer.attention._num_committed = num_committed_cur_step

            logits = model.forward_inference(x, cur_freqs_cis, input_pos)
            raw_logits = logits[:, -num_query_token_cur_step:]

            if use_cfg:
                cur_cfg_scale = (
                    cfg_scales[0] + (cfg_scales[-1] - cfg_scales[0]) * query_token_idx_cur_step / model.block_size
                )
                cond_logits, uncond_logits = torch.chunk(raw_logits, 2, dim=0)
                guided_logits = uncond_logits + cur_cfg_scale * (cond_logits - uncond_logits)
            else:
                guided_logits = raw_logits

            if step_hook is not None:
                step_hook(cur_inference_step, guided_logits, raw_logits)

            lo = query_token_idx_cur_step
            hi = query_token_idx_cur_step + num_query_token_cur_step
            if forced_ordered is not None:
                indices = forced_ordered[:, lo:hi]
            else:
                indices = torch.zeros((bs, num_query_token_cur_step), dtype=torch.long, device=cond.device)
                for i in range(num_query_token_cur_step):
                    indices[:, i : i + 1] = sample(
                        guided_logits[:, i : i + 1], temperature=temperature, top_k=top_k, top_p=top_p
                    )[0]

            result_indices[:, lo:hi] = indices.clone()
            img_tokens = model.tok_embeddings(indices)
            if use_cfg:
                img_tokens = torch.cat([img_tokens, img_tokens], dim=0)

            cur_inference_step += 1
            num_query_token_next_step = calculate_num_query_tokens_for_parallel_decoding(
                cur_inference_step,
                num_inference_steps,
                model.block_size,
                query_token_idx_cur_step,
                num_query_token_cur_step,
            )

            next_len = 2 * num_query_token_cur_step - 1 + num_query_token_next_step
            x = torch.zeros((bs_eff, next_len, model.dim), dtype=x.dtype, device=cond.device)
            x[:, :1] = img_tokens[:, :1]
            x[:, 1 : 2 * num_query_token_cur_step - 1][:, ::2] = position_instruction_tokens[:, lo + 1 : hi]
            x[:, 1 : 2 * num_query_token_cur_step - 1][:, 1::2] = img_tokens[:, 1:num_query_token_cur_step]
            query_token_idx_next_step = hi
            x[:, 2 * num_query_token_cur_step - 1 :] = position_instruction_tokens[
                :, query_token_idx_next_step : query_token_idx_next_step + num_query_token_next_step
            ]

            cur_freqs_cis = torch.zeros(
                (bs_eff, next_len, *model.freqs_cis.shape[-2:]),
                dtype=cur_freqs_cis.dtype,
                device=cond.device,
            )
            cur_freqs_cis[:, :1] = img_token_freq_cis[:, lo : lo + 1]
            cur_query_freq_cis = img_token_freq_cis[:, lo + 1 : hi]
            cur_freqs_cis[:, 1 : 2 * num_query_token_cur_step - 1][:, ::2] = cur_query_freq_cis
            cur_freqs_cis[:, 1 : 2 * num_query_token_cur_step - 1][:, 1::2] = cur_query_freq_cis
            cur_freqs_cis[:, 2 * num_query_token_cur_step - 1 :] = img_token_freq_cis[
                :, query_token_idx_next_step : query_token_idx_next_step + num_query_token_next_step
            ]

            query_token_idx_cur_step = query_token_idx_next_step
            if query_token_idx_cur_step > model.block_size:
                break

            last_input_pos = input_pos[input_pos.shape[0] - num_query_token_cur_step]
            input_pos = torch.arange(next_len, device=cond.device, dtype=torch.long) + last_input_pos + 1
            num_committed_cur_step = 2 * num_query_token_cur_step - 1
            num_query_token_cur_step = num_query_token_next_step

    if cache_hook is not None:
        committed_end = cond_combined_tokens.shape[1] + 2 * model.block_size - 1
        cache_hook(model, committed_end)

    model.remove_caches()
    reverse_permutation = torch.argsort(token_order, dim=-1).long().unsqueeze(-1)
    return torch.gather(result_indices.unsqueeze(-1), 1, reverse_permutation).squeeze(-1)
