"""Stage ablations for fused projection and attention (the ``abc_`` implementations).

Each variant changes one stage: how Q/K/V are projected and written (A), how the LPD
mask is applied (B) or how attention is split into exact visibility groups (C).
``abc_hybrid`` dispatches each step shape to a policy chosen offline.
"""
import torch
from torch import nn
from torch.nn import functional as F

from mind_the_cache.attention.registry import ABC_IMPLS as ABC_VARIANTS


def policy_key(batch, n, start, nc):
    return f'{batch}:{n}:{start}:{nc}'


def prepare_weights(module, dtype):
    module.abc_weight = module.qkv.weight.detach().to(dtype=dtype).contiguous()
    module.abc_bias = (module.qkv.bias.detach().to(dtype=dtype).contiguous()
                       if module.qkv.bias is not None else None)
    module.abc_weight_version = module.qkv.weight._version


def verify_lpd_mask(mask, n, start, nc):
    """Setup/test check only; never synchronize to verify masks in timed calls."""
    if mask is None or mask.shape != (n, start+n):
        raise ValueError('Expected an explicit step mask')
    rows = torch.arange(n, device=mask.device)[:, None]
    cols = torch.arange(start+n, device=mask.device)[None, :]
    expected = (rows >= nc) | (cols < start+nc)
    if mask.dtype == torch.bool:
        matches = torch.equal(mask, expected)
    else:
        matches = torch.equal(mask, torch.zeros_like(mask).masked_fill(~expected, -float('inf')))
    if not matches:
        raise ValueError('Mask differs from the supported LPD visibility pattern')


def split_sdpa(q, k, v, nc):
    """Two exact visibility groups; each SDPA call is noncausal and unmasked."""
    nq = q.shape[-2] - nc
    if not 0 < nc < q.shape[-2] or k.shape[-2] < q.shape[-2]:
        raise ValueError('Invalid context/query counts')
    context = F.scaled_dot_product_attention(q[:, :, :nc], k[:, :, :-nq], v[:, :, :-nq], dropout_p=0.)
    query = F.scaled_dot_product_attention(q[:, :, nc:], k, v, dropout_p=0.)
    return torch.cat((context, query), dim=2)


def project_and_write(module, x, start, nc, impl):
    """Projection+cache-write stage, including casts and output allocations."""
    if impl.startswith('abc_projection_'):
        if not isinstance(module.q_norm, nn.Identity) or not isinstance(module.k_norm, nn.Identity):
            raise ValueError('Custom projection requires qk_norm=False')
        from mind_the_cache.attention.projection_scatter import project
        scatter = impl != 'abc_projection_control'
        q, k, v = project(module, x, start, nc, scatter)
        if not scatter:
            module.k_cache[:len(x), :, start:start+nc].copy_(k[:, :, :nc])
            module.v_cache[:len(x), :, start:start+nc].copy_(v[:, :, :nc])
        return q, k, v
    b, n, c = x.shape
    q, k, v = module.qkv(x).reshape(b, n, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = module.q_norm(q), module.k_norm(k)
    count = n if impl in ('abc_split_sdpa', 'contiguous', 'cached_triton') else nc
    module.k_cache[:b, :, start:start+count].copy_(k[:, :, :count])
    module.v_cache[:b, :, start:start+count].copy_(v[:, :, :count])
    return q, k, v


def attend(module, x, start, nc, mask, qkv, impl):
    if not getattr(module, 'lpd_mask_contract', False):
        raise ValueError('A/B/C experiments require a verified LPD mask contract')
    if impl == 'abc_split_sdpa':
        end = start+x.shape[1]
        return split_sdpa(qkv[0], module.k_cache[:len(x), :, :end], module.v_cache[:len(x), :, :end], nc)
    from mind_the_cache.attention.query_kernel import run_attention
    return run_attention(module, x, start, nc, mask, qkv,
        lpd_mask=impl in ('abc_query_mask', 'abc_projection_scatter_mask'),
        segmented=impl in ('abc_projection_scatter', 'abc_projection_scatter_mask'))


def forward(module, x, positions, mask, start, nc, nq, step_mask):
    impl = module.attn_impl
    if not getattr(module, 'lpd_mask_contract', False):
        raise ValueError('A/B/C experiments require a verified LPD mask contract')
    if impl == 'abc_hybrid':
        selected = getattr(module, 'hybrid_policy', {}).get(policy_key(len(x), x.shape[1], start, nc), 'contiguous')
        if selected not in (*ABC_VARIANTS[:-1], 'contiguous', 'query_buffer_triton', 'fused_query'):
            raise ValueError(f'Unsupported hybrid choice: {selected}')
        original_fn = module.attn_fn
        from mind_the_cache.attention.registry import get_attn_fn
        module.attn_impl, module.attn_fn = selected, get_attn_fn(selected)
        try:
            return module.forward_inference(x, positions, mask, nc, nq, cache_start=start)
        finally:
            module.attn_impl, module.attn_fn = impl, original_fn
    qkv = project_and_write(module, x, start, nc, impl)
    output = attend(module, x, start, nc, step_mask, qkv, impl)
    b, n, c = x.shape
    return module.proj_drop(module.proj(output.transpose(1, 2).reshape(b, n, c)))
