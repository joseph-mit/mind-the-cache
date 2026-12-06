"""LPD partial-fusion experiments using two independently configured row kernels.

All paths preserve the supplied mask, including additive masks. No inferred
causal mask or hidden fallback. Query-only fusion keeps context projection in
the library GEMM and projects ephemeral query Q/K/V inside attention.
"""
import torch
from torch import nn


def run_attention(*args, **kwargs):
    from mind_the_cache.attention.query_kernel import run_attention as kernel
    return kernel(*args, **kwargs)


def project(module, x):
    b, n, _ = x.shape
    q, k, v = module.qkv(x).reshape(b, n, 3, module.num_heads,
                                  module.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    return module.q_norm(q), module.k_norm(k), v


def forward(module, x, start, nc, mask):
    b, n, c = x.shape
    if not 0 < nc < n:
        raise ValueError('Partial fusion needs nonempty context and query rows')
    if not isinstance(module.q_norm, nn.Identity) or not isinstance(module.k_norm, nn.Identity):
        raise ValueError('Partial fusion experiments require identity Q/K normalization')
    if module.training or torch.is_grad_enabled():
        raise ValueError('Partial fusion is inference-only')
    mode = module.attn_impl
    # Context rows must not see temporary queries. Validate this property once
    # per mask/view/version. Keep arbitrary allowed prefix weights intact.
    if mask is None:
        raise ValueError('Partial fusion requires an explicit LPD-compatible mask')
    try:
        version = mask._version
    except RuntimeError:
        version = None
    key = (mask.data_ptr(), tuple(mask.shape), tuple(mask.stride()), version, nc)
    cached = getattr(module, '_partial_mask_checked', {})
    entry = cached.get(key)
    if version is None or entry is None:
        forbidden = mask[:nc, start + nc:]
        valid = not bool(forbidden.any()) if mask.dtype == torch.bool else bool(torch.isneginf(forbidden).all())
        if not valid:
            raise ValueError('Context rows cannot attend to temporary query K/V')
        if version is not None:
            cached[key] = mask  # retain storage so pointer reuse cannot validate a new tensor
            if len(cached) > 128:
                cached = {key: mask}
            module._partial_mask_checked = cached

    context_x, query_x = x[:, :nc], x[:, nc:]
    if mode == 'split_rows_triton':
        all_qkv = project(module, x)
        context = tuple(t[:, :, :nc] for t in all_qkv)
        query = tuple(t[:, :, nc:] for t in all_qkv)
    else:
        context = project(module, context_x)
        query = project(module, query_x) if mode == 'split_projection_control' else None
    module.k_cache[:b, :, start:start + nc].copy_(context[1])
    module.v_cache[:b, :, start:start + nc].copy_(context[2])

    original_config = getattr(module, 'kernel_config', (32, 4))
    collect = getattr(module, 'collect_kernel_resources', False)
    resources = {}
    try:
        module.kernel_config = getattr(module, 'context_kernel_config', original_config)
        context_out = run_attention(module, context_x, start, nc,
                                    mask[:nc, :start + nc], context)
        if collect:
            resources['context'] = dict(module.last_kernel_resources)
        module.kernel_config = getattr(module, 'query_kernel_config', original_config)
        query_out = run_attention(module, query_x, start + nc, 0, mask[nc:], query)
        if collect:
            resources['query'] = dict(module.last_kernel_resources)
            module.last_kernel_resources = resources
    finally:
        module.kernel_config = original_config
    output = torch.cat((context_out, query_out), dim=2)
    return module.proj_drop(module.proj(output.transpose(1, 2).reshape(b, n, c)))
