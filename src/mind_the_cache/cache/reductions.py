"""Inference-only reductions of the first and last blocks.

The first-block reductions share work between the two guidance branches, whose inputs
agree everywhere except the class row. K/V storage stays duplicated for both branches.
The last-block reductions skip work whose result is discarded: context-row queries,
their output projection and their MLP.
"""

import torch
import torch.nn.functional as F
from torch.profiler import record_function


def project_shared(attn, x, step, batch, verify=False):
    """Share non-class QKV projection across CFG branches when inputs agree."""
    first = step.past == 0 if hasattr(step, "past") else bool(step == 0)
    start = int(first)
    if x.shape[0] != 2 * batch:
        raise ValueError("Shared projection requires exactly two guidance branches")
    if verify and not torch.equal(x[:batch, start:], x[batch:, start:]):
        raise ValueError("Guidance histories/orders do not share first-block non-class inputs")
    shared = attn.qkv(x[:batch, start:])
    duplicated = torch.cat((shared, shared), dim=0)
    if first:
        return torch.cat((attn.qkv(x[:, :1]), duplicated), dim=1)
    return duplicated


def merge_class_attention(q, class_k, class_v, shared_k, shared_v, mask=None):
    """q has 2B rows; shared K/V have B rows; class K/V retain both branches."""
    batch = shared_k.shape[0]
    scale = q.shape[-1] ** -0.5
    if shared_k.shape[-2]:
        scores = (q[:batch].float() @ shared_k.float().transpose(-1, -2)) * scale
        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, -torch.inf)
            else:
                scores = scores + mask
        z = scores.logsumexp(-1, keepdim=True)
        safe_z = torch.where(torch.isfinite(z), z, 0.0)
        probs = torch.exp(scores - safe_z).to(shared_v.dtype)
        u = (probs @ shared_v).float()
    else:
        z = q.new_full((*q[:batch].shape[:-1], 1), -torch.inf, dtype=torch.float32)
        u = torch.zeros_like(q[:batch], dtype=torch.float32)

    z = torch.cat((z, z), dim=0)
    u = torch.cat((u, u), dim=0)
    a = (q.float() * class_k.float()).sum(-1, keepdim=True) * scale
    total = torch.logaddexp(z, a)
    out = torch.exp(z - total) * u + torch.exp(a - total) * class_v.float()
    return out.to(q.dtype)


def shared_attention(q, k, v, step, mask, batch, query_only=False):
    is_first = step.past == 0 if hasattr(step, "past") else bool(step == 0)
    start = step.added if query_only else int(is_first)
    sub_mask = mask[start:, 1:] if mask is not None else None
    output = merge_class_attention(
        q[:, :, start:],
        k[:, :, :1],
        v[:, :, :1],
        k[:batch, :, 1:],
        v[:batch, :, 1:],
        sub_mask,
    )
    if is_first and not query_only:
        # The class row has one visible key, so its attention output is its own V.
        output = torch.cat((v[:, :, :1], output), dim=2)
    return output


def last_block_forward(block):
    """Query-only final block for a standalone model that owns its KV cache.

    Context rows are projected to K/V and written to the block's own cache, because later
    steps read them. Their queries, output projection and MLP are skipped. Returns only
    the query rows. For a cache installed by :func:`mind_the_cache.cache.harness.install`,
    use :func:`scheduled_last_block` instead.
    """
    attn = block.attn

    def forward(x, input_pos, attn_mask=None, num_new_ctx=None, num_query_tokens=None, cache_start=None):
        B, N, C = x.shape
        if num_query_tokens is None or not 0 < num_query_tokens <= N:
            raise ValueError("Final-block reduction requires an explicit query count")

        n_ctx = N - num_query_tokens
        if num_new_ctx is not None and num_new_ctx != n_ctx:
            raise ValueError(f"Expected num_new_ctx={n_ctx}, got {num_new_ctx}")

        x_norm = block.norm1(x)
        x_qry_norm = x_norm[:, n_ctx:]

        with record_function("LPD::Attn_QKV_Proj"):
            w_q, w_kv = attn.qkv.weight.split([C, 2 * C], dim=0)
            if attn.qkv.bias is not None:
                b_q, b_kv = attn.qkv.bias.split([C, 2 * C], dim=0)
            else:
                b_q, b_kv = None, None

            q_qry = (
                F.linear(x_qry_norm, w_q, b_q)
                .reshape(B, num_query_tokens, attn.num_heads, attn.head_dim)
                .transpose(1, 2)
            )
            kv = (
                F.linear(x_norm, w_kv, b_kv)
                .reshape(B, N, 2, attn.num_heads, attn.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            k_new, v_new = kv.unbind(0)
            q_qry, k_new = attn.q_norm(q_qry), attn.k_norm(k_new)

        if attn.k_cache is None:
            raise RuntimeError("The final-block reduction needs the model's KV cache to be enabled")
        if cache_start is not None:
            start_pos, end_pos = cache_start, cache_start + N
        else:
            start_pos = int(input_pos[0].item())
            end_pos = int(input_pos[-1].item()) + 1

        with record_function("LPD::Attn_KVCache_Update"):
            if n_ctx > 0:
                attn.k_cache[:, :, start_pos : start_pos + n_ctx] = k_new[:, :, :n_ctx]
                attn.v_cache[:, :, start_pos : start_pos + n_ctx] = v_new[:, :, :n_ctx]
            if start_pos > 0:
                k_all = torch.cat([attn.k_cache[:, :, :start_pos], k_new], dim=2)
                v_all = torch.cat([attn.v_cache[:, :, :start_pos], v_new], dim=2)
            else:
                k_all = k_new
                v_all = v_new

        step_mask = (
            attn_mask[start_pos + n_ctx : end_pos, :end_pos]
            if attn_mask is not None
            else None
        )

        with record_function("LPD::Attention_SDPA_Core"):
            out = attn.attn_fn(
                q_qry,
                k_all,
                v_all,
                attn_mask=step_mask,
                dropout_p=0.0,
                num_new_ctx=0,
                num_query_tokens=num_query_tokens,
            )

        with record_function("LPD::Attn_Out_Proj"):
            out = out.transpose(1, 2).reshape(B, num_query_tokens, C)
            out = attn.proj(out)
            out = attn.proj_drop(out)

        x_qry = x[:, n_ctx:] + block.drop_path1(block.ls1(out))
        return x_qry + block.drop_path2(block.ls2(block.mlp(block.norm2(x_qry))))

    return forward


def scheduled_last_block(block):
    """Final block that keeps only query rows, reading and writing the installed cache.

    The block's own ``forward_inference`` (as replaced by ``install``) advances the request
    cursor once and performs the cache writes; only the rows after attention are reduced.
    """
    def forward(x, input_pos, attn_mask=None, num_new_ctx=None, num_query_tokens=None, cache_start=None):
        if num_query_tokens is None or not 0 < num_query_tokens <= x.shape[1]:
            raise ValueError("Final-block reduction requires an explicit query count")
        attention = block.attn.forward_inference(
            block.norm1(x), input_pos, attn_mask, num_new_ctx, num_query_tokens, cache_start=cache_start
        )
        x = x[:, -num_query_tokens:] + block.drop_path1(block.ls1(attention))
        return x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))

    return forward
