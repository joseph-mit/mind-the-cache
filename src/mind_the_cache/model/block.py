"""Transformer block with scheduled KV-cache inference.

Adapted from https://github.com/mit-han-lab/lpd (MIT License, Copyright (c) 2025 MIT HAN Lab).
Every inference step receives two kinds of rows: ``num_new_ctx`` context rows that stay in
the cache, followed by ``num_query_tokens`` position queries that are discarded after the
step. ``cache_start`` is the host-side number of rows already committed.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.jit import Final
from torch.profiler import record_function
from timm.layers import DropPath, Mlp, use_fused_attn

from mind_the_cache.attention.registry import (
    FUSION_IMPLS, QUERY_CACHE_IMPLS, buffer_attention, get_attn_fn,
)

CACHE_LAYOUTS = ("indexed", "consecutive", "direct_query")


class Attention(nn.Module):
    fused_attn: Final[bool]

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
            attn_impl: str = "baseline",
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()
        self.attn_impl = attn_impl
        self.attn_fn = get_attn_fn(attn_impl)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # How the library path addresses the cache; the query-cache implementations
        # own their write policy and ignore this setting.
        self.cache_layout = "indexed"
        # Optional observer: capture_qkv_fn(q, k, v, step_mask, num_new_ctx, num_query_tokens).
        self.capture_qkv_fn = None
        self.kv_cache = False
        self.k_cache = None
        self.v_cache = None

    def set_attn_impl(self, attn_impl: str) -> None:
        self.attn_fn = get_attn_fn(attn_impl)
        self.attn_impl = attn_impl

    def enable_kv_cache(self, bs, max_seq_len, device, dtype):
        self.kv_cache = True
        self.k_cache = torch.zeros((bs, self.num_heads, max_seq_len, self.head_dim), device=device, dtype=dtype)
        self.v_cache = torch.zeros((bs, self.num_heads, max_seq_len, self.head_dim), device=device, dtype=dtype)

    def disable_kv_cache(self):
        self.kv_cache = False
        self.k_cache = None
        self.v_cache = None

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

    def project(self, rows: torch.Tensor):
        """Return per-head Q, K, V for ``rows`` of shape [batch, tokens, width]."""
        b, n, _ = rows.shape
        q, k, v = self.qkv(rows).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        return self.q_norm(q), self.k_norm(k), v

    def scheduled_rows(self, x, input_pos, attn_mask, num_new_ctx, num_query_tokens, cache_start):
        """Validate one step's metadata and return ``(cache_start, step_mask)``.

        Without ``cache_start`` the positions are read back from ``input_pos``, which
        synchronizes the GPU; the decoder always passes the host offset instead.
        """
        B, N, _ = x.shape
        if cache_start is None:
            positions = input_pos.detach().cpu().tolist()
            if not positions or positions != list(range(positions[0], positions[0] + N)):
                raise ValueError("Optimized attention requires consecutive input_pos")
            cache_start = positions[0]
        if not isinstance(cache_start, int) or cache_start < 0:
            raise ValueError("cache_start must be a nonnegative host integer")
        end = cache_start + N
        if self.k_cache is None:
            raise RuntimeError("Enable the KV cache before scheduled inference")
        if end > self.k_cache.shape[2] or B > self.k_cache.shape[0]:
            raise ValueError("KV cache capacity exceeded")
        if num_new_ctx is None or num_query_tokens is None or num_new_ctx + num_query_tokens != N:
            raise ValueError("Expected [new context, temporary query] token counts")
        if min(num_new_ctx, num_query_tokens) < 0:
            raise ValueError("Token counts must be nonnegative")
        step_mask = attn_mask[cache_start:end, :end] if attn_mask is not None else None
        return cache_start, step_mask

    def forward_inference(
        self,
        x: torch.Tensor,
        input_pos: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        num_new_ctx: Optional[int] = None,
        num_query_tokens: Optional[int] = None,
        cache_start: Optional[int] = None,
    ) -> torch.Tensor:
        if self.attn_impl in FUSION_IMPLS:
            return self._forward_fusion(x, input_pos, attn_mask, num_new_ctx, num_query_tokens, cache_start)
        if self.attn_impl in QUERY_CACHE_IMPLS:
            return self._forward_query_cache(x, input_pos, attn_mask, num_new_ctx, num_query_tokens, cache_start)
        B, N, C = x.shape

        with record_function("LPD::Attn_QKV_Proj"):
            q, k, v = self.project(x)

        if cache_start is not None:
            start_pos, end_pos = cache_start, cache_start + N
        else:
            start_pos = int(input_pos[0].item())
            end_pos = int(input_pos[-1].item()) + 1
        split_kwargs = {}

        with record_function("LPD::Attn_KVCache_Update"):
            if self.cache_layout == "indexed":
                self.k_cache[:B, :, input_pos] = k
                self.v_cache[:B, :, input_pos] = v
                k_all = self.k_cache[:B, :, :end_pos]
                v_all = self.v_cache[:B, :, :end_pos]
            elif self.cache_layout == "consecutive":
                self.k_cache[:B, :, start_pos:end_pos] = k
                self.v_cache[:B, :, start_pos:end_pos] = v
                k_all = self.k_cache[:B, :, :end_pos]
                v_all = self.v_cache[:B, :, :end_pos]
            elif self.cache_layout == "direct_query":
                # Persist only the new context rows; query rows are read from the projection.
                n_ctx = num_new_ctx or 0
                ctx_end = start_pos + n_ctx
                if n_ctx > 0:
                    self.k_cache[:B, :, start_pos:ctx_end] = k[:, :, :n_ctx]
                    self.v_cache[:B, :, start_pos:ctx_end] = v[:, :, :n_ctx]
                k_ctx = self.k_cache[:B, :, :ctx_end]
                v_ctx = self.v_cache[:B, :, :ctx_end]
                k_qry = k[:, :, n_ctx:]
                v_qry = v[:, :, n_ctx:]
                if getattr(self.attn_fn, "supports_split_kv", False):
                    k_all = v_all = None
                    split_kwargs = dict(k_ctx=k_ctx, v_ctx=v_ctx, k_qry=k_qry, v_qry=v_qry)
                else:
                    k_all = torch.cat([k_ctx, k_qry], dim=2)
                    v_all = torch.cat([v_ctx, v_qry], dim=2)
            else:
                raise ValueError(f"Unknown cache_layout {self.cache_layout!r}; expected one of {CACHE_LAYOUTS}")

        step_mask = attn_mask[start_pos:end_pos, :end_pos] if attn_mask is not None else None
        if self.capture_qkv_fn is not None:
            k_cap = k_all if k_all is not None else torch.cat([split_kwargs["k_ctx"], split_kwargs["k_qry"]], dim=2)
            v_cap = v_all if v_all is not None else torch.cat([split_kwargs["v_ctx"], split_kwargs["v_qry"]], dim=2)
            self.capture_qkv_fn(q, k_cap, v_cap, step_mask, num_new_ctx, num_query_tokens)

        with record_function("LPD::Attention_SDPA_Core"):
            x = self.attn_fn(q, k_all, v_all, attn_mask=step_mask, dropout_p=0.0,
                             num_new_ctx=num_new_ctx, num_query_tokens=num_query_tokens, **split_kwargs)

        with record_function("LPD::Attn_Out_Proj"):
            x = x.transpose(1, 2).reshape(B, N, C)
            x = self.proj_drop(self.proj(x))
        return x

    def _forward_fusion(self, x, input_pos, attn_mask, num_new_ctx, num_query_tokens, cache_start):
        start, step_mask = self.scheduled_rows(x, input_pos, attn_mask, num_new_ctx, num_query_tokens, cache_start)
        if self.attn_impl.startswith("abc_"):
            from mind_the_cache.attention.abc import forward
            return forward(self, x, input_pos, attn_mask, start, num_new_ctx, num_query_tokens, step_mask)
        from mind_the_cache.attention.partial_fusion import forward
        return forward(self, x, start, num_new_ctx, step_mask)

    def _forward_query_cache(self, x, input_pos, attn_mask, num_new_ctx, num_query_tokens, cache_start):
        B, N, C = x.shape
        cache_start, step_mask = self.scheduled_rows(x, input_pos, attn_mask, num_new_ctx,
                                                     num_query_tokens, cache_start)
        end = cache_start + N

        if self.attn_impl in ("projection_separate", "projection_fused"):
            # A controlled pair: both project context rows with the library GEMM and use one
            # attention kernel. Only the query-row projection moves into the kernel.
            if not isinstance(self.q_norm, nn.Identity) or not isinstance(self.k_norm, nn.Identity):
                raise ValueError(f"{self.attn_impl} requires identity Q/K normalization")
            from mind_the_cache.attention.query_kernel import run_attention
            with record_function("LPD::Context_Projection"):
                cq, ck, cv = self.project(x[:, :num_new_ctx])
            with record_function("LPD::Attn_KVCache_Update"):
                self.k_cache[:B, :, cache_start:cache_start + num_new_ctx].copy_(ck)
                self.v_cache[:B, :, cache_start:cache_start + num_new_ctx].copy_(cv)
            if self.attn_impl == "projection_separate":
                with record_function("LPD::Query_Projection"):
                    query_qkv = self.project(x[:, num_new_ctx:])
                with record_function("LPD::Attn_Query_Buffer_Triton"):
                    x = run_attention(self, x, cache_start, num_new_ctx, step_mask, (cq, ck, cv),
                                      query_qkv=query_qkv)
            else:
                with record_function("LPD::Query_Projection_Attention"):
                    x = run_attention(self, x, cache_start, num_new_ctx, step_mask, (cq, ck, cv), query_only=True)
        elif self.attn_impl == "fused_query":
            if not isinstance(self.q_norm, nn.Identity) or not isinstance(self.k_norm, nn.Identity):
                raise ValueError("fused_query requires identity Q/K normalization")
            from mind_the_cache.attention.query_kernel import run_attention
            with record_function("LPD::Attn_Fused_Projection_Attention"):
                x = run_attention(self, x, cache_start, num_new_ctx, step_mask)
        else:
            with record_function("LPD::Attn_QKV_Proj"):
                q, k, v = self.project(x)

            with record_function("LPD::Attn_KVCache_Update"):
                if self.attn_impl == "indexed_control":
                    self.k_cache[:B, :, input_pos] = k
                    self.v_cache[:B, :, input_pos] = v
                elif self.attn_impl in ("contiguous", "cached_triton"):
                    self.k_cache[:B, :, cache_start:end].copy_(k)
                    self.v_cache[:B, :, cache_start:end].copy_(v)
                else:
                    # Query K/V are temporary. Only the context rows persist.
                    self.k_cache[:B, :, cache_start:cache_start + num_new_ctx].copy_(k[:, :, :num_new_ctx])
                    self.v_cache[:B, :, cache_start:cache_start + num_new_ctx].copy_(v[:, :, :num_new_ctx])

            if self.attn_impl == "query_buffer":
                with record_function("LPD::Attn_Query_Buffer"):
                    x = buffer_attention(q, self.k_cache[:B, :, :cache_start],
                                         self.v_cache[:B, :, :cache_start], k, v, step_mask)
            elif self.attn_impl in ("query_buffer_triton", "cached_triton"):
                from mind_the_cache.attention.query_kernel import run_attention
                with record_function("LPD::Attn_Query_Buffer_Triton"):
                    if self.attn_impl == "cached_triton":
                        k = self.k_cache[:B, :, cache_start:end]
                        v = self.v_cache[:B, :, cache_start:end]
                    x = run_attention(self, x, cache_start, num_new_ctx, step_mask, (q, k, v))
            else:
                x = self.attn_fn(q, self.k_cache[:B, :, :end], self.v_cache[:B, :, :end],
                                 attn_mask=step_mask, dropout_p=0.0,
                                 num_new_ctx=num_new_ctx, num_query_tokens=num_query_tokens)

        with record_function("LPD::Attn_Out_Proj"):
            x = x.transpose(1, 2).reshape(B, N, C)
            x = self.proj_drop(self.proj(x))
        return x


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5, inplace: bool = False) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Block(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            init_values: Optional[float] = None,
            drop_path: float = 0.,
            act_layer: nn.Module = nn.GELU,
            norm_layer: nn.Module = nn.LayerNorm,
            mlp_layer: nn.Module = Mlp,
            attn_impl: str = "baseline",
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim, elementwise_affine=True)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm,
                              attn_drop=attn_drop, proj_drop=proj_drop, norm_layer=norm_layer,
                              attn_impl=attn_impl)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim, elementwise_affine=True)
        self.mlp = mlp_layer(in_features=dim, hidden_features=int(dim * mlp_ratio),
                             act_layer=act_layer, drop=proj_drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), mask)))
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))

    def forward_inference(
            self,
            x: torch.Tensor,
            input_pos: torch.Tensor,
            attn_mask: Optional[torch.Tensor] = None,
            num_new_ctx: Optional[int] = None,
            num_query_tokens: Optional[int] = None,
            cache_start: Optional[int] = None,
    ) -> torch.Tensor:
        attention = self.attn.forward_inference(self.norm1(x), input_pos, attn_mask,
                                                num_new_ctx=num_new_ctx, num_query_tokens=num_query_tokens,
                                                cache_start=cache_start)
        x = x + self.drop_path1(self.ls1(attention))
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
