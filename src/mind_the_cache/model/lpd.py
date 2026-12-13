"""Locality-aware Parallel Decoding (LPD) model.

Adapted from https://github.com/mit-han-lab/lpd (MIT License, Copyright (c) 2025 MIT HAN Lab).
Parameter names and shapes match the released checkpoints. The sampler adds host-side
cache offsets, optional replay inputs and observation hooks; with none of them supplied
it performs the same computation as the released sampler.
"""
from __future__ import annotations

import ast
from functools import partial
from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

from mind_the_cache.model.block import Block
from mind_the_cache.model.sampling import sample

GroupSizes = Union[str, Sequence[int], torch.Tensor]


def _list_expression(text: str) -> list:
    """Evaluate list literals combined with ``+`` and ``* count``, as in ``"[1] * 256"``.

    The released scripts pass group sizes in this form; nothing else is accepted.
    """
    def value(node):
        if isinstance(node, ast.List):
            return [value(item) for item in node.elts]
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add) and isinstance(left, list) and isinstance(right, list):
                return left + right
            if isinstance(node.op, ast.Mult) and isinstance(left, list) and type(right) is int:
                return left * right
        raise ValueError(f"Unsupported group-size expression: {text!r}")

    return value(ast.parse(text, mode="eval").body)


def parse_group_sizes(group_sizes: GroupSizes, seq_len: Optional[int] = None) -> list[int]:
    """Return a list of positive group sizes, checking their sum when ``seq_len`` is given."""
    if isinstance(group_sizes, str):
        group_sizes = _list_expression(group_sizes)
    if isinstance(group_sizes, torch.Tensor):
        group_sizes = group_sizes.tolist()
    sizes = [int(g) for g in group_sizes]
    if not sizes or any(g <= 0 for g in sizes):
        raise ValueError("group_sizes must be a nonempty sequence of positive integers")
    if seq_len is not None and sum(sizes) != seq_len:
        raise ValueError(f"group_sizes sum to {sum(sizes)}, expected {seq_len}")
    return sizes


class LPD(nn.Module):
    def __init__(self, img_size=256, vqgan_stride=16,
                 decoder_embed_dim=1024, decoder_depth=32, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm,
                 label_drop_prob=0.1,
                 class_num=1000,
                 attn_dropout=0.1,
                 proj_dropout=0.1,
                 grad_checkpointing=False,
                 vqgan_vocab_size=16384,
                 attn_impl="baseline"):
        super().__init__()
        # Opt-in reduction for the last block: project only the query rows of the
        # final layer. Context rows are still written to that layer's cache.
        self.query_only_last_block = False

        self.img_size = img_size
        self.vqgan_stride = vqgan_stride
        self.seq_h = self.seq_w = img_size // vqgan_stride
        self.seq_len = self.seq_h * self.seq_w
        self.num_classes = class_num
        self.label_drop_prob = label_drop_prob
        self.grad_checkpointing = grad_checkpointing

        self.class_emb = nn.Embedding(class_num, decoder_embed_dim)
        self.token_emb = nn.Embedding(vqgan_vocab_size, decoder_embed_dim)
        self.fake_latent = nn.Parameter(torch.zeros(1, decoder_embed_dim))

        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len + 1, decoder_embed_dim))
        self.z_proj_ln = nn.LayerNorm(decoder_embed_dim, eps=1e-6)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer,
                  proj_drop=proj_dropout, attn_drop=attn_dropout, attn_impl=attn_impl)
            for _ in range(decoder_depth)])

        self.norm = norm_layer(decoder_embed_dim)
        self.head = nn.Linear(decoder_embed_dim, vqgan_vocab_size, bias=False)
        self.criterion = nn.CrossEntropyLoss()

        self.initialize_weights()

    def initialize_weights(self):
        torch.nn.init.normal_(self.class_emb.weight, std=.02)
        torch.nn.init.normal_(self.fake_latent, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)
        torch.nn.init.normal_(self.pos_embed, std=.02)
        torch.nn.init.normal_(self.token_emb.weight, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    def set_attn_impl(self, attn_impl: str) -> None:
        for block in self.blocks:
            block.attn.set_attn_impl(attn_impl)

    def set_cache_layout(self, layout: str) -> None:
        for block in self.blocks:
            block.attn.cache_layout = layout

    def sample_orders(self, bsz, device=None):
        """Uniformly random raster permutations, one per image (training and random-order evaluation)."""
        orders = np.stack([np.random.permutation(self.seq_len) for _ in range(bsz)])
        return torch.as_tensor(orders, dtype=torch.long, device=device or self.pos_embed.device)

    # ------------------------------------------------------------------ training

    def forward_decoder(self, x, class_embedding, group_sizes, orders):
        from torch.nn.attention.flex_attention import create_mask
        from torch.utils.checkpoint import checkpoint

        from mind_the_cache.model.mask import generate_mask_mod

        bsz, seq_len, embed_dim = x.shape
        x = torch.cat([torch.zeros(bsz, 1, embed_dim, device=x.device), x], dim=1)

        if self.training:
            drop = (torch.rand(bsz, device=x.device) < self.label_drop_prob).unsqueeze(-1).to(x.dtype)
            class_embedding = drop * self.fake_latent + (1 - drop) * class_embedding

        x[:, :1] = class_embedding.unsqueeze(1)
        masked_tokens = self.mask_token.expand(bsz, seq_len + 1, embed_dim)

        x = self.z_proj_ln(x + self.pos_embed)
        masked_tokens = self.z_proj_ln(masked_tokens + self.pos_embed)

        orders = torch.cat([torch.zeros(bsz, 1, device=orders.device, dtype=orders.dtype), orders + 1], dim=1)
        index = orders.unsqueeze(-1).expand(-1, -1, embed_dim)
        x = torch.gather(x, dim=1, index=index)
        masked_tokens = torch.gather(masked_tokens, dim=1, index=index)

        counts = group_sizes[1:] - group_sizes[:-1]
        x = torch.cat([x[:, :-counts[-1]], masked_tokens[:, counts[0]:]], dim=1)
        mask = create_mask(generate_mask_mod(group_sizes), B=None, H=None,
                           Q_LEN=x.shape[1], KV_LEN=x.shape[1], device=x.device)

        for block in self.blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint(block, x, mask, use_reentrant=False)
            else:
                x = block(x, mask)

        x = self.norm(x)
        return x[:, -seq_len:]

    def forward_loss(self, output, target):
        bsz, seq_len = target.shape
        return self.criterion(output.view(bsz * seq_len, -1), target.view(-1))

    def forward(self, x, labels, group_sizes):
        class_embedding = self.class_emb(labels)

        target = x.clone().detach()
        x = self.token_emb(x)

        orders = self.sample_orders(bsz=x.size(0), device=x.device)
        target = torch.gather(target, dim=1, index=orders)

        sizes = torch.tensor(parse_group_sizes(group_sizes), dtype=torch.int, device=x.device)
        sizes = torch.cumsum(sizes, dim=0)
        sizes = torch.cat([torch.tensor([0, 1], dtype=torch.int, device=x.device), sizes + 1])

        hidden_output = self.forward_decoder(x, class_embedding, sizes, orders)
        output = self.head(hidden_output)
        return self.forward_loss(output=output, target=target)

    # ----------------------------------------------------------------- inference

    def enable_kv_cache(self, max_bs, max_seq_len, n_cond_tokens: int = 1, device="cuda"):
        max_seq_len = n_cond_tokens + max_seq_len
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.float32
        for block in self.blocks:
            block.attn.enable_kv_cache(max_bs, max_seq_len, device, dtype)

    def disable_kv_cache(self):
        for block in self.blocks:
            block.attn.disable_kv_cache()

    def _replay_tokens(self, name, tokens, bsz, orders):
        if tokens.shape != (bsz, self.seq_len) or tokens.dtype != torch.int64:
            raise ValueError(f"{name} must be an int64 raster-order tensor of shape [{bsz}, {self.seq_len}]")
        return torch.gather(tokens.to(orders.device), 1, orders)

    def sample_tokens(self, bsz, cfg=1.0, cfg_schedule="linear", labels=None, temperature=1.0,
                      attn_mask=None, top_k=0, top_p=1.0, group_sizes: GroupSizes = None,
                      orders: torch.Tensor = None,
                      forced_tokens: Optional[torch.Tensor] = None,
                      teacher_tokens: Optional[torch.Tensor] = None,
                      step_hook: Optional[Callable] = None,
                      trace_callback: Optional[Callable] = None,
                      cache_hook: Optional[Callable] = None,
                      draw_tokens: Optional[Callable] = None,
                      after_sample: Optional[Callable] = None):
        """Generate ``bsz`` token grids in raster order.

        ``orders`` holds one raster permutation per image, ``[bsz, seq_len]``. ``attn_mask``
        is the full block-causal mask from :func:`mind_the_cache.model.mask.block_causal_mask`.

        Replay inputs, in raster order, replace sampling at every step:
        ``forced_tokens`` and ``teacher_tokens`` behave the same way and are mutually
        exclusive. They are gathered into decoding order once, before the first step.

        For paired experiments, draw_tokens maps guided scores of shape [batch, group, vocabulary]
        to token IDs of shape [batch, group]. It owns the random streams and sampling distribution.

        The logits hooks run after guidance at every step:
        ``step_hook(step, guided_logits, raw_logits)`` and
        ``trace_callback(step, raw_logits, guided_logits)``; note the argument order.
        ``after_sample(step)`` runs after the selected IDs have been stored, including in replay.
        ``cache_hook(model, committed_rows)`` sees the KV caches before they are freed.
        """
        if orders is None or orders.ndim != 2 or orders.shape != (bsz, self.seq_len):
            raise ValueError(f"orders must have shape [{bsz}, {self.seq_len}]")
        if forced_tokens is not None and teacher_tokens is not None:
            raise ValueError("Pass forced_tokens or teacher_tokens, not both")
        device = orders.device
        orders = orders.long()
        tokens = torch.zeros(bsz, self.seq_len, dtype=torch.int64, device=device)

        replay = None
        if forced_tokens is not None:
            replay = self._replay_tokens("forced_tokens", forced_tokens, bsz, orders)
        elif teacher_tokens is not None:
            replay = self._replay_tokens("teacher_tokens", teacher_tokens, bsz, orders)

        orders_original = orders
        orders = torch.cat([torch.zeros(bsz, 1, device=device, dtype=orders.dtype), orders + 1], dim=1)
        pos_embed = torch.gather(self.pos_embed.clone().repeat(bsz, 1, 1), dim=1,
                                 index=orders.unsqueeze(-1).expand(-1, -1, self.pos_embed.shape[2]))

        if labels is not None:
            class_embedding = self.class_emb(labels)
        else:
            class_embedding = self.fake_latent.repeat(bsz, 1)

        guided = cfg != 1.0
        if guided:
            class_embedding = torch.cat([class_embedding, self.fake_latent.repeat(bsz, 1)], dim=0)
            pos_embed = torch.cat([pos_embed, pos_embed], dim=0)
            bsz = bsz * 2

        schedule = parse_group_sizes(group_sizes, self.seq_len)
        # Host copy of the cumulative offsets. It is passed to every layer as cache_start so
        # the attention path never reads a scalar back from the GPU.
        offsets = [0, 1]
        for size in schedule:
            offsets.append(offsets[-1] + size)

        group_sizes = torch.tensor(schedule, dtype=torch.int, device=device)
        group_sizes_cumsum = torch.cumsum(group_sizes, dim=0)
        group_sizes_cumsum = torch.cat([torch.tensor([0, 1], dtype=torch.int, device=device),
                                        group_sizes_cumsum + 1])

        self.enable_kv_cache(max_bs=bsz, max_seq_len=tokens.shape[1], n_cond_tokens=1, device=device)
        try:
            last_forward = None
            if self.query_only_last_block:
                from mind_the_cache.cache.reductions import last_block_forward
                last_forward = last_block_forward(self.blocks[-1])

            for i in range(len(schedule)):
                if i == 0:
                    previous_token = class_embedding.unsqueeze(1)
                else:
                    previous_token = self.token_emb(
                        tokens[:, group_sizes_cumsum[i] - 1:group_sizes_cumsum[i + 1] - 1])
                    if guided:
                        previous_token = torch.cat([previous_token, previous_token], dim=0)

                x_mask = self.mask_token.repeat(bsz, group_sizes[i], 1)
                x = torch.cat([previous_token, x_mask], dim=1)
                x = x + pos_embed[:, group_sizes_cumsum[i]:group_sizes_cumsum[i + 2], :]
                x = self.z_proj_ln(x)

                input_pos = torch.arange(offsets[i], offsets[i + 2])
                step_args = dict(num_new_ctx=previous_token.shape[1], num_query_tokens=schedule[i],
                                 cache_start=offsets[i])
                for index, block in enumerate(self.blocks):
                    if last_forward is not None and index == len(self.blocks) - 1:
                        x = last_forward(x, input_pos, attn_mask, **step_args)
                    else:
                        x = block.forward_inference(x, input_pos, attn_mask, **step_args)

                x = self.norm(x)
                x = x[:, -group_sizes[i]:]
                logits = self.head(x)
                raw_logits = logits

                if cfg_schedule == "linear":
                    cfg_iter = 1 + (cfg - 1) * torch.linspace(
                        group_sizes_cumsum[i + 1] - 1, group_sizes_cumsum[i + 1] + logits.shape[1] - 2,
                        logits.shape[1], device=device) / (group_sizes_cumsum[-1] - 1)
                elif cfg_schedule == "constant":
                    cfg_iter = torch.tensor([cfg], device=device)
                else:
                    raise ValueError(f"Unknown cfg_schedule {cfg_schedule!r}")
                if guided:
                    cond_logits, uncond_logits = torch.chunk(logits, 2, dim=0)
                    B, N, C = cond_logits.shape
                    logits = uncond_logits + cfg_iter.unsqueeze(0).unsqueeze(-1).expand(B, N, C) * (
                        cond_logits - uncond_logits)
                else:
                    B, N, C = logits.shape

                if trace_callback is not None:
                    trace_callback(i, raw_logits, logits)
                if step_hook is not None:
                    step_hook(i, logits, raw_logits)

                lo, hi = offsets[i + 1] - 1, offsets[i + 2] - 1
                if replay is not None:
                    tokens[:, lo:hi] = replay[:, lo:hi]
                elif draw_tokens is not None:
                    drawn = draw_tokens(logits)
                    if drawn.shape != (B, N) or drawn.dtype != torch.long or drawn.device != logits.device:
                        raise ValueError("draw_tokens must return int64 IDs on the input device, one per prediction")
                    tokens[:, lo:hi] = drawn
                else:
                    sampled = sample(logits.reshape(B * N, 1, C), temperature=temperature,
                                     top_k=top_k, top_p=top_p)[0]
                    tokens[:, lo:hi] = sampled.reshape(B, N)
                if after_sample is not None:
                    after_sample(i)

            if cache_hook is not None:
                # Rows before the last group's queries; every cache policy commits these.
                cache_hook(self, offsets[-2])
        except BaseException as error:
            # Release the request state, but report the error that stopped the request.
            try:
                self.disable_kv_cache()
            except Exception as cleanup_error:
                if hasattr(error, "add_note"):
                    error.add_note(f"Releasing the KV cache also failed: {cleanup_error}")
            raise
        self.disable_kv_cache()

        restored = torch.zeros_like(tokens)
        restored.scatter_(dim=1, index=orders_original, src=tokens)
        return restored


def lpd_l(**kwargs):
    return LPD(decoder_embed_dim=1024, decoder_depth=24, decoder_num_heads=16,
               mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)


def lpd_xl(**kwargs):
    return LPD(decoder_embed_dim=1280, decoder_depth=36, decoder_num_heads=20,
               mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)


def lpd_xxl(**kwargs):
    return LPD(decoder_embed_dim=1536, decoder_depth=48, decoder_num_heads=24,
               mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)


MODELS = {"lpd_l": lpd_l, "lpd_xl": lpd_xl, "lpd_xxl": lpd_xxl}
