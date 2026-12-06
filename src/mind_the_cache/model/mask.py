"""Attention masks for LPD training and scheduled inference.

Adapted from https://github.com/mit-han-lab/lpd (MIT License, Copyright (c) 2025 MIT HAN Lab).
"""
from __future__ import annotations

from typing import Sequence

import torch


def block_causal_mask(group_sizes: Sequence[int], device=None, dtype=torch.float32) -> torch.Tensor:
    """Additive inference mask over ``1 + sum(group_sizes)`` cache rows.

    Row block ``i`` (the class row, then each group) sees every key up to the end of its
    own block. Slicing rows ``[past, end)`` and keys ``[:end]`` gives one step's mask.
    """
    block_sizes = [1, *group_sizes]
    total = sum(block_sizes)
    mask = torch.full((total, total), float("-inf"), dtype=dtype, device=device)
    start = 0
    for size in block_sizes:
        end = start + size
        mask[start:end, :end] = 0
        start = end
    return mask


def step_masks(plan, mask: torch.Tensor) -> list[torch.Tensor]:
    """One view of ``mask`` per scheduled step, rows ``[past, end)`` and keys ``[:end]``."""
    return [mask[s.past:s.end, :s.end] for s in plan]


def generate_mask_mod(group_sizes):
    """FlexAttention mask function for the training sequence ``[context..., queries...]``.

    ``group_sizes`` is the cumulative tensor built in :meth:`LPD.forward`.
    """
    counts = group_sizes[1:] - group_sizes[:-1]
    context_len = counts[:-1].sum()
    device = group_sizes.device

    ids = []
    num_blocks = 2 * (len(counts) - 2) + 2
    half = num_blocks // 2
    for i in range(num_blocks):
        if i < half:
            ids.extend([i * 2] * counts[i])
        else:
            ids.extend([(i - half) * 2 + 1] * counts[i - half + 1])
    pad_length = 128 - len(ids) % 128
    ids.extend(torch.arange(-1, -1 - pad_length, -1, device=device))
    group_id = torch.tensor(ids, device=device, dtype=torch.int32)

    def mask_mod(b, h, q_idx, kv_idx):
        same_group = group_id[q_idx] == group_id[kv_idx]
        causal = group_id[kv_idx] < group_id[q_idx]
        context = kv_idx < context_len
        return same_group | (causal & context)

    return mask_mod
