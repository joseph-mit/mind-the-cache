"""Generation orders: one raster permutation of the token grid per image."""
from __future__ import annotations

import json
from pathlib import Path

import torch


def validate_orders(rows, seq_len: int) -> None:
    """Raise unless every row is a complete permutation of ``range(seq_len)``.

    Accepts nested lists or a tensor. Call this before timing: on a GPU tensor the check
    reads values back to the host.
    """
    if isinstance(rows, torch.Tensor):
        if rows.ndim != 2 or rows.shape[1] != seq_len:
            raise ValueError(f"Expected orders of shape [batch, {seq_len}]")
        expected = torch.arange(seq_len, device=rows.device).expand_as(rows)
        if not torch.equal(rows.sort(dim=1).values, expected):
            raise ValueError("Every order must be a permutation with unique, in-range entries")
        return
    for index, row in enumerate(rows):
        if len(row) != seq_len or sorted(row) != list(range(seq_len)):
            raise ValueError(f"Order {index} is not a permutation of {seq_len} grid positions")


def load_orders(path, seq_len: int, count: int, offset: int = 0, device=None) -> torch.Tensor:
    """Read ``count`` orders starting at ``offset`` from a released LPD order file."""
    if count < 1 or offset < 0:
        raise ValueError("Use a positive count and a nonnegative offset")
    rows = json.loads(Path(path).read_text())[offset:offset + count]
    if len(rows) != count:
        raise ValueError(f"{path} holds fewer than {offset + count} orders")
    validate_orders(rows, seq_len)
    return torch.tensor(rows, dtype=torch.long, device=device)
