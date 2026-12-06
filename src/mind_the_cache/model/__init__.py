"""The LPD model, its VQ tokenizer and checkpoint loading."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mind_the_cache.model.lpd import LPD, MODELS, lpd_l, lpd_xl, lpd_xxl, parse_group_sizes

__all__ = ["LPD", "MODELS", "lpd_l", "lpd_xl", "lpd_xxl", "parse_group_sizes",
           "load_state", "load_lpd", "load_tokenizer"]


def load_state(path, trusted: bool = False) -> dict:
    """Load a checkpoint on the CPU.

    Checkpoints are first read with ``weights_only=True`` (``argparse.Namespace`` allowed,
    since released checkpoints store their training arguments). A full unpickle runs code
    from the file, so it is used only when ``trusted`` is set or the file's SHA-256 matches
    the published LPD-L-256 checkpoint or LlamaGen tokenizer.
    """
    try:
        with torch.serialization.safe_globals([argparse.Namespace]):
            return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        from mind_the_cache.assets import is_published

        if not (trusted or is_published(path)):
            raise ValueError(f"{path} needs a full unpickle; pass trusted=True only for a verified file") from error
        return torch.load(path, map_location="cpu", weights_only=False)


def load_lpd(checkpoint, model: str = "lpd_l", img_size: int = 256, trusted: bool = False, **kwargs) -> LPD:
    """Build an LPD model and load released weights with strict key and shape checks."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {sorted(MODELS)}")
    network = MODELS[model](img_size=img_size, **kwargs)
    state = load_state(checkpoint, trusted)
    network.load_state_dict(state.get("model", state), strict=True)
    return network.eval()


def load_tokenizer(path, trusted: bool = False):
    from mind_the_cache.model.vqgan import VQModel

    tokenizer = VQModel(codebook_size=16384)
    state = load_state(Path(path), trusted)
    tokenizer.load_state_dict(state.get("model", state), strict=True)
    return tokenizer.eval()
