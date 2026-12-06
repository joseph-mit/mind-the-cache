"""Shared test settings: tests marked ``cuda`` are skipped without an NVIDIA GPU."""
import pytest
import torch


def pytest_collection_modifyitems(config, items):
    if torch.cuda.is_available() and torch.version.hip is None:
        return
    skip = pytest.mark.skip(reason="needs an NVIDIA CUDA GPU")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)
