"""The frozen whole-program winners: archived bytes, and equivalence of the static code on the CPU."""
from dataclasses import replace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.replay import Config, make_model
from mind_the_cache.cache.harness import parity
from mind_the_cache.cache.layouts import Cache
from mind_the_cache.cache.schedule import steps
from mind_the_cache.model import lpd as lpd_module
from mind_the_cache.model.mask import block_causal_mask, step_masks
from mind_the_cache.search import winners

GROUPS = [1, 3, 5, 7]  # 16 tokens on a 4x4 grid; the last group is the largest


def test_archived_programs_match_recorded_digests():
    digests = winners.verify_frozen()
    assert set(digests) == {"search-base", 41, 42, 43}


def test_archived_programs_contain_the_documented_edits():
    assert "torch.empty_like(tokens)" in winners.frozen_text(41)
    assert "self.norm(x[:, -group_sizes[i]:])" in winners.frozen_text(42)
    assert "all_mask_tokens = self.mask_token.expand" in winners.frozen_text(43)
    for seed in (41, 42, 43):
        assert "dest[:, :, step.past:step.end] = src" in winners.frozen_text(seed)
        assert ".item()" not in winners.frozen_text(seed)


@pytest.fixture(scope="module")
def setup():
    config = replace(Config(), resolution=64, width=16, heads=2, layers=2)
    model = make_model(config)
    plan = steps(GROUPS)
    mask = block_causal_mask(GROUPS)
    generator = torch.Generator().manual_seed(3)
    orders = torch.stack([torch.randperm(16, generator=generator) for _ in range(2)])
    labels = torch.tensor([1, 7])

    def generate():
        return model.sample_tokens(bsz=2, cfg=4.8, labels=labels, group_sizes=GROUPS, orders=orders,
                                   attn_mask=mask)

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        reference, gate = parity(torch, lpd_module, model, plan, step_masks(plan, mask), orders, generate,
                                 "released", 2)
    assert gate["passed"]
    return model, plan, mask, orders, generate, reference


@pytest.mark.parametrize("name", ["search-base", 41, 42, 43, "write-only", "rollout-only-41"])
def test_program_matches_released_lpd(setup, name):
    model, plan, mask, orders, generate, reference = setup
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), winners.installed(model, name) as writer:
        _, gate = parity(torch, lpd_module, model, plan, step_masks(plan, mask), orders, generate, "HH-masked", 2,
                         reference, install_options=dict(cache_writer=writer))
    assert gate["passed"], gate["failed_checks"]
    assert gate["steps"] == len(GROUPS)
    assert "sample_tokens" not in vars(model)  # the original method is back


@pytest.mark.parametrize("writer,reader", [("H", "H"), ("N", "N"), ("H", "N"), ("N", "H")])
def test_spanning_write_matches_two_slice_write_in_every_layout(writer, reader):
    plan = steps([1, 2, 4, 5, 3])  # uneven, with a smaller last group
    batch, heads, dim = 2, 3, 4
    capacity = plan[-1].end
    torch.manual_seed(0)
    a = Cache(torch.zeros, batch, heads, capacity, dim, writer, reader)
    b = Cache(torch.zeros, batch, heads, capacity, dim, writer, reader)
    for step in plan:
        k = torch.randn(batch, heads, step.added + step.queries, dim)
        v = torch.randn_like(k)
        winners.original_write(a, step, k, v)
        winners.spanning_write(b, step, k, v)
        for x, y in zip(a.visible(step), b.visible(step)):
            assert torch.equal(x, y)


def test_uninitialized_scatter_matches_zero_filled_scatter_for_permutations():
    tokens = torch.arange(32).reshape(2, 16)
    orders = torch.stack([torch.randperm(16), torch.randperm(16)])
    assert torch.equal(winners.restore_order(torch, tokens, orders, empty=True),
                       winners.restore_order(torch, tokens, orders))
