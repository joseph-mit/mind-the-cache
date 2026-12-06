"""The scheduled sampler on a small CPU model: replay inputs, hooks, requests and recovery."""
from dataclasses import replace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.replay import Config, make_model
from mind_the_cache.cache.harness import install, parity
from mind_the_cache.cache.schedule import steps
from mind_the_cache.model import lpd as lpd_module
from mind_the_cache.model.lpd import parse_group_sizes
from mind_the_cache.model.mask import block_causal_mask, step_masks
from mind_the_cache.model.orders import validate_orders

GROUPS = [1, 2, 4, 9]   # 16 tokens; uneven groups with a large last one


@pytest.fixture(scope="module")
def model():
    return make_model(replace(Config(), resolution=64, width=16, heads=2, layers=3))


def orders_for(seed, batch=2):
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(16, generator=generator) for _ in range(batch)])


def sample(model, orders, cfg=4.8, **kwargs):
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        return model.sample_tokens(bsz=orders.shape[0], cfg=cfg, labels=torch.tensor([1, 2][:orders.shape[0]]),
                                   group_sizes=GROUPS, orders=orders, attn_mask=block_causal_mask(GROUPS), **kwargs)


def test_group_sizes_parse_strings_and_check_the_grid():
    assert parse_group_sizes("[1] * 4 + [2]", 6) == [1, 1, 1, 1, 2]
    with pytest.raises(ValueError):
        parse_group_sizes([1, 0, 3])
    with pytest.raises(ValueError):
        parse_group_sizes([1, 2], 4)
    with pytest.raises(ValueError):
        parse_group_sizes("__import__('os')")


def test_order_validation_rejects_duplicates_and_out_of_range():
    validate_orders([list(range(4))], 4)
    for bad in ([[0, 1, 1, 3]], [[0, 1, 2, 4]], [[0, 1, 2]]):
        with pytest.raises(ValueError):
            validate_orders(bad, 4)
    with pytest.raises(ValueError):
        validate_orders(torch.tensor([[0, 0, 1, 2]]), 4)


@pytest.mark.parametrize("cfg", [1.0, 4.8])
def test_forced_and_teacher_tokens_are_raster_order_and_equivalent(model, cfg):
    orders = orders_for(5)
    torch.manual_seed(0)
    sampled = sample(model, orders, cfg)
    forced = sample(model, orders, cfg, forced_tokens=sampled)
    teacher = sample(model, orders, cfg, teacher_tokens=sampled)
    assert torch.equal(forced, sampled) and torch.equal(teacher, sampled)
    with pytest.raises(ValueError, match="not both"):
        sample(model, orders, cfg, forced_tokens=sampled, teacher_tokens=sampled)
    with pytest.raises(ValueError, match="int64"):
        sample(model, orders, cfg, forced_tokens=sampled.int())


def test_hooks_see_logits_in_their_documented_order(model):
    orders = orders_for(6)
    seen = []

    def step_hook(i, guided, raw):
        seen.append(("step", i, guided.shape[0], raw.shape[0]))

    def trace_callback(i, raw, guided):
        seen.append(("trace", i, guided.shape[0], raw.shape[0]))

    committed = []
    sample(model, orders, 4.8, step_hook=step_hook, trace_callback=trace_callback,
           cache_hook=lambda m, rows: committed.append(rows))
    assert [s for s in seen if s[0] == "step"] == [("step", i, 2, 4) for i in range(len(GROUPS))]
    assert [s for s in seen if s[0] == "trace"] == [("trace", i, 2, 4) for i in range(len(GROUPS))]
    assert committed == [1 + sum(GROUPS[:-1])]
    assert all(block.attn.k_cache is None for block in model.blocks)


def test_query_only_last_block_matches_the_full_block_over_every_step(model):
    orders = orders_for(7)
    torch.manual_seed(1)
    tokens = sample(model, orders)
    logits = {}
    for reduced in (False, True):
        model.query_only_last_block = reduced
        try:
            collected = []
            sample(model, orders, forced_tokens=tokens, step_hook=lambda i, g, r: collected.append(r.clone()))
            logits[reduced] = collected
        finally:
            model.query_only_last_block = False
    for full, reduced in zip(logits[False], logits[True]):
        torch.testing.assert_close(reduced, full, atol=1e-5, rtol=1e-5)


def test_an_error_mid_request_releases_the_cache_and_the_next_request_is_clean(model):
    orders = orders_for(8)
    torch.manual_seed(2)
    expected = sample(model, orders)

    def fail(i, guided, raw):
        if i == 2:
            raise RuntimeError("stop at step 2")

    with pytest.raises(RuntimeError, match="step 2"):
        sample(model, orders, step_hook=fail)
    assert all(block.attn.k_cache is None for block in model.blocks)
    assert torch.equal(sample(model, orders, forced_tokens=expected), expected)


def test_installed_cell_handles_a_b_a_requests_with_different_orders(model):
    plan = steps(GROUPS)
    mask = block_causal_mask(GROUPS)
    masks = step_masks(plan, mask)
    results = []
    for seed in (11, 12, 11):
        orders = orders_for(seed)

        def generate(orders=orders):
            return model.sample_tokens(bsz=2, cfg=4.8, labels=torch.tensor([3, 4]), group_sizes=GROUPS,
                                       orders=orders, attn_mask=mask)

        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            torch.manual_seed(seed)
            reference, _ = parity(torch, lpd_module, model, plan, masks, orders, generate, "released", 2)
            torch.manual_seed(seed)
            _, gate = parity(torch, lpd_module, model, plan, masks, orders, generate, "HH-masked", 2, reference)
        assert gate["passed"] and gate["steps"] == len(GROUPS)
        results.append(reference["tokens"])
    for a, b in zip(results[0], results[2]):
        assert torch.equal(a, b)  # the third request repeats the first exactly


def test_installed_cell_rejects_a_wrong_host_offset(model):
    plan = steps(GROUPS)
    mask = block_causal_mask(GROUPS)
    orders = orders_for(13)
    attention = model.blocks[0].attn
    with torch.inference_mode(), install(torch, model, plan, step_masks(plan, mask), "HH-masked", orders=orders):
        attention.enable_kv_cache(4, 17, "cpu", torch.float32)
        x = torch.randn(4, 1 + GROUPS[0], 16)
        with pytest.raises(ValueError, match="cache_start"):
            attention.forward_inference(x, torch.arange(0, 2), None, 1, GROUPS[0], cache_start=1)
    assert "forward_inference" not in vars(attention)
