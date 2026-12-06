"""Masks, the countable example and split readers against a dense FP64 reference."""
import pytest
import torch
import torch.nn.functional as F

from mind_the_cache.attention.registry import buffer_attention, get_attn_fn
from mind_the_cache.cache.layouts import Cache, read_attention
from mind_the_cache.cache.reductions import merge_class_attention
from mind_the_cache.cache.schedule import Step, steps
from mind_the_cache.model.mask import block_causal_mask, step_masks

SCHEDULES = {
    "uneven": [1, 3, 2, 5, 1],      # final singleton
    "released-20": None,            # the released 20-step schedule
    "first-only": [1],
}


def dense_reference(q, k, v, step):
    """Context rows read the first ``live`` keys; queries read all ``end`` keys."""
    q, k, v = q.double(), k.double(), v.double()
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    rows = torch.arange(step.added + step.queries)[:, None]
    cols = torch.arange(step.end)[None, :]
    visible = (rows >= step.added) | (cols < step.live)
    scores = scores.masked_fill(~visible, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def plan_for(name):
    from mind_the_cache.cache.schedule import load_groups
    groups = SCHEDULES[name] or load_groups(256, 20)
    return groups, steps(groups)


def test_countable_example_allows_24_of_28_pairs():
    step = Step(past=3, added=2, queries=2)
    assert (step.live, step.end) == (5, 7)
    rows = torch.arange(4)[:, None]
    cols = torch.arange(7)[None, :]
    visible = (rows >= step.added) | (cols < step.live)
    assert int(visible.sum()) == 24 and visible.numel() == 28
    assert visible[:2, :5].all() and not visible[:2, 5:].any() and visible[2:].all()


@pytest.mark.parametrize("name", list(SCHEDULES))
def test_block_causal_mask_matches_visibility_rule(name):
    groups, plan = plan_for(name)
    for step, mask in zip(plan, step_masks(plan, block_causal_mask(groups))):
        rows = torch.arange(step.added + step.queries)[:, None]
        cols = torch.arange(step.end)[None, :]
        expected = (rows >= step.added) | (cols < step.live)
        assert torch.equal(mask == 0, expected)
    assert plan[0] == Step(0, 1, groups[0])  # the first step writes only the class row


@pytest.mark.parametrize("name", list(SCHEDULES))
@pytest.mark.parametrize("kind", ["masked", "two"])
def test_readers_match_dense_reference(name, kind):
    torch.manual_seed(0)
    groups, plan = plan_for(name)
    mask = block_causal_mask(groups)
    for step, step_mask in zip(plan, step_masks(plan, mask)):
        q = torch.randn(2, 3, step.added + step.queries, 8)
        k = torch.randn(2, 3, step.end, 8)
        v = torch.randn_like(k)
        expected = dense_reference(q, k, v, step)
        actual = read_attention(F.scaled_dot_product_attention, torch.cat, kind, q, k, v, step, step_mask)
        torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", list(SCHEDULES))
def test_lse_merge_and_buffer_reader_match_dense_reference(name):
    torch.manual_seed(1)
    groups, plan = plan_for(name)
    split = get_attn_fn("split_cq_qq")
    for step, step_mask in zip(plan, step_masks(plan, block_causal_mask(groups))):
        q = torch.randn(1, 2, step.added + step.queries, 16)
        k = torch.randn(1, 2, step.end, 16)
        v = torch.randn_like(k)
        expected = dense_reference(q, k, v, step)
        merged = split(q, k, v, attn_mask=step_mask, num_new_ctx=step.added, num_query_tokens=step.queries)
        torch.testing.assert_close(merged.double(), expected, atol=1e-5, rtol=1e-5)
        buffered = buffer_attention(q, k[:, :, :step.past], v[:, :, :step.past], k[:, :, step.past:],
                                    v[:, :, step.past:], step_mask)
        torch.testing.assert_close(buffered.double(), expected, atol=1e-5, rtol=1e-5)


def test_unweighted_mean_of_partials_is_wrong():
    # A key split must weight each partial by its normalizer; averaging the halves changes the result.
    torch.manual_seed(2)
    q, k, v = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 6, 8), torch.randn(1, 1, 6, 8)
    full = F.scaled_dot_product_attention(q, k, v)
    halves = [F.scaled_dot_product_attention(q, k[:, :, s], v[:, :, s]) for s in (slice(0, 3), slice(3, 6))]
    assert not torch.allclose((halves[0] + halves[1]) / 2, full, atol=1e-4)


def test_all_masked_rows_produce_zero_in_buffer_reader():
    q, k, v = torch.randn(1, 1, 2, 4), torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4)
    mask = torch.tensor([[True, True, True], [False, False, False]])
    out = buffer_attention(q, k[:, :, :2], v[:, :, :2], k[:, :, 2:], v[:, :, 2:], mask)
    assert torch.equal(out[0, 0, 1], torch.zeros(4))


def test_class_row_merge_matches_dense_attention_for_both_guidance_branches():
    # In the first block only the class row differs between the guidance branches, so the
    # queries of the other rows, and the shared keys, are the same in both.
    torch.manual_seed(3)
    batch, heads, rows, keys, dim = 2, 2, 3, 5, 8
    q = torch.randn(batch, heads, rows, dim).repeat(2, 1, 1, 1)
    class_k, class_v = torch.randn(2 * batch, heads, 1, dim), torch.randn(2 * batch, heads, 1, dim)
    shared_k, shared_v = torch.randn(batch, heads, keys, dim), torch.randn(batch, heads, keys, dim)
    out = merge_class_attention(q, class_k, class_v, shared_k, shared_v)
    k = torch.cat((class_k, torch.cat((shared_k, shared_k))), dim=2)
    v = torch.cat((class_v, torch.cat((shared_v, shared_v))), dim=2)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("writer,reader", [("H", "N"), ("N", "H")])
def test_layout_conversion_keeps_logical_axes_and_noncontiguous_views(writer, reader):
    plan = steps([1, 2, 3])
    cache = Cache(torch.zeros, 2, 3, plan[-1].end, 4, writer, reader)
    for step in plan:
        k = torch.randn(2, step.added + step.queries, 3, 4).transpose(1, 2)  # noncontiguous input
        v = torch.randn_like(k)
        cache.append(step, k, v)
        read_k, read_v = cache.visible(step)
        assert read_k.shape == (2, 3, step.end, 4)
        torch.testing.assert_close(read_k[:, :, step.past:], k)
        torch.testing.assert_close(read_v[:, :, step.past:], v)
        assert torch.equal(cache.write[0][:, :, :step.live], read_k[:, :, :step.live])
    assert cache.read[0].stride() != cache.write[0].stride()
