
import pytest
import torch
from mind_the_cache.cache.schedule import group_size_table
from mind_the_cache.model.block import Attention
from mind_the_cache.attention.registry import buffer_attention

SCHEDULE = group_size_table()['256 resolution']['20 steps']


def causal_groups(groups, device, kind):
    if kind == 'none':
        return None
    mask = torch.zeros(sum(groups), sum(groups), dtype=torch.bool, device=device)
    start = 0
    for size in groups:
        mask[start:start + size, :start + size] = True
        start += size
    if kind == 'bool':
        return mask
    return torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -float('inf'))


def compare_schedule(impl, device, dtype, mask_kind, qk_norm=False, bias=True, autocast=False, precise=False):
    torch.manual_seed(7)
    ref = Attention(128, 2, qkv_bias=bias, qk_norm=qk_norm).to(device=device, dtype=dtype).eval()
    test = Attention(128, 2, qkv_bias=bias, qk_norm=qk_norm, attn_impl=impl).to(device=device, dtype=dtype).eval()
    test.load_state_dict(ref.state_dict())
    test.precise_attention = precise
    mask = causal_groups([1] + SCHEDULE, device, mask_kind)
    cache_dtype = torch.bfloat16 if autocast else dtype
    for m in (ref, test):
        m.enable_kv_cache(3, 257, device, cache_dtype)  # active batch smaller than capacity
        m.k_cache.fill_(17.)
        m.v_cache.fill_(-13.)
    start, nc = 0, 1
    tol = 0.015 if cache_dtype == torch.bfloat16 else (0.003 if cache_dtype == torch.float16 else 2e-6)
    with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast):
        for nq in SCHEDULE:
            x = torch.randn(2, nc + nq, 128, device=device, dtype=dtype)
            pos = torch.arange(start, start + nc + nq, device=device)
            expected = ref.forward_inference(x, pos, mask, nc, nq, cache_start=start)
            actual = test.forward_inference(x, pos, mask, nc, nq, cache_start=start)
            torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
            for a, b in ((ref.k_cache, test.k_cache), (ref.v_cache, test.v_cache)):
                torch.testing.assert_close(a[:2, :, :start + nc], b[:2, :, :start + nc], atol=tol, rtol=tol)
            if impl not in ('contiguous', 'indexed_control', 'cached_triton'):
                assert torch.all(test.k_cache[:2, :, start + nc:] == 17.)
                assert torch.all(test.v_cache[:2, :, start + nc:] == -13.)
            start += nc
            nc = nq


@pytest.mark.parametrize('impl', ['indexed_control', 'contiguous', 'query_buffer'])
@pytest.mark.parametrize('mask_kind', ['bool', 'additive', 'none'])
@pytest.mark.parametrize('qk_norm', [False, True])
def test_cpu_schedule(impl, mask_kind, qk_norm):
    compare_schedule(impl, 'cpu', torch.float32, mask_kind, qk_norm)


@pytest.mark.cuda
@pytest.mark.parametrize('impl', ['cached_triton', 'query_buffer_triton', 'fused_query'])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('mask_kind', ['bool', 'additive', 'none'])
@pytest.mark.parametrize('bias', [False, True])
def test_cuda_schedule(impl, dtype, mask_kind, bias):
    compare_schedule(impl, 'cuda', dtype, mask_kind, bias=bias)


@pytest.mark.cuda
@pytest.mark.parametrize('impl', ['cached_triton', 'query_buffer_triton', 'fused_query'])
def test_cuda_autocast(impl):
    compare_schedule(impl, 'cuda', torch.float32, 'additive', autocast=True)


def test_fully_masked_reference_rows():
    q, k, v = [torch.randn(2, 2, 3, 64) for _ in range(3)]
    mask = torch.zeros(3, 3, dtype=torch.bool)
    actual = buffer_attention(q, k[:, :, :0], v[:, :, :0], k, v, mask)
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual) == 0


def test_noncontiguous_positions_rejected():
    m = Attention(128, 2, attn_impl='contiguous')
    m.enable_kv_cache(1, 10, 'cpu', torch.float32)
    with pytest.raises(ValueError, match='consecutive'):
        m.forward_inference(torch.randn(1, 2, 128), torch.tensor([0, 2]), num_new_ctx=1, num_query_tokens=1)


@pytest.mark.cuda
@pytest.mark.parametrize('impl', ['cached_triton', 'query_buffer_triton', 'fused_query'])
def test_precise_attention_schedule(impl):
    compare_schedule(impl, 'cuda', torch.bfloat16, 'bool', precise=True)


@pytest.mark.parametrize('impl', ['baseline', 'split_cq_qq_unified_fixed', 'split_cq_qq_unified'])
@torch.inference_mode()
def test_existing_readers_keep_full_cache_policy(impl):
    # Stub only the reader: exercise routing/cache policy on CPU without Triton.
    from mind_the_cache.attention.registry import baseline_attn
    m = Attention(128, 2, attn_impl=impl).eval()
    m.attn_fn = baseline_attn
    m.enable_kv_cache(2, 8, 'cpu', torch.float32)
    m.k_cache.fill_(17.)
    m.v_cache.fill_(-13.)
    x = torch.randn(1, 3, 128)
    qkv = m.qkv(x).reshape(1, 3, 3, 2, 64).permute(2, 0, 3, 1, 4)
    m.forward_inference(x, torch.arange(3), num_new_ctx=1, num_query_tokens=2)
    torch.testing.assert_close(m.k_cache[:1, :, :3], qkv[1])
    torch.testing.assert_close(m.v_cache[:1, :, :3], qkv[2])
    assert torch.all(m.k_cache[1:] == 17.)
