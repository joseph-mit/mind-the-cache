"""CPU checks verify row decomposition; CUDA checks exercise actual kernels."""
import copy
import pytest
import torch
from torch.nn import functional as F
from mind_the_cache.cache.schedule import group_size_table
from mind_the_cache.model.block import Attention
from mind_the_cache.attention import partial_fusion

MODES = ['split_rows_triton', 'split_projection_control', 'query_only_fused']
SCHEDULES = group_size_table()['256 resolution']


def portable(module, x, start, nc, mask, qkv=None):
    q, k, v = qkv if qkv is not None else partial_fusion.project(module, x)
    keys = torch.cat((module.k_cache[:len(x), :, :start], k), 2)
    values = torch.cat((module.v_cache[:len(x), :, :start], v), 2)
    return F.scaled_dot_product_attention(q, keys, values, mask)


@torch.inference_mode()
def compare(mode, steps, device, dtype, additive=False):
    torch.manual_seed(781)
    baseline = Attention(128, 2, qkv_bias=True, attn_impl='contiguous').to(device=device, dtype=dtype).eval()
    candidate = copy.deepcopy(baseline)
    candidate.attn_impl = mode
    candidate.collect_kernel_resources = False
    groups = SCHEDULES[f'{steps} steps']
    mask = torch.zeros(257, 257, device=device, dtype=torch.bool)
    offset = 0
    for size in [1] + groups:
        mask[offset:offset + size, :offset + size] = True
        offset += size
    if additive:
        mask = torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, -torch.inf)
    cache_dtype = torch.get_autocast_dtype('cuda') if device == 'cuda' and torch.is_autocast_enabled('cuda') else dtype
    for module in (baseline, candidate):
        module.enable_kv_cache(2, 257, device, cache_dtype)
        module.k_cache.fill_(17)
        module.v_cache.fill_(-19)
    start, nc = 0, 1
    tol = 2e-12 if dtype == torch.float64 else 0.05
    for nq in groups:
        x = torch.randn(2, nc + nq, 128, device=device, dtype=dtype)
        pos = torch.arange(start, start + nc + nq)
        expected = baseline.forward_inference(x, pos, mask, nc, nq, start)
        actual = candidate.forward_inference(x, pos, mask, nc, nq, start)
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        for a, b in ((candidate.k_cache, baseline.k_cache), (candidate.v_cache, baseline.v_cache)):
            # Different GEMM row counts can change rounding, even in FP64.
            torch.testing.assert_close(a[:, :, :start + nc], b[:, :, :start + nc], atol=tol, rtol=tol)
        projected = partial_fusion.project(candidate, x if mode == 'split_rows_triton' else x[:, :nc])
        torch.testing.assert_close(candidate.k_cache[:, :, start:start + nc], projected[1][:, :, :nc], atol=0, rtol=0)
        torch.testing.assert_close(candidate.v_cache[:, :, start:start + nc], projected[2][:, :, :nc], atol=0, rtol=0)
        assert (candidate.k_cache[:, :, start + nc:] == 17).all()
        assert (candidate.v_cache[:, :, start + nc:] == -19).all()
        start, nc = start + nc, nq


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('steps', [20, 32])
@pytest.mark.parametrize('additive', [False, True])
def test_cpu_decomposition(monkeypatch, mode, steps, additive):
    monkeypatch.setattr(partial_fusion, 'run_attention', portable)
    compare(mode, steps, 'cpu', torch.float64, additive)


@pytest.mark.cuda
@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('steps', [20, 32])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_cuda_kernels(mode, steps, dtype):
    compare(mode, steps, 'cuda', dtype)


@pytest.mark.cuda
@pytest.mark.parametrize('mode', MODES)
def test_cuda_pretrained_precision_policy(mode):
    # Real inference uses FP32 weights/inputs inside BF16 autocast.
    with torch.autocast('cuda', dtype=torch.bfloat16):
        compare(mode, 20, 'cuda', torch.float32, additive=True)


@torch.inference_mode()
def test_rejects_invalid_visibility_and_changed_mask(monkeypatch):
    monkeypatch.setattr(partial_fusion, 'run_attention', portable)
    module = Attention(128, 2, attn_impl='split_rows_triton').eval()
    module.enable_kv_cache(1, 3, 'cpu', torch.float32)
    x = torch.randn(1, 3, 128)
    mask = torch.tensor([[True, False, False], [True, True, True], [True, True, True]])
    module.forward_inference(x, torch.arange(3), mask, 1, 2, 0)
    mask[0, 1] = True
    with pytest.raises(ValueError, match='cannot attend'):
        module.forward_inference(x, torch.arange(3), mask, 1, 2, 0)
