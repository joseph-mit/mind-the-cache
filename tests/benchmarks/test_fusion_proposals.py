from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mind_the_cache.model.block import Attention
from mind_the_cache.model.lpd import LPD
from mind_the_cache.benchmarks.fusion.proposals import ReplayTrace, set_variant
from mind_the_cache.benchmarks.fusion.proposals_summary import paired_speedup


def test_paired_speedup_interval():
    ratio, interval = paired_speedup([10, 12, 14], [5, 6, 7])
    assert ratio == 2
    np.testing.assert_allclose(interval, [2, 2])


def test_trace_rebuilds_cache_and_detects_corruption():
    torch.manual_seed(5)
    attn = Attention(128, 2, qkv_bias=True).eval()
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=attn)])
    inputs = [torch.randn(2, 3, 128), torch.randn(2, 5, 128)]

    def run(corrupt=False):
        attn.enable_kv_cache(2, 10, 'cpu', torch.float32)
        attn.forward_inference(inputs[0], torch.arange(3), None, 1, 2, cache_start=0)
        if corrupt:
            attn.k_cache[:, :, 0] += 10
        attn.forward_inference(inputs[1], torch.arange(1, 6), None, 2, 3, cache_start=1)

    original = attn.forward_inference
    with torch.inference_mode():
        with ReplayTrace(model, capture_inputs=True) as ref:
            run()
        with ReplayTrace(model, ref, atol=1e-6, rtol=1e-6) as replay:
            run()
        assert replay.calls == 2
        torch.testing.assert_close(ref.records[0]["input"], inputs[0])
        with pytest.raises(AssertionError):
            with ReplayTrace(model, ref, atol=1e-6, rtol=1e-6):
                run(corrupt=True)
    assert attn.forward_inference == original


@pytest.mark.cuda
@pytest.mark.parametrize('impl', ['baseline', 'indexed_control', 'contiguous', 'cached_triton',
                                 'query_buffer_triton', 'fused_query'])
def test_teacher_replay_and_trace_cfg(impl):
    torch.manual_seed(17)
    model = LPD(img_size=64, decoder_embed_dim=128, decoder_num_heads=2,
                decoder_depth=2, vqgan_vocab_size=64).cuda().eval()
    schedule = [1,3,4,8]
    orders = torch.randperm(16, device='cuda')[None]
    teacher = torch.randint(0,64,(1,16),device='cuda')
    mask=torch.zeros(17,17,dtype=torch.bool,device='cuda')
    start=0
    for n in [1]+schedule:
        mask[start:start+n,:start+n]=True
        start+=n
    kwargs=dict(bsz=1,cfg=4.8,labels=torch.tensor([3],device='cuda'),
                group_sizes=schedule,orders=orders,teacher_tokens=teacher,attn_mask=mask)
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        with ReplayTrace(model) as reference:
            model.sample_tokens(**kwargs, trace_callback=reference.logits_callback)
        set_variant(model,impl)
        with ReplayTrace(model, reference) as replay:
            result=model.sample_tokens(**kwargs,trace_callback=replay.logits_callback)
    torch.testing.assert_close(result,teacher,atol=0,rtol=0)
    assert len(reference.logits)==4 and reference.logits[0][0].shape[0]==2
