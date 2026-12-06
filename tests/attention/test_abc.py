import json
import pytest
import torch
from mind_the_cache.model.block import Attention
from mind_the_cache.attention.abc import (ABC_VARIANTS, prepare_weights,
    verify_lpd_mask, split_sdpa)
from mind_the_cache.attention.abc_policy import select_policy


@pytest.mark.parametrize('start,nc,nq', [(0,1,1), (1,2,4), (197,20,20), (210,12,12)])
@pytest.mark.parametrize('additive', [False, True])
def test_split_mask_and_reference(start,nc,nq,additive):
    torch.manual_seed(7)
    n=nc+nq
    q=torch.randn(2,2,n,16)
    k,v=[torch.randn(2,2,start+n,16) for _ in range(2)]
    mask=torch.ones(n,start+n,dtype=torch.bool)
    mask[:nc,start+nc:]=False
    if additive:
        mask=torch.zeros_like(mask,dtype=torch.float32).masked_fill(~mask,-float('inf'))
    verify_lpd_mask(mask,n,start,nc)
    expected=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    torch.testing.assert_close(split_sdpa(q,k,v,nc),expected,atol=2e-6,rtol=2e-6)


def test_arbitrary_mask_is_rejected():
    with pytest.raises(ValueError,match='visibility'):
        verify_lpd_mask(torch.eye(4,dtype=torch.bool),4,0,2)
    m=Attention(128,2,attn_impl='abc_split_sdpa').eval()
    m.enable_kv_cache(1,10,'cpu',torch.float32)
    with pytest.raises(ValueError,match='verified LPD'):
        m.forward_inference(torch.randn(1,2,128),torch.arange(2),torch.ones(10,10,dtype=torch.bool),1,1,0)


def test_hybrid_fallback_preserves_baseline_and_restores_dispatch():
    torch.manual_seed(1)
    ref=Attention(128,2,attn_impl='contiguous').eval()
    candidate=Attention(128,2,attn_impl='abc_hybrid').eval()
    candidate.load_state_dict(ref.state_dict())
    candidate.lpd_mask_contract=True
    candidate.hybrid_policy={}
    x=torch.randn(1,2,128);mask=torch.ones(10,10,dtype=torch.bool);mask[0,1]=False
    with torch.inference_mode():
        for m in (ref,candidate):m.enable_kv_cache(1,10,'cpu',torch.float32)
        expected=ref.forward_inference(x,torch.arange(2),mask,1,1,0)
        actual=candidate.forward_inference(x,torch.arange(2),mask,1,1,0)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert candidate.attn_impl=='abc_hybrid'


def test_policy_uses_training_only_and_rejects_failed_or_tiny_wins():
    records=[]
    for name,value,passed in [('contiguous',10,True),('abc_query_mask',8,True),
                              ('fused_query',7,False),('abc_split_sdpa',9.9,True)]:
        for layer in [0,7]:
            records.append(dict(phase='train',key='2:40:197:20',impl=name,steps=20,step=19,
                layer=layer,local_passed=passed,module_ms={'samples':[value]*5}))
    records.append(dict(phase='holdout',key='2:40:197:20',impl='contiguous',steps=20,step=19,
                        layer=0,local_passed=True,module_ms={'samples':[.001]*5}))
    policy,_=select_policy(records)
    assert policy=={'2:40:197:20':'abc_query_mask'}
    assert select_policy([r for r in records if r['impl']!='abc_query_mask'])[0]=={'2:40:197:20':'contiguous'}


def test_summary_compares_hybrid_with_training_selected_fixed_path(tmp_path,monkeypatch):
    from mind_the_cache.benchmarks.fusion.stages_summary import main
    records=[]
    for phase,values in [('train',{'contiguous':10,'abc_query_mask':8}),
                         ('holdout',{'contiguous':12,'abc_query_mask':13,'abc_hybrid':14})]:
        for impl,value in values.items():
            records.append(dict(phase=phase,steps=20,output_batch=1,impl=impl,
                layer=0,step=0,local_passed=True,module_ms={'samples':[value]*5}))
    (tmp_path/'local.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    monkeypatch.setattr('sys.argv',['summarize_abc',str(tmp_path)])
    main()
    rows=[json.loads(line) for line in (tmp_path/'ablations.jsonl').read_text().splitlines()]
    comparison=next(r for r in rows if r['mechanism']=='C_vs_training_best_fixed')
    assert comparison['before']=='abc_query_mask'
    assert comparison['speedup']==pytest.approx(13/14)


@pytest.mark.cuda
@pytest.mark.parametrize('impl',ABC_VARIANTS[:-1])
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_gpu_abc_projection_cache_and_outputs(impl,dtype):
    torch.manual_seed(17)
    ref=Attention(128,2,qkv_bias=True,attn_impl='contiguous').cuda().to(dtype).eval()
    test=Attention(128,2,qkv_bias=True,attn_impl=impl).cuda().to(dtype).eval()
    test.load_state_dict(ref.state_dict());test.lpd_mask_contract=True
    prepare_weights(test,dtype)
    tol=.015 if dtype==torch.bfloat16 else .003
    with torch.inference_mode():
        for start,nc,nq in [(0,1,1),(1,2,4),(197,20,20),(210,12,12)]:
            n=nc+nq
            for m in (ref,test):
                m.enable_kv_cache(3,257,'cuda',dtype)
                m.k_cache.fill_(17);m.v_cache.fill_(-13)
            prefix=torch.randn(2,2,start,64,device='cuda',dtype=dtype)
            for m in (ref,test):
                m.k_cache[:2,:,:start].copy_(prefix);m.v_cache[:2,:,:start].copy_(prefix)
            x=torch.randn(2,n,128,device='cuda',dtype=dtype)
            mask=torch.ones(257,257,device='cuda',dtype=torch.bool)
            mask[start:start+nc,start+nc:start+n]=False
            pos=torch.arange(start,start+n,device='cuda')
            expected=ref.forward_inference(x,pos,mask,nc,nq,start)
            actual=test.forward_inference(x,pos,mask,nc,nq,start)
            torch.testing.assert_close(actual,expected,atol=tol,rtol=tol)
            for a,b in ((test.k_cache,ref.k_cache),(test.v_cache,ref.v_cache)):
                torch.testing.assert_close(a[:2,:,:start+nc],b[:2,:,:start+nc],atol=tol,rtol=tol)
            if impl!='abc_split_sdpa':
                assert torch.all(test.k_cache[:2,:,start+nc:]==17)
                assert torch.all(test.v_cache[:2,:,start+nc:]==-13)
            assert torch.all(test.k_cache[2:]==17)


@pytest.mark.cuda
def test_gpu_projection_control_and_scatter_match_exactly_under_autocast():
    torch.manual_seed(19)
    control=Attention(128,2,qkv_bias=True,attn_impl='abc_projection_control').cuda().eval()
    scatter=Attention(128,2,qkv_bias=True,attn_impl='abc_projection_scatter').cuda().eval()
    scatter.load_state_dict(control.state_dict())
    x=torch.randn(2,7,128,device='cuda')
    mask=torch.ones(257,257,dtype=torch.bool,device='cuda');mask[:3,3:7]=False
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        outputs=[]
        for m in (control,scatter):
            m.lpd_mask_contract=True;prepare_weights(m,torch.bfloat16)
            m.enable_kv_cache(2,257,'cuda',torch.bfloat16)
            outputs.append(m.forward_inference(x,torch.arange(7,device='cuda'),mask,3,4,0))
        torch.testing.assert_close(*outputs,atol=0,rtol=0)
        torch.testing.assert_close(control.k_cache[:,:,:3],scatter.k_cache[:,:,:3],atol=0,rtol=0)
