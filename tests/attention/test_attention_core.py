import json

import pytest
import torch
from mind_the_cache.benchmarks.fusion.attention_core import fp64_reference, compare, choose_cases


@pytest.mark.parametrize('additive',[False,True])
def test_fp64_reference_mask_and_full_masked_row(additive):
    q=torch.zeros(1,1,3,2,dtype=torch.bfloat16)
    k=torch.zeros(1,1,2,2,dtype=torch.bfloat16)
    v=torch.tensor([[[[2.,4.],[6.,8.]]]],dtype=torch.bfloat16)
    mask=torch.tensor([[True,False],[True,True],[False,False]])
    if additive:
        mask=torch.zeros(3,2).masked_fill(~mask,-float('inf'))
    out=fp64_reference(q,k,v,mask)
    torch.testing.assert_close(out,torch.tensor([[[[2.,4.],[4.,6.],[0.,0.]]]],dtype=torch.float64))
    assert out.dtype==torch.float64 and out.device.type=='cpu'


def test_comparison_retains_float64_precision():
    ref=torch.tensor([1.,2.],dtype=torch.float64)
    out=ref+1e-10
    result=compare(out,ref)
    assert 0<result['max_abs']<1e-9
    assert result['mismatches']==0


def test_select_failed_calls_without_duplicates(tmp_path):
    rows=[]
    for impl in ['cached_triton','fused_query']:
        rows.append(dict(impl=impl,steps=20,seed=11,offset=0,call=31,
                         checks={'output':{'passed':False}}))
    rows.append(dict(impl='contiguous',steps=20,seed=11,offset=0,call=30,
                     checks={'output':{'passed':True}}))
    (tmp_path/'identical_inputs.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    result=choose_cases(tmp_path,3)
    assert len(result)==1 and result[0]['call']==31


def test_choose_cases_requires_both_schedules(tmp_path):
    rows=[]
    for steps,call in [(20,5),(20,6),(32,7)]:
        rows.append(dict(steps=steps,seed=11,offset=0,call=call,
                         checks={'output':{'passed':False}}))
    (tmp_path/'identical_inputs.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    result=choose_cases(tmp_path,2,[20,32])
    assert [r['steps'] for r in result]==[20,32]
    with pytest.raises(ValueError,match='No captured'):
        choose_cases(tmp_path,2,[48])


def test_fp64_output_projection_head_order():
    from mind_the_cache.benchmarks.fusion.output_projection import project_fp64,merge_heads
    core=torch.tensor([[[[1.,2.],[3.,4.]],[[5.,6.],[7.,8.]]]])
    merged=merge_heads(core)
    torch.testing.assert_close(merged,torch.tensor([[[1.,2.,5.,6.],[3.,4.,7.,8.]]]))
    weight=torch.tensor([[1.,0.,2.,0.],[0.,1.,0.,3.]])
    bias=torch.tensor([0.5,-0.5])
    out=project_fp64(core,weight,bias)
    torch.testing.assert_close(out,torch.tensor([[[11.5,19.5],[17.5,27.5]]],dtype=torch.float64))
