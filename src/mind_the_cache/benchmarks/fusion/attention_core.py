"""Compare the shared attention core on exact captured Q/K/V, before projection.

Choose failing local-replay calls from a previous numerics directory. Reconstruct
baseline history once per case, save the exact Q/K/V/mask and all core outputs.
FP64 uses explicit CPU matrix products/softmax, independent of SDPA and Triton.
This diagnostic does not relax gates, tune, time, or generate FID samples.
"""
import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.assets import REQUIRED, resolve
from mind_the_cache.cache.schedule import group_size_table
from mind_the_cache.model import load_state, lpd
from mind_the_cache.benchmarks.fusion.proposals import mask_for


def fp64_reference(q, k, v, mask):
    q,k,v=[t.detach().to(device='cpu',dtype=torch.float64) for t in (q,k,v)]
    scores=(q@k.transpose(-2,-1))*(q.shape[-1]**-0.5)
    if mask is not None:
        mask=mask.detach().cpu()
        if mask.dtype==torch.bool:
            scores=scores.masked_fill(~mask,-float('inf'))
        else:
            scores=scores+mask.double()
    probabilities=torch.softmax(scores,dim=-1).nan_to_num(0.)
    return probabilities@v


def compare(actual, reference):
    a,r=actual.detach().cpu().double(),reference.detach().cpu().double()
    delta=(a-r).abs()
    finite=bool(torch.isfinite(a).all() and torch.isfinite(r).all())
    flat=int(delta.nan_to_num(posinf=float('inf')).argmax())
    index=[]
    for size in reversed(a.shape):
        index.insert(0,flat%size);flat//=size
    index=tuple(index)
    return dict(max_abs=delta.max().item() if finite else None,
        relative_l2=((a-r).norm()/r.norm().clamp_min(1e-30)).item() if finite else None,
        mismatches=int((~torch.isfinite(delta)|(delta>0.05+0.05*r.abs())).sum()),
        elements=a.numel(),finite=finite,worst_index=list(index),
        actual_at_worst=a[index].item() if finite else None,
        reference_at_worst=r[index].item() if finite else None)


def choose_cases(directory, limit, required_steps=()):
    unique={}
    for line in (directory/'identical_inputs.jsonl').read_text().splitlines():
        row=json.loads(line)
        if not row['checks']['output']['passed']:
            key=(row['steps'],row['seed'],row['offset'],row['call'])
            if key not in unique:
                unique[key]=row
    if not unique:
        raise ValueError('No identical-input failing calls found; supply the run that recorded failures')
    available=list(unique.values())
    selected=[]
    for steps in required_steps:
        match=next((row for row in available if row['steps']==steps),None)
        if match is None:
            raise ValueError(f'No captured identical-input failure for {steps} steps in {directory}')
        if match not in selected:
            selected.append(match)
    if limit<len(selected):
        raise ValueError('max-cases must accommodate all required schedules')
    return (selected+[row for row in available if row not in selected])[:limit]


class StopCapture(Exception):
    pass


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=None, help='asset manifest (default: the one written by prepare)')
    p.add_argument('--diagnostics',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-cases',type=int,default=3)
    p.add_argument('--require-steps',type=int,nargs='*',default=[])
    args=p.parse_args(argv)
    if args.max_cases<1: p.error('max-cases must be positive')
    cases=choose_cases(args.diagnostics,args.max_cases,args.require_steps)
    args.output.mkdir(parents=True,exist_ok=False)
    if not torch.cuda.is_available(): p.error('CUDA required')
    import triton
    from mind_the_cache.attention.query_kernel import run_attention
    assets={k: str(v) for k, v in resolve(args.assets, names=REQUIRED).items()}
    model=lpd.lpd_l().cuda().eval().requires_grad_(False)
    checkpoint=load_state(assets['checkpoint'])
    model.load_state_dict(checkpoint['model']);del checkpoint
    schedules=group_size_table()['256 resolution']
    torch.backends.cuda.matmul.allow_tf32=False
    metadata=dict(torch=torch.__version__,triton=triton.__version__,gpu=torch.cuda.get_device_name(0),
        source=str(args.diagnostics.resolve()),cases=cases,
        reference='CPU float64 matmul + softmax + matmul; before output projection',
        tolerances=dict(atol=0.05,rtol=0.05))
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    for number,case in enumerate(cases):
        steps,seed,offset,target=[case[k] for k in ('steps','seed','offset','call')]
        order_key='orders' if steps==20 else f'orders_{steps}'
        order=torch.tensor(json.loads(Path(assets[order_key]).read_text())[offset:offset+1],
                           device='cuda',dtype=torch.long)
        mask=mask_for(schedules[f'{steps} steps'])
        kwargs=dict(bsz=1,cfg=4.8,cfg_schedule='linear',labels=torch.tensor([offset%1000],device='cuda'),
                    orders=order,group_sizes=schedules[f'{steps} steps'],attn_mask=mask)
        originals=[];count=0;capture={}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            torch.manual_seed(seed)
            teacher=model.sample_tokens(**kwargs)
            for layer,block in enumerate(model.blocks):
                attn=block.attn;fn=attn.forward_inference
                originals.append((attn,fn))
                def wrapped(x,pos,attn_mask=None,num_new_ctx=None,num_query_tokens=None,cache_start=None,
                            _attn=attn,_fn=fn,_layer=layer):
                    nonlocal count
                    call=count;count+=1
                    if call!=target:
                        return _fn(x,pos,attn_mask,num_new_ctx,num_query_tokens,cache_start)
                    b,n,c=x.shape
                    projected=_attn.qkv(x).reshape(b,n,3,_attn.num_heads,_attn.head_dim).permute(2,0,3,1,4)
                    q,k,v=projected.unbind(0)
                    q,k=_attn.q_norm(q),_attn.k_norm(k)
                    # Preserve the baseline cache pitch/layout, not a concatenated
                    # layout that could change SDPA backend selection.
                    cache_k=_attn.k_cache.clone();cache_v=_attn.v_cache.clone()
                    cache_k[:,:,cache_start:cache_start+n].copy_(k)
                    cache_v[:,:,cache_start:cache_start+n].copy_(v)
                    full_k=cache_k[:,:,:cache_start+n]
                    full_v=cache_v[:,:,:cache_start+n]
                    step_mask=attn_mask[pos,:cache_start+n] if attn_mask is not None else None
                    # Save a reusable fixture before any implementation runs.
                    fixture=dict(q=q.cpu(),k=full_k.cpu(),v=full_v.cpu(),
                        local_k=k.cpu(),local_v=v.cpu(),
                        mask=step_mask.cpu() if step_mask is not None else None,
                        cache_start=cache_start,num_new_ctx=num_new_ctx,x=x.cpu(),
                        projection_weight=_attn.qkv.weight.cpu(),projection_bias=_attn.qkv.bias.cpu(),
                        output_weight=_attn.proj.weight.cpu(),output_bias=_attn.proj.bias.cpu(),
                        case=case)
                    torch.save(fixture,args.output/f'case-{number}-inputs.pt')
                    reference=fp64_reference(q,full_k,full_v,step_mask)
                    outputs={'fp64_cpu':reference, 'fp64_rounded_to_bf16':reference.to(torch.bfloat16)}
                    failures={}
                    with torch.autocast('cuda',enabled=False):
                        outputs['sdpa_default']=F.scaled_dot_product_attention(q,full_k,full_v,attn_mask=step_mask)
                        for name,backend in [('sdpa_math',SDPBackend.MATH),('sdpa_flash',SDPBackend.FLASH_ATTENTION),
                                             ('sdpa_efficient',SDPBackend.EFFICIENT_ATTENTION)]:
                            try:
                                with sdpa_kernel(backend):
                                    outputs[name]=F.scaled_dot_product_attention(q,full_k,full_v,attn_mask=step_mask)
                            except RuntimeError as exc:
                                failures[name]=str(exc)
                        # FP32 SDPA helps characterize low precision backend differences.
                        with sdpa_kernel(SDPBackend.MATH):
                            outputs['sdpa_fp32_math']=F.scaled_dot_product_attention(
                                q.float(),full_k.float(),full_v.float(),attn_mask=step_mask)
                    shadow=copy.deepcopy(_attn)
                    for precise in (False,True):
                        shadow.precise_attention=precise
                        shadow.kernel_config=(32,4)
                        name='triton_precise' if precise else 'triton'
                        try:
                            # Same q/k/v, no fused projection and no output projection.
                            outputs[name]=run_attention(shadow,x,cache_start,num_new_ctx,step_mask,(q,k,v))
                        except Exception as exc:
                            failures[name]=f'{type(exc).__name__}: {exc}'
                    report=dict(case=case,layer=_layer,before_output_projection=True,
                        versus_fp64={name:compare(out,reference) for name,out in outputs.items() if name!='fp64_cpu'},
                        versus_sdpa={name:compare(out,outputs['sdpa_default']) for name,out in outputs.items()
                                     if name.startswith('triton')},backend_failures=failures,
                        projection='All implementations consume exactly the same baseline-projected BF16 Q/K/V.')
                    torch.save({name:out.detach().cpu() for name,out in outputs.items()},args.output/f'case-{number}-outputs.pt')
                    (args.output/f'case-{number}-report.json').write_text(json.dumps(report,indent=2))
                    print(json.dumps(report,indent=2),flush=True)
                    capture['done']=True
                    raise StopCapture()
                attn.forward_inference=wrapped
            try:
                model.sample_tokens(**kwargs,teacher_tokens=teacher)
            except StopCapture:
                pass
            finally:
                for attn,fn in originals: attn.forward_inference=fn
                model.disable_kv_cache()
            if not capture: raise RuntimeError(f'Call {target} was not reached')
    (args.output/'COMPLETE.json').write_text(json.dumps(dict(cases=len(cases),
        next_action='Inspect errors versus independent FP64 before changing kernels or rerunning evaluation.'),indent=2))
