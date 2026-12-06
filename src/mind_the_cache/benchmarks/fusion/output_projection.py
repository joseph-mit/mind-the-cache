"""Apply one identical BF16 output projection to saved attention core outputs.

Compare with (1) fully FP64 attention+projection using checkpoint FP32 weights,
and (2) the same BF16 GPU projection of correctly rounded FP64 attention. The
second reference isolates amplification of attention rounding from projection
rounding. This also supports older fixtures without saved output weights.
"""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from mind_the_cache.assets import REQUIRED, resolve
from mind_the_cache.benchmarks.fusion.attention_core import compare
from mind_the_cache.model import load_state


def merge_heads(core):
    b,h,n,d=core.shape
    return core.transpose(1,2).reshape(b,n,h*d)


def project_fp64(core,weight,bias):
    return F.linear(merge_heads(core.detach().cpu().double()),weight.detach().cpu().double(),
                    bias.detach().cpu().double() if bias is not None else None)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--core',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=None, help='asset manifest (default: the one written by prepare)')
    args=p.parse_args(argv)
    if not torch.cuda.is_available(): p.error('CUDA required')
    files=sorted(args.core.glob('case-*-inputs.pt'))
    if not files: p.error(f'No core fixtures in {args.core}')
    args.output.mkdir(parents=True,exist_ok=False)
    checkpoint=None
    reports=[]
    with torch.inference_mode():
        for path in files:
            name=path.name.removesuffix('-inputs.pt')
            fixture=torch.load(path,map_location='cpu',weights_only=True)
            core=torch.load(args.core/(name+'-outputs.pt'),map_location='cpu',weights_only=True)
            if 'output_weight' in fixture:
                weight,bias=fixture['output_weight'],fixture['output_bias']
            else:
                if checkpoint is None:
                    assets={k: str(v) for k, v in resolve(args.assets, names=REQUIRED).items()}
                    checkpoint=load_state(assets['checkpoint'])['model']
                layer=fixture['case']['layer']
                weight=checkpoint[f'blocks.{layer}.attn.proj.weight']
                bias=checkpoint.get(f'blocks.{layer}.attn.proj.bias')
            projection=torch.nn.Linear(weight.shape[1],weight.shape[0],bias=bias is not None).cuda().eval()
            projection.weight.copy_(weight)
            if bias is not None: projection.bias.copy_(bias)
            full_reference=project_fp64(core['fp64_cpu'],weight,bias)
            projected={}
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for backend,output in core.items():
                    # All methods feed the same dtype, projection weights and
                    # shape. FP32/FP64 core results are explicitly rounded first.
                    projected[backend]=projection(merge_heads(output).cuda().to(torch.bfloat16)).cpu()
            rounded_reference=projected['fp64_cpu']
            comparisons={}
            for backend,output in projected.items():
                comparisons[backend]=dict(vs_full_fp64=compare(output,full_reference),
                    vs_same_projection_of_rounded_fp64=compare(output,rounded_reference),
                    vs_default_sdpa=compare(output,projected['sdpa_default']))
            report=dict(case=fixture['case'],references=dict(
                full_fp64='CPU FP64 attention and projection with original checkpoint weights',
                matched_projection='Identical BF16 GPU projection of rounded FP64 attention'),
                comparisons=comparisons)
            reports.append(report)
            (args.output/(name+'-projection.json')).write_text(json.dumps(report,indent=2))
            torch.save(dict(outputs=projected,full_fp64=full_reference),args.output/(name+'-projection.pt'))
            print(json.dumps(report,indent=2),flush=True)
    (args.output/'COMPLETE.json').write_text(json.dumps(dict(cases=len(reports)),indent=2))
