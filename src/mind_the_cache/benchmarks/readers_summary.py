"""Summarize completed reader-sweep runs on the CPU, rejecting incomplete or inconsistent records."""
import argparse
import csv
import io
import json
import math
import re
import statistics
from pathlib import Path
from collections import defaultdict

PROJ = ('LPD::Attn_QKV_Proj', 'LPD::Context_Projection', 'LPD::Query_Projection')
ATTN = ('LPD::Attn_Joint_SDPA', 'LPD::Attn_Query_Buffer_Triton')
FUSED = ('LPD::Attn_Fused_Projection_Attention', 'LPD::Query_Projection_Attention')
WRITE = 'LPD::Attn_KVCache_Update'
OUT = 'LPD::Attn_Out_Proj'
# Absence of a separately measurable component is represented as blank, not zero.
EXPECTED = {
    'contiguous': (PROJ[0], ATTN[0], WRITE, OUT),
    'query_buffer_triton': (PROJ[0], ATTN[1], WRITE, OUT),
    'fused_query': (FUSED[0], OUT),
    'projection_separate': (PROJ[1], PROJ[2], ATTN[1], WRITE, OUT),
    'projection_fused': (PROJ[1], WRITE, FUSED[1], OUT),
}
CORE = {'dram__bytes_read.sum':'dram_read', 'dram__bytes_write.sum':'dram_write',
        'lts__t_sectors_op_read.sum':'l2_read', 'lts__t_sectors_op_write.sum':'l2_write',
        'launch__registers_per_thread':'registers_per_thread'}
OPTIONAL = {'sm__warps_active.avg.pct_of_peak_sustained_active':'achieved_occupancy_pct',
            'sm__throughput.avg.pct_of_peak_sustained_elapsed':'sm_throughput_pct'}


def finite(x):
    v = float(x)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f'Invalid nonnegative measurement {x!r}')
    return v


def component_trial(scopes, impl, batch, calls=None):
    required = EXPECTED[impl]
    for key in required:
        if key not in scopes or scopes[key]['calls'] < 1:
            raise ValueError(f'{impl}: missing timing scope {key}')
        if calls is not None and scopes[key]['calls'] != calls:
            raise ValueError(f'{impl}: {key}: expected {calls} calls, got {scopes[key]["calls"]}')
    disallowed = (set(PROJ + ATTN + FUSED + (WRITE, OUT)) - set(required)) & scopes.keys()
    if disallowed:
        raise ValueError(f'{impl}: unexpected component scopes {disallowed}')
    vals = {key: finite(scopes[key]['total_ms']) / batch for key in required}
    result = {}
    for name, keys in [('separate_projection', PROJ), ('attention_only', ATTN),
                       ('fused_projection_attention', FUSED), ('cache_write', (WRITE,)),
                       ('output_projection', (OUT,))]:
        present = [vals[k] for k in keys if k in vals]
        if present:
            result[name+'_ms_per_image'] = sum(present)
    result['projection_attention_cache_ms_per_image'] = sum(v for k,v in vals.items() if k != OUT)
    # Context/query projection times remain visible separately.
    for k,v in vals.items(): result[k+'_ms_per_image'] = v
    return result


def component_medians(trials, impl, batch, calls=None):
    if not trials: raise ValueError('No component measurements')
    rows = [component_trial(t, impl, batch, calls) for t in trials]
    return {k:statistics.median(r[k] for r in rows) for k in rows[0]}


def group_full(d):
    if not d.get('complete'): raise ValueError('Incomplete full-image run')
    expected = {(b,i,t) for b in d['batches'] for i in d['readers'] for t in range(d['expected_repeats'])}
    observed = [(r['batch'],r['impl'],r['block']) for r in d['rows']]
    if set(observed)!=expected or len(observed)!=len(expected): raise ValueError('Missing or duplicate matched timing trial')
    expected_c = {(b,i,t) for b in d['batches'] for i in d['readers'] for t in range(d['expected_component_repeats'])}
    observed_c = [(r['batch'],r['impl'],r['block']) for r in d['component_rows']]
    if set(observed_c)!=expected_c or len(observed_c)!=len(expected_c): raise ValueError('Missing or duplicate component timing trial')
    groups=defaultdict(list); comps=defaultdict(list)
    for r in d['rows']: groups[r['batch'],r['impl']].append(finite(r['ms_per_image']))
    for r in d['component_rows']: comps[r['batch'],r['impl']].append(r['scopes'])
    return groups,comps


def metric_value(metric, unit, value):
    v=finite(value.replace(',',''))
    if metric in ('l2_read','l2_write'):
        scales={'sector':32,'Ksector':32000,'Msector':32000000,'Gsector':32000000000}
    elif metric in ('dram_read','dram_write'):
        scales={'byte':1,'Kbyte':1e3,'Mbyte':1e6,'Gbyte':1e9}
    elif metric=='registers_per_thread':
        scales={'':1,'register/thread':1,'registers/thread':1,'register':1}
    else:
        scales={'%':1,'percent':1}
    if unit not in scales: raise ValueError(f'Unexpected unit {unit!r} for {metric}')
    return v*scales[unit]


def parse_ncu(path, requested=None):
    text=path.read_text(errors='replace'); start=text.find('"ID"')
    if start<0: raise ValueError(f'No Nsight CSV header: {path}')
    rows=csv.DictReader(io.StringIO(text[start:]))
    by_kernel=defaultdict(dict)
    keymap=CORE|OPTIONAL
    for r in rows:
        metric=r.get('Metric Name')
        if metric not in keymap: continue
        key=(r['ID'],r.get('Kernel Name',''),r.get('Process ID',''),r.get('Context',''),r.get('Stream',''))
        name=keymap[metric]
        if name in by_kernel[key]: raise ValueError(f'Duplicate counter {key} {name}: {path}')
        by_kernel[key][name]=metric_value(name,r.get('Metric Unit') or '',r['Metric Value'])
    if not by_kernel: raise ValueError(f'No requested metrics: {path}')
    expected=set(CORE.values())
    optional=set().union(*(m.keys() for m in by_kernel.values()))-expected
    if requested:
        if not set(CORE).issubset(requested) or not set(requested).issubset(keymap):
            raise ValueError(f'Unexpected requested metric set: {requested}')
        requested_names={keymap[k] for k in requested}
        if expected|optional != requested_names:
            raise ValueError(f'Profiler did not return the entire requested metric set: {path}')
    for k,m in by_kernel.items():
        if set(m)!=expected|optional: raise ValueError(f'Missing metrics for {k}: {path}')
    return by_kernel


def write(root,name,rows):
    path=root/name
    if not rows:
        if path.exists(): path.unlink()
        return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def summarize(root):
    full=[]; full_components=[]; layers=[]; counters=[]; kernels=[]
    for path in sorted(root.glob('*.json')):
        d=json.loads(path.read_text())
        if 'whole_layer_ms_per_batch' in d:
            shape=d['shape']; b=shape['batch']; row=dict(shape,source=path.name,device=d['metadata']['device'])
            raw=d['whole_layer_ms_per_batch']; comp=d['component_ms_per_batch']
            if not raw or len(raw)!=len(comp): raise ValueError(f'Incomplete layer trials: {path}')
            row['whole_layer_ms_per_image']=statistics.median(finite(v) for v in raw)/b
            row['min_ms_per_image']=min(raw)/b;row['max_ms_per_image']=max(raw)/b
            row.update(component_medians(comp,shape['impl'],b,calls=1))
            if d['resources']:
                row.update({k:d['resources'][k] for k in ('registers_per_thread','spill_slots','shared_memory_bytes','projection_tile_rows','attention_tile_rows')})
            layers.append(row)
        elif d.get('rows') and 'ms_per_image' in d['rows'][0]:
            groups,comps=group_full(d)
            for (b,impl),vals in groups.items():
                ident=dict(source=path.name,device=d['metadata']['device'],steps=d['steps'],batch=b,impl=impl)
                full.append(dict(**ident,median_ms_per_image=statistics.median(vals),min_ms=min(vals),max_ms=max(vals),n=len(vals)))
                full_components.append(dict(**ident,**component_medians(comps[b,impl],impl,b,calls=d['steps']*d['layers'])))
    for path in sorted(root.glob('ncu_*.csv')):
        match=re.fullmatch(r'ncu_b(\d+)_s(\d+)_(.+)_cache(none|all)',path.stem)
        if not match: continue
        b,step,impl,cache=match.groups(); b=int(b); step=int(step)
        meta=json.loads(path.with_suffix('.json').read_text()); shape=meta['shape']
        if (shape['batch'],shape['step'],shape['impl'])!=(b,step,impl): raise ValueError(f'Counter metadata mismatch: {path}')
        by_kernel=parse_ncu(path, meta.get('requested_ncu_metrics'))
        ident=dict(device=meta['metadata']['device'],batch=b,step=step,impl=impl,cache=cache,
                   workload='synthetic layer per step' if shape['synthetic'] else 'full pretrained generation')
        for k,metrics in by_kernel.items():
            kernels.append(dict(**ident,kernel_id=k[0],kernel_name=k[1],process_id=k[2],context=k[3],stream=k[4],**metrics))
        row=dict(**ident,kernels=len(by_kernel))
        for key in ('dram_read','dram_write','l2_read','l2_write'):
            row[key+'_bytes_per_image']=sum(m[key] for m in by_kernel.values())/b
        row['dram_total_bytes_per_image']=row['dram_read_bytes_per_image']+row['dram_write_bytes_per_image']
        row['l2_total_bytes_per_image']=row['l2_read_bytes_per_image']+row['l2_write_bytes_per_image']
        row['max_registers_per_thread']=max(m['registers_per_thread'] for m in by_kernel.values())
        counters.append(row)
    for name,rows in [('full_summary.csv',full),('full_components.csv',full_components),('layer_summary.csv',layers),('counter_summary.csv',counters),('kernel_counters.csv',kernels)]:
        write(root,name,rows)
    print(f'Summarized {len(full)} full-image rows, {len(layers)} layer rows, {len(counters)} counter rows.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='folder holding the reader-sweep JSON records')
    summarize(parser.parse_args(argv).root)
