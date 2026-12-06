"""Summarize paired stage ablations and independently measured hybrid behavior."""
import argparse
import json
from pathlib import Path
import numpy as np
from mind_the_cache.benchmarks.fusion.proposals_summary import paired_speedup

PAIRS = (
    ('A_store', 'abc_projection_control', 'abc_projection_scatter'),
    ('B_arithmetic_mask', 'query_buffer_triton', 'abc_query_mask'),
    ('B_two_unmasked_calls', 'contiguous', 'abc_split_sdpa'),
    ('AB_arithmetic_mask', 'abc_projection_scatter', 'abc_projection_scatter_mask'),
    ('C_hybrid', 'contiguous', 'abc_hybrid'),
)


def paired_totals(rows):
    ordered = sorted(rows, key=lambda r: (r['layer'], r['step']))
    if not ordered or any('module_ms' not in r for r in ordered):
        return None
    return {scope: np.array([r[scope]['samples'] for r in ordered]).sum(0)
            for scope in ('projection_cache_ms', 'attention_core_ms', 'projection_attention_ms', 'module_ms')
            if all(scope in r for r in ordered)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in (args.directory/'local.jsonl').read_text().splitlines()]
    groups = {}
    for row in rows:
        groups.setdefault((row['phase'], row['steps'], row['output_batch']), {}).setdefault(row['impl'], []).append(row)
    ablations=[]
    fixed_selection={}
    for (phase, steps, batch), variants in sorted(groups.items(), key=lambda item:
                                                 (item[0][0]!='train', item[0][1], item[0][2])):
        valid = {impl: paired_totals(values) for impl, values in variants.items()}
        base_calls = {(r['layer'],r['step']) for r in variants.get('contiguous', [])}
        valid = {impl: stats for impl, stats in valid.items() if stats is not None
                 and {(r['layer'], r['step']) for r in variants[impl]} == base_calls}
        if phase == 'train':
            eligible = [name for name in valid if all(r.get('local_passed', False) for r in variants[name])]
            if eligible:
                fixed_selection[steps,batch] = min(eligible, key=lambda name: valid[name]['module_ms'].mean())
        pairs=list(PAIRS)
        if phase == 'holdout' and (steps,batch) in fixed_selection:
            pairs.append(('C_vs_training_best_fixed', fixed_selection[steps,batch], 'abc_hybrid'))
        for name,before,after in pairs:
            if before not in valid or after not in valid:
                continue
            for scope in valid[before].keys() & valid[after].keys():
                ratio,interval=paired_speedup(valid[before][scope],valid[after][scope])
                record=dict(phase=phase, steps=steps, batch=batch, mechanism=name, scope=scope,
                    before=before, after=after, speedup=ratio, paired_bootstrap_interval=interval,
                    local_checks_passed=all(r.get('local_passed',False) for impl in (before,after) for r in variants[impl]),
                    measurement='Sum of captured representative-layer calls, not full-model latency')
                ablations.append(record)
    (args.directory/'ablations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in ablations))
    print('Attention-path ablations on fresh heldout inputs (speedup > 1 is faster).')
    print('Sums cover captured layers; numerical replay status is separate. No FID measured.')
    for row in ablations:
        scopes = ('module_ms',) if row['mechanism'].startswith('C_') else (
            ('projection_cache_ms','projection_attention_ms') if row['mechanism']=='A_store'
            else ('attention_core_ms','module_ms'))
        if row['phase']=='holdout' and row['scope'] in scopes:
            lo,hi=row['paired_bootstrap_interval']
            print(f"{row['steps']:2} steps batch {row['batch']:2}: {row['mechanism']:25} "
                  f"{row['scope']:24} {row['speedup']:.3f}x [{lo:.3f}, {hi:.3f}] "
                  f"local checks={'pass' if row['local_checks_passed'] else 'FAIL'}")
    print('\nFull-generation timing versus CONTIGUOUS SDPA (includes decoding):')
    from mind_the_cache.benchmarks.fusion.proposals_summary import main as summarize
    import sys
    import io
    import contextlib
    previous=sys.argv
    try:
        sys.argv=['summarize_proposals',str(args.directory)]
        with contextlib.redirect_stdout(io.StringIO()):
            summarize()  # Also writes timing_final.csv.
    finally:
        sys.argv=previous
    path=args.directory/'timing_final.jsonl'
    if path.exists():
        timing=[json.loads(line) for line in path.read_text().splitlines()]
        timing=[r for r in timing if 'wall_ms' in r]
        controls={(r['steps'],r['output_batch']):r for r in timing if r['impl']=='contiguous'}
        complete=args.directory/'COMPLETE.json'
        gates=json.loads(complete.read_text()).get('original_correctness',{}) if complete.exists() else {}
        print('steps batch implementation                    ms/image speedup  replay')
        for row in timing:
            control=controls.get((row['steps'],row['output_batch']))
            if control is None:continue
            ratio,_=paired_speedup(control['wall_ms']['samples'],row['wall_ms']['samples'])
            gate='pass' if gates.get(row['impl']) is True else 'FAIL/unknown'
            print(f"{row['steps']:5} {row['output_batch']:5} {row['impl']:30} "
                  f"{row['wall_ms']['median']/row['output_batch']:8.3f} {ratio:6.3f}x {gate}")
