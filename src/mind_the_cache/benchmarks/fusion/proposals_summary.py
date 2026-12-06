"""Summarize the clean paired trials; never mix profiling and clean timing."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def paired_speedup(base, candidate, resamples=2000):
    base, candidate = np.asarray(base), np.asarray(candidate)
    if base.shape != candidate.shape or base.ndim != 1 or len(base) < 2:
        raise ValueError('Need at least two matched timing trials')
    rng = np.random.default_rng(123)
    indices = rng.integers(0, len(base), size=(resamples, len(base)))
    ratios = base[indices].mean(1) / candidate[indices].mean(1)
    return float(base.mean()/candidate.mean()), np.quantile(ratios, [0.025,0.975]).tolist()


def main(argv=None):
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('directory', type=Path)
    args=parser.parse_args(argv)
    for filename in ('timing_fixed.jsonl', 'timing_final.jsonl'):
        path=args.directory/filename
        if not path.exists():
            continue
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        valid={(r['impl'],r['steps'],r['output_batch']):r for r in rows if 'wall_ms' in r}
        report=[]
        for (impl,steps,batch),row in valid.items():
            baseline=valid.get(('baseline',steps,batch))
            if baseline is None:
                continue
            ratio, interval=paired_speedup(baseline['wall_ms']['samples'],row['wall_ms']['samples'])
            report.append(dict(impl=impl,steps=steps,batch=batch,
                median_ms_per_image=row['wall_ms']['median']/batch,
                throughput=row['images_per_second'], speedup_ratio_of_means=ratio,
                paired_bootstrap_low=interval[0],paired_bootstrap_high=interval[1],
                peak_allocated_mb=row['peak_allocated_mb']['maximum']))
        if report:
            with (args.directory/(path.stem+'.csv')).open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(report[0]))
                writer.writeheader();writer.writerows(report)
            for row in report:
                print(json.dumps(row))
        # Matched controls, not just comparisons to the original baseline.
        for steps,batch in sorted({(s,b) for _,s,b in valid}):
            for before,after,mechanism in [
                ('indexed_control','contiguous','indexed_vs_contiguous'),
                ('contiguous','cached_triton','sdpa_vs_triton_same_cache'),
                ('cached_triton','query_buffer_triton','remove_temporary_cache_copy'),
                ('query_buffer_triton','fused_query','fuse_projection_attention')]:
                if (before,steps,batch) in valid and (after,steps,batch) in valid:
                    ratio,ci=paired_speedup(valid[before,steps,batch]['wall_ms']['samples'],
                                            valid[after,steps,batch]['wall_ms']['samples'])
                    print(json.dumps(dict(mechanism=mechanism,steps=steps,batch=batch,
                                          speedup=ratio,paired_bootstrap_interval=ci)))
