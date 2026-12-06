"""Offline conservative selection on training timings, with no holdout fitting."""
import numpy as np


def select_policy(records, minimum_speedup=1.02):
    groups = {}
    for row in records:
        if row['phase'] != 'train':
            continue
        groups.setdefault(row['key'], {}).setdefault(row['impl'], []).append(row)
    policy, decisions = {}, []
    for key, variants in groups.items():
        base = variants.get('contiguous', [])
        if not base or any('module_ms' not in r for r in base):
            continue
        base = sorted(base, key=lambda r: (r['steps'], r['step'], r['layer']))
        ids = [(r['steps'], r['step'], r['layer']) for r in base]
        b = np.array([r['module_ms']['samples'] for r in base])
        winner, best = 'contiguous', float(b.mean())
        for name, rows in variants.items():
            if name in ('contiguous', 'abc_hybrid'):
                continue
            rows = sorted(rows, key=lambda r: (r['steps'], r['step'], r['layer']))
            if [(r['steps'], r['step'], r['layer']) for r in rows] != ids:
                continue
            if any(not r.get('local_passed', False) or 'module_ms' not in r for r in rows):
                continue
            c = np.array([r['module_ms']['samples'] for r in rows])
            if c.shape != b.shape:
                continue
            # Resample paired trials independently within each captured call.
            rng = np.random.default_rng(817)
            indices = rng.integers(0, b.shape[1], (1000, *b.shape))
            layers = np.arange(b.shape[0])[None, :, None]
            ratios = b[layers, indices].mean((1, 2)) / c[layers, indices].mean((1, 2))
            ratio, low = float(b.mean()/c.mean()), float(np.quantile(ratios, .025))
            if ratio >= minimum_speedup and low > 1.0 and c.mean() < best:
                winner, best = name, float(c.mean())
        policy[key] = winner
        decisions.append(dict(key=key, selected=winner, training_speedup=float(b.mean()/best),
                              measured_calls=len(base)))
    return policy, decisions
