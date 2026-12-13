"""Generate and validate the LPD spatial orders for the Pareto experiment.

``generate`` writes schedule-specific orders with the repository's own LPD order
algorithm (benchmarks/extended/lpd_order.py, proximity 1.0, repulsion 2.0, as for the released
20- and 32-step files). Unlike orders/run_lpd_order.py, every order has its own
seed, so a file can be regenerated exactly. A sidecar ``.manifest.json`` records the
parameters and the file hash.

``validate`` checks that each file holds enough complete permutations of the 256
token positions and that a generated file still matches its manifest.
"""

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mind_the_cache.benchmarks.extended.pareto import ROOT, SEQ_LEN, STEPS, digest, write

GRID = 16
PROXIMITY = 1.0
REPULSION = 2.0


def order_path(d, steps):
    return Path(d) / f"res256_steps{steps}_repulsion2.json"


def manifest_path(path):
    return path.with_name(path.name + ".manifest.json")


def group_sizes(steps):
    lookup = json.loads((ROOT / "cache/group_sizes_lookup.json").read_text())
    groups = lookup["256 resolution"][f"{steps} steps"]
    if len(groups) != steps or sum(groups) != SEQ_LEN:
        raise ValueError(f"Group sizes for {steps} steps do not cover {SEQ_LEN} tokens")
    return groups


def _one(job):
    index, seed, groups = job
    import numpy as np

    from mind_the_cache.benchmarks.extended.lpd_order import lpd_order_schedule

    random.seed(f"lpd-pareto:{seed}:{index}")
    np.random.seed((seed * 1_000_003 + index) % 2**32)
    return lpd_order_schedule(groups, GRID, PROXIMITY, REPULSION)


def generate_orders(steps, count, seed, workers):
    groups = group_sizes(steps)
    jobs = [(i, seed, groups) for i in range(count)]
    if workers == 1:
        return [_one(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_one, jobs, chunksize=64))


def check_rows(rows, need):
    """Return a list of problems with the first ``need`` orders (empty when valid)."""
    import numpy as np

    if not isinstance(rows, list):
        return ["file is not a JSON list"]
    if len(rows) < need:
        return [f"need {need} orders, found {len(rows)}"]
    try:
        arr = np.asarray(rows[:need], dtype=np.int64)
    except (TypeError, ValueError):
        return ["orders are not equal-length integer lists"]
    if arr.shape != (need, SEQ_LEN):
        return [f"expected shape ({need}, {SEQ_LEN}), found {arr.shape}"]
    bad = np.flatnonzero((np.sort(arr, axis=1) != np.arange(SEQ_LEN)).any(axis=1))
    if len(bad):
        return [f"{len(bad)} orders are not permutations of 0..{SEQ_LEN - 1} (first at index {bad[0]})"]
    return []


def validate_file(path, steps, need):
    path = Path(path)
    report = dict(steps=steps, file=str(path), need=need, problems=[])
    if not path.exists():
        report["problems"].append("missing")
        return report
    rows = json.loads(path.read_text())
    report["count"] = len(rows) if isinstance(rows, list) else None
    report["sha256"] = digest(path)
    report["problems"] += check_rows(rows, need)
    if not report["problems"]:
        import numpy as np

        arr = np.asarray(rows[:need], dtype=np.int64)
        report["distinct"] = int(len(np.unique(arr, axis=0)))
    m = manifest_path(path)
    if m.exists():
        meta = json.loads(m.read_text())
        report["generated"] = meta
        if meta.get("sha256") != report["sha256"]:
            report["problems"].append("file differs from its generation manifest")
        if meta.get("group_sizes") != group_sizes(steps):
            report["problems"].append("manifest group sizes differ from cache/group_sizes_lookup.json")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="Write orders that are missing (never overwrites)")
    g.add_argument("--orders-dir", type=Path, required=True)
    g.add_argument("--steps", type=int, nargs="+", choices=STEPS, required=True)
    g.add_argument("--count", type=int, default=50000)
    g.add_argument("--seed", type=int, default=2026)
    g.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    v = sub.add_parser("validate")
    v.add_argument("--orders-dir", type=Path, required=True)
    v.add_argument(
        "--need",
        nargs="+",
        required=True,
        metavar="STEPS=COUNT",
        help="Minimum order count per schedule, e.g. 16=50000 20=30",
    )
    v.add_argument("--report", type=Path, help="Write the validation report as JSON")
    a = p.parse_args(argv)
    if a.command == "generate":
        if a.count < 1 or a.workers < 1:
            p.error("count and workers must be positive")
        a.orders_dir.mkdir(parents=True, exist_ok=True)
        for s in a.steps:
            path = order_path(a.orders_dir, s)
            if path.exists():
                print(f"{path} exists; not regenerated")
                continue
            print(f"Generating {a.count} orders for {s} steps with {a.workers} workers", flush=True)
            rows = generate_orders(s, a.count, a.seed, a.workers)
            problems = check_rows(rows, a.count)
            if problems:
                raise SystemExit(f"Generated {s}-step orders are invalid: {problems}")
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(rows))
            tmp.replace(path)
            write(
                manifest_path(path),
                dict(
                    steps=s,
                    count=a.count,
                    seed=a.seed,
                    grid=GRID,
                    proximity_threshold=PROXIMITY,
                    repulsion_threshold=REPULSION,
                    group_sizes=group_sizes(s),
                    generator="benchmarks/extended/lpd_order.py",
                    generator_sha256=digest(ROOT / "benchmarks/extended/lpd_order.py"),
                    sha256=digest(path),
                ),
            )
            print(f"Wrote {path}")
        return
    needs = {}
    for item in a.need:
        s, _, n = item.partition("=")
        if not (s.isdigit() and n.isdigit()) or int(s) not in STEPS or int(n) < 1:
            p.error(f"Bad --need item {item!r}")
        needs[int(s)] = max(needs.get(int(s), 0), int(n))
    reports = [validate_file(order_path(a.orders_dir, s), s, n) for s, n in sorted(needs.items())]
    for r in reports:
        status = "OK" if not r["problems"] else "FAIL: " + "; ".join(r["problems"])
        print(
            f"{r['steps']:>2} steps: {status} ({r.get('count')} orders, {r.get('distinct', '?')} distinct "
            f"of first {r['need']})"
        )
    if a.report:
        write(a.report, dict(orders=reports))
    if any(r["problems"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
