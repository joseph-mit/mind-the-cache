"""Replay predeclared search orders against the costs of fully measured target trials."""
import argparse
import json
import math
from pathlib import Path


def score(order, timing, budget, diagnostic, initial_cost=0.0):
    from mind_the_cache.records import nonnegative
    for name, value in (("budget", budget), ("diagnostic", diagnostic), ("initial_cost", initial_cost)):
        nonnegative(value, name)
    if len(order) != len(set(order)):
        raise ValueError("Candidate order contains duplicates")
    common = ["released","HH-masked"]
    spent, incumbent, best = initial_cost, None, math.inf
    events = [dict(initial_cost_s=initial_cost, finished_at_s=spent, within_budget=spent <= budget,
                   incumbent=None)] if initial_cost else []
    def charge(cell):
        nonlocal spent, incumbent, best
        cost = (timing["parity_wall_s"][cell] + timing["failed_trial_wall_s"].get(cell,0.)
                + timing.get("initial_warmup_wall_s", {}).get(cell, 0.)
                + sum(t["trial_wall_s"] for t in timing["timings"] if t["cell"] == cell))
        nonnegative(cost, f"trial cost {cell}")
        spent += cost
        latency = timing["median_full_ms"].get(cell)
        if cell in timing.get("failures", {}) or ("parity" in timing and not timing["parity"].get(cell, {}).get("passed")):
            latency = None
        if latency is not None:
            nonnegative(latency, f"latency {cell}")
        if spent <= budget and latency is not None and latency < best:
            incumbent, best = cell, latency
        events.append(dict(cell=cell, finished_at_s=spent, within_budget=spent <= budget,
                           correct_full_ms=latency, incumbent=incumbent))
    for c in common:
        if spent >= budget:
            break
        charge(c)
    # All policies start with the same deployed baselines. Charge each policy for its own
    # extra evidence, even if a diagnostic uses up the rest of the budget.
    if spent < budget and diagnostic:
        spent += diagnostic
        events.append(dict(diagnostic_s=diagnostic, finished_at_s=spent, within_budget=spent<=budget,
                           incumbent=incumbent))
    for c in order:
        if spent >= budget:
            break
        if c not in common:
            charge(c)
    return dict(budget_s=budget, best_cell=incumbent, best_full_ms=None if incumbent is None else best,
                trace=events)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ranking",type=Path)
    ap.add_argument("timings",type=Path)
    ap.add_argument("--budget",type=float,required=True,help="Seconds including both common baselines")
    ap.add_argument("--out",type=Path,required=True)
    opt = ap.parse_args(argv)
    ranking = json.loads(opt.ranking.read_text())
    timing = json.loads(opt.timings.read_text())
    match = (ranking["target_steps"] == timing["steps"] and
             all(ranking[k] == timing[k] for k in ("gpu","output_batch","resolution","seed")))
    if not match or not timing.get("complete") or timing["internal_batch"] != 2*timing["output_batch"]:
        ap.error("Need completed guided target measurements matching the ranking configuration and seed")
    if opt.budget <= 0:
        ap.error("The budget must be positive")
    needed = {c for order in ranking["order"].values() for c in order}
    if not (needed | {"released"}) <= set(timing["parity_wall_s"]):
        ap.error("All ranked and common candidates must have recorded verification costs")
    result = {p: score(order,timing,opt.budget,0. if p == "random" else ranking["diagnostic_wall_s"])
              for p, order in ranking["order"].items()}
    result["exhaustive_best_full_ms"] = min((timing["median_full_ms"][c] for c in needed
                                             if c in timing["median_full_ms"]), default=None)
    result["scope"] = "Retrospective replay of measured costs, with a common released and HH-masked baseline."
    opt.out.write_text(json.dumps(result,indent=2))
