"""Budgeted evaluation of declarative cache proposals, including adapters and lookup.

The evaluator is injected, so new local implementations can share the same gates
and resource ledger. JSON never executes code. The bundled CPU evaluator supports
eight layout/read combinations and the first-block lookup extension.
"""
import argparse
from pathlib import Path
import statistics
import time
import traceback

from mind_the_cache.records import nonnegative, read, write
from mind_the_cache.cache.layouts import unpack


def cell_for(proposal):
    for key in ("id", "description", "writer", "reader", "attention"):
        if not isinstance(proposal.get(key), str) or not proposal[key]:
            raise ValueError(f"Proposal needs a nonempty string {key}")
    cell = proposal["writer"] + proposal["reader"] + "-" + proposal["attention"]
    unpack(cell)
    lookup = proposal.get("first_block_lookup", False)
    if type(lookup) is not bool:
        raise ValueError("first_block_lookup must be a boolean")
    if lookup:
        if cell != "HH-masked":
            raise ValueError("The current lookup implementation requires HH-masked")
        cell += "-table"
    return cell


def evaluate_proposals(proposals, evaluator, budget_s, initial_cost_s=0.0):
    """Only completed, correct, finite trials can update the best incumbent."""
    nonnegative(budget_s, "budget_s")
    spent = nonnegative(initial_cost_s, "initial_cost_s")
    seen, rows = set(), []
    incumbent, best = None, None
    for proposal in proposals:
        if spent >= budget_s:
            break
        start = time.perf_counter()
        row = dict(id=proposal.get("id"), proposal=proposal)
        charged_trial = 0.0
        try:
            external = sum(nonnegative(proposal.get(k, 0.0), k)
                           for k in ("proposal_cost_s", "compilation_cost_s", "tuning_cost_s"))
            spent += external
            row.update(declared_external_cost_s=external,
                       external_cost_kind=proposal.get("cost_kind", "declared; not measured by this evaluator"))
            identifier = proposal.get("id")
            if identifier in seen:
                raise ValueError(f"Duplicate proposal id {identifier}")
            seen.add(identifier)
            cell = cell_for(proposal)
            row["cell"] = cell
            if spent >= budget_s:
                row.update(status="budget_exhausted_before_trial", finished_at_s=spent, incumbent=incumbent)
                rows.append(row)
                break
            result = evaluator(proposal, cell)
            row["result"] = result
            # The evaluator includes setup, verification, warmup, timing, and failures.
            trial_cost = nonnegative(result["resource_wall_s"], "resource_wall_s")
            spent += trial_cost
            charged_trial = trial_cost
            latency = None
            if type(result.get("passed")) is not bool:
                raise ValueError("Candidate correctness result must be a genuine boolean")
            if result.get("passed"):
                observations = result.get("observations_ms", [])
                if not observations:
                    raise ValueError("A passed proposal needs raw latency observations")
                for value in observations:
                    nonnegative(value, "observation_ms")
                latency = statistics.median(observations)
            if spent <= budget_s and latency is not None and (best is None or latency < best):
                incumbent, best = identifier, latency
            row.update(status="passed" if result.get("passed") else "failed_correctness")
        except (ValueError, KeyError, TypeError, RuntimeError, AssertionError) as exc:
            spent += max(0.0, time.perf_counter() - start - charged_trial)
            row.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        row.update(finished_at_s=spent, within_budget=spent <= budget_s, incumbent=incumbent, best_ms=best)
        rows.append(row)
    return dict(scope="sequential proposal evaluation; resource budget includes supplied proposal/compile/tuning costs",
                budget_s=budget_s, spent_s=spent, initial_cost_s=initial_cost_s,
                best_id=incumbent, best_ms=best, events=rows)


def cpu_evaluate(proposals, budget_s):
    from dataclasses import asdict
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from mind_the_cache.benchmarks.replay import Config, Replay, check_candidate, make_model, weight_digest
    from mind_the_cache.cache.harness import install
    from mind_the_cache.cache.schedule import load_groups
    begin = time.perf_counter()
    config = Config()
    model = make_model(config)
    replay = Replay(model, config, load_groups(256, 20))
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        reference, _ = check_candidate(replay, "released")
        initial = time.perf_counter() - begin
        def evaluate(proposal, cell):
            start = time.perf_counter()
            try:
                _, gate = check_candidate(replay, cell, reference)
                observations = []
                with install(torch, model, replay.plan, replay.masks, cell, orders=replay.orders):
                    replay.run()
                    for _ in range(5):
                        tick = time.perf_counter_ns()
                        replay.run()
                        observations.append((time.perf_counter_ns() - tick) / 1e6)
                return dict(passed=gate["passed"], parity=gate, observations_ms=observations,
                            resource_wall_s=time.perf_counter() - start)
            except (ValueError, AssertionError, RuntimeError) as exc:
                return dict(passed=False, error=str(exc), traceback=traceback.format_exc(),
                            resource_wall_s=time.perf_counter() - start)
        result = evaluate_proposals(proposals, evaluate, budget_s, initial)
    result.update(evidence_type="measured CPU proposal evaluation, exploratory, outside the frozen transfer study",
                  baseline_verification_setup_s=initial, steps=20, dtype="float32", backend="SDPBackend.MATH",
                  config=asdict(config), weights_sha256=weight_digest(model), torch_version=str(torch.__version__))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("--budget", type=float, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    write(args.out, cpu_evaluate(read(args.proposals), args.budget), exclusive=True)
