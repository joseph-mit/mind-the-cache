"""Freeze source-only CPU rankings, then score immutable held-out measurements."""
import argparse
import itertools
import math
from pathlib import Path
import statistics
import time

from mind_the_cache.search.rank import rank
from mind_the_cache.records import file_digest, nonnegative, read, write
from mind_the_cache.search.score import score
from mind_the_cache.cache.layouts import CELLS, NATIVE
from mind_the_cache.cache.schedule import load_groups, steps

FIT_ATOL_US = 1e-10
FIT_RTOL = 1e-12


def same_fit(actual, recorded):
    """Allow BLAS rounding in a microsecond slope, not edits to raw observations."""
    return (math.isfinite(actual) and math.isfinite(recorded)
            and math.isclose(actual, recorded, rel_tol=FIT_RTOL, abs_tol=FIT_ATOL_US))


def validate_timing(data, needed=NATIVE):
    if not data.get("complete") or data.get("schema") != "lpd.cpu.timings.v1":
        raise ValueError("Need a complete fixed-token CPU timing record")
    nonnegative(data["setup_wall_s"], "setup_wall_s")
    for cell in (*needed, "released"):
        if cell not in data["parity"] or cell not in data["parity_wall_s"]:
            raise ValueError(f"Missing correctness evidence for {cell}")
        if type(data["parity"][cell].get("passed")) is not bool:
            raise ValueError(f"Correctness gate for {cell} must be explicitly true or false")
        nonnegative(data["parity_wall_s"][cell], f"parity {cell}")
        if cell in data["failed_trial_wall_s"]:
            nonnegative(data["failed_trial_wall_s"][cell], f"failed trial {cell}")
        rows = [r for r in data["timings"] if r["cell"] == cell]
        for row in rows:
            nonnegative(row["trial_wall_s"], "trial_wall_s")
            nonnegative(row["setup_s"], "setup_s")
            if len(row["observations_ms"]) != data["specification"]["repetitions"]:
                raise ValueError(f"Incomplete repetitions for {cell}")
            for latency in row["observations_ms"]:
                nonnegative(latency, f"raw latency {cell}")
            if row["full_wall_ms"] != statistics.median(row["observations_ms"]):
                raise ValueError(f"Summary differs from raw trial for {cell}")
        if cell in data["median_full_ms"]:
            if not data["parity"][cell]["passed"] or cell in data["failures"]:
                raise ValueError(f"Failed candidate {cell} has a published latency")
            blocks = data["specification"]["blocks"]
            if len(rows) != blocks or {r["block"] for r in rows} != set(range(blocks)):
                raise ValueError(f"Incomplete or duplicate trial blocks for {cell}")
            if data["median_full_ms"][cell] != statistics.median(r["full_wall_ms"] for r in rows):
                raise ValueError(f"Summary differs from raw block medians for {cell}")
            nonnegative(data["initial_warmup_wall_s"][cell], f"warmup {cell}")
        elif data["parity"][cell]["passed"] and cell not in data["failures"]:
            raise ValueError(f"Missing timings without a recorded failure for {cell}")


def candidate_cost(data, cell):
    return (data["parity_wall_s"][cell] + data["failed_trial_wall_s"].get(cell, 0.0)
            + data["initial_warmup_wall_s"].get(cell, 0.0)
            + sum(r["trial_wall_s"] for r in data["timings"] if r["cell"] == cell))


def freeze(probes, source, probes_sha256, source_sha256):
    start = time.perf_counter()
    validate_timing(source, CELLS)
    if probes["identity"] != source["identity"] or not probes.get("complete"):
        raise ValueError("Source probes and replay must have identical complete configurations")
    spec = source["specification"]
    if source["steps"] != spec["source_steps"] or probes["source_steps"] != source["steps"]:
        raise ValueError("Source schedule mismatch")
    if [a["step"] for a in probes["anchors"]] != spec["anchor_steps"]:
        raise ValueError("Calibration anchors differ from the predeclared four stages")
    source_plan = steps(load_groups(source["identity"]["config"]["resolution"], source["steps"]))
    from mind_the_cache.benchmarks.probe import fit_line
    max_refit_difference = 0.0
    for anchor in probes["anchors"]:
        expected = source_plan[anchor["step"] - 1]
        if (anchor["past"], anchor["added"], anchor["queries"]) != (expected.past, expected.added, expected.queries):
            raise ValueError("Probe geometry differs from the source replay")
        for cell in CELLS:
            record = anchor["cells"][cell]
            for shape in ("full", "short"):
                observed = record[shape]["observations_us"]
                counts = spec["read_counts"]
                if set(observed) != {str(r) for r in counts}:
                    raise ValueError("Probe read counts differ from the predeclared experiment")
                for values in observed.values():
                    if len(values) != spec["probe_blocks"]:
                        raise ValueError("Incomplete probe repetitions")
                    for value in values:
                        nonnegative(value, "raw probe latency")
                fitted = fit_line(counts, [statistics.median(observed[str(r)]) for r in counts])
                max_refit_difference = max(max_refit_difference, abs(fitted["read_us"] - record[shape]["read_us"]))
                if not same_fit(fitted["read_us"], record[shape]["read_us"]) or statistics.median(observed["0"]) != record[shape]["write_only_us"]:
                    raise ValueError("Probe fit differs from its raw measurements")
                nonnegative(record[shape]["evidence_wall_s"], "probe evidence cost")
    nonnegative(probes["shared_overhead_wall_s"], "probe overhead")
    if any(not source["parity"][c]["passed"] for c in CELLS):
        raise ValueError("Cannot calibrate an incorrect source candidate")
    if any(c in source["failures"] or c not in source["median_full_ms"] for c in CELLS):
        raise ValueError("Cannot freeze a ranking with failed or missing source timings")
    groups = load_groups(source["identity"]["config"]["resolution"], spec["target_steps"])
    ranking = rank(probes, groups, spec["random_seed"])
    measured = sorted(NATIVE, key=lambda c: source["median_full_ms"].get(c, math.inf))
    if measured[0] not in source["median_full_ms"]:
        raise ValueError("No correct measured native source candidate")
    ranking["order"].update(measured_source=measured, direct_all=list(NATIVE))
    requirements = {"joint": (NATIVE, ("full", "short")),
                    "no_reuse": (NATIVE, ("full",)), "additive": (CELLS, ("full", "short"))}
    costs, evidence = {}, {}
    for policy, (cells, shapes) in requirements.items():
        probe_cost = probes["shared_overhead_wall_s"]
        for anchor in probes["anchors"]:
            for cell in cells:
                for shape in shapes:
                    if shape == "short" and anchor["past"] == 0:
                        continue
                    probe_cost += anchor["cells"][cell][shape]["evidence_wall_s"]
        verification = source["parity_wall_s"]["released"] + sum(source["parity_wall_s"][c] for c in cells)
        costs[policy] = source["setup_wall_s"] + verification + probe_cost
        evidence[policy] = dict(cells=list(cells), shapes=list(shapes), probe_wall_s=probe_cost,
                                verification_wall_s=verification, setup_wall_s=source["setup_wall_s"])
    costs["measured_source"] = (source["setup_wall_s"] + source["parity_wall_s"]["released"]
                                + sum(candidate_cost(source, c) for c in NATIVE))
    costs.update(random=0.0, direct_all=0.0)
    compute = time.perf_counter() - start
    for policy in costs:
        if policy not in ("random", "direct_all"):
            costs[policy] += compute
    ranking.update(schema="lpd.cpu.ranking.v1", identity=source["identity"],
                   refit_validation=dict(atol_us=FIT_ATOL_US, rtol=FIT_RTOL, max_difference_us=max_refit_difference),
                   method="four-anchor nearest row geometry plus old-prefix finite difference, v1",
                   method_sources_sha256={n: file_digest(Path(__file__).resolve().parents[1] / n)
                                          for n in ("search/rank.py", "search/transfer.py", "search/score.py",
                                                    "records.py")},
                   source_steps=source["steps"], target_steps=spec["target_steps"],
                   source_sha256=source_sha256, probes_sha256=probes_sha256,
                   source_input_sha256=source["input_sha256"], target_groups=groups,
                   source_candidate_median_ms={c: source["median_full_ms"].get(c) for c in NATIVE},
                   source_measured_winner=measured[0], seed=spec["random_seed"],
                   cold_calibration_s=costs, evidence_requirements=evidence, ranking_wall_s=compute,
                   decision_note="Target latencies were not supplied to this function. Source measurements are charged cold; warm assumes this same evidence already exists.")
    return ranking


def paired_difference(timing, a, b):
    rows = {(r["cell"], r["block"]): r["full_wall_ms"] for r in timing["timings"]}
    differences = [rows[a, i] - rows[b, i] for i in range(timing["specification"]["blocks"])]
    nonzero = [v for v in differences if v != 0]
    n = len(nonzero)
    small = min(sum(v > 0 for v in nonzero), sum(v < 0 for v in nonzero))
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(small + 1)) / (2 ** n)) if n else 1.0
    return dict(a=a, b=b, block_differences_ms=differences,
                median_difference_ms=statistics.median(differences), two_sided_sign_p=p)


def evaluate(ranking, target, ranking_sha256, budgets):
    validate_timing(target)
    if (ranking["identity"] != target["identity"] or ranking["target_steps"] != target["steps"]
            or ranking_sha256 != target["ranking_sha256"] or ranking["source_input_sha256"] != target["input_sha256"]):
        raise ValueError("Held-out configuration, inputs or frozen ranking digest mismatch")
    expected = {"joint", "no_reuse", "additive", "random", "measured_source", "direct_all"}
    if set(ranking["order"]) != expected or any(set(order) != set(NATIVE) or len(order) != 4 for order in ranking["order"].values()):
        raise ValueError("Each predeclared policy must order exactly the four native candidates")
    for value in ranking["cold_calibration_s"].values():
        nonnegative(value, "calibration cost")
    correct = {c: target["median_full_ms"][c] for c in NATIVE if c in target["median_full_ms"]}
    if not correct:
        raise ValueError("No correct native target candidate")
    best = min(correct, key=correct.get)
    tie = target["specification"]["tie_rule"]
    threshold = max(tie["absolute_ms"], tie["relative"] * correct[best])
    tied = [c for c in correct if correct[c] - correct[best] <= threshold]
    pairs = [paired_difference(target, c, best) for c in correct if c != best]
    unresolved = [r["a"] for r in pairs if r["two_sided_sign_p"] > tie["paired_significance"]]
    result = dict(schema="lpd.cpu.score.v1", ranking_sha256=ranking_sha256,
                  fastest_correct_native=best, fastest_native_ms=correct[best],
                  resolution_tied_native=tied, paired_unresolved_native=unresolved,
                  tie_threshold_ms=threshold, paired_differences=pairs, selection={}, budgets=[],
                  scope="Deterministic retrospective replay of one measured trial table; permutations are not independent searches")
    for policy, order in ranking["order"].items():
        selected = next((c for c in order if c in correct), None)
        result["selection"][policy] = dict(first_correct=selected,
                 regret_ms=correct[selected] - correct[best] if selected else None,
                 tied_with_fastest=selected in tied,
                 direct_all_note="Direct enumeration selects the measured fastest after all four trials" if policy == "direct_all" else None)
    result["selection"]["direct_all"].update(first_correct=best, regret_ms=0.0, tied_with_fastest=True)
    for budget in budgets:
        nonnegative(budget, "budget")
        row = dict(budget_s=budget, cold={}, warm={})
        for mode in ("cold", "warm"):
            for policy, order in ranking["order"].items():
                calibration = ranking["cold_calibration_s"][policy] if mode == "cold" else 0.0
                scored = score(order, target, budget, 0.0, initial_cost=target["setup_wall_s"] + calibration)
                scored["regret_vs_fastest_native_ms"] = (max(0.0, scored["best_full_ms"] - correct[best])
                                                          if scored["best_full_ms"] is not None else None)
                row[mode][policy] = scored
            permutations = [score(list(order), target, budget, 0.0, initial_cost=target["setup_wall_s"])
                            for order in itertools.permutations(NATIVE)]
            values = [p["best_full_ms"] for p in permutations if p["best_full_ms"] is not None]
            row[mode]["all_random_permutations"] = dict(count=24, outcomes=permutations,
                 searches_with_incumbent=len(values), mean_best_ms=statistics.mean(values) if values else None,
                 fastest_hits=sum(p["best_cell"] == best for p in permutations))
        result["budgets"].append(row)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("--source", type=Path, required=True)
    freeze_parser.add_argument("--probes", type=Path, required=True)
    freeze_parser.add_argument("--out", type=Path, required=True)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("--ranking", type=Path, required=True)
    score_parser.add_argument("--target", type=Path, required=True)
    score_parser.add_argument("--budgets", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1, 2, 4, 8, 16])
    score_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        result = freeze(read(args.probes), read(args.source), file_digest(args.probes), file_digest(args.source))
    else:
        result = evaluate(read(args.ranking), read(args.target), file_digest(args.ranking), args.budgets)
    write(args.out, result, exclusive=True)
    print(result.get("order", result.get("selection")))
