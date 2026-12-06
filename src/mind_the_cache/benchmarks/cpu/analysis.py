"""Derive CPU tables without refitting policies or changing frozen selections."""

import argparse
import csv
from pathlib import Path
import statistics

from mind_the_cache.records import file_digest, read, write
from mind_the_cache.benchmarks.cpu.timing import comparison, paired
from mind_the_cache.benchmarks.cpu.selection import (
    choose_medians,
    deployment_cost,
    deployment_crossing,
    interpolate,
    predictions,
    select,
)
from mind_the_cache.cache.layouts import NATIVE
from mind_the_cache.cache.schedule import load_groups


def dispersion(values):
    values = list(values)
    median = statistics.median(values)
    return dict(
        median=median,
        mad=statistics.median(abs(x - median) for x in values),
        minimum=min(values),
        maximum=max(values),
        blocks=len(values),
    )


def block_values(data, scenario):
    return {
        (r["cell"], r["block"]): r["median_ms"] for r in data["rows"] if r["scenario"] == scenario
    }


def matched_control(data):
    result = {}
    blocks = range(data["protocol"]["blocks"])
    for reader in ("masked", "two"):
        contrasts = {}
        for scenario in ("small_first", "large_first"):
            values = block_values(data, scenario)
            saving = [values["HH-" + reader, b] - values["NN-" + reader, b] for b in blocks]
            interaction = [
                values["NH-" + reader, b]
                + values["HN-" + reader, b]
                - values["HH-" + reader, b]
                - values["NN-" + reader, b]
                for b in blocks
            ]
            contrasts[scenario] = dict(
                native_saving_ms=paired(saving), interaction_ms=paired(interaction)
            )
        contrasts["difference_in_native_saving_ms"] = paired(
            a - b
            for a, b in zip(
                contrasts["large_first"]["native_saving_ms"]["raw_differences"],
                contrasts["small_first"]["native_saving_ms"]["raw_differences"],
                strict=True,
            )
        )
        result[reader] = contrasts
    result["medians_ms"] = data["medians_ms"]
    result["primary"] = "masked difference_in_native_saving_ms: (HH-NN)large - (HH-NN)small"
    result["inference_scope"] = (
        "Paired blocks from one CPU run; logical reuse does not measure physical misses or bytes transferred"
    )
    return result


def reductions(folder):
    result = {}
    frozen_first = read(folder / "composition_freeze.json")["first"]
    for filename, scenario, control, candidates in (
        ("development20", "20", "HH-masked", ["lookup", "projection", "shared_attention", "last"]),
        ("composition20", "20", "ordinary", ["first", "last", "combined", "dispatch_H", "mixed_H"]),
        (
            "development32",
            "32",
            "ordinary",
            ["lookup", "projection", "shared_attention", "last", "combined", "HH-masked"],
        ),
        ("depth24", "20", "ordinary", ["first", "last", "combined"]),
    ):
        data = read(folder / (filename + ".json"))
        entry = dict(
            medians_ms=data["medians_ms"][scenario],
            comparisons={c: comparison(data, scenario, c, control) for c in candidates},
            experiment_wall_s=data["total_wall_s"],
            summed_trial_resource_s=sum(r["resource_s"] for r in data["rows"]),
        )
        if filename in ("composition20", "development32", "depth24"):
            first = frozen_first if filename == "development32" else "first"
            values = block_values(data, scenario)
            entry["composition_interaction_ms"] = paired(
                values["combined", b] - values[first, b] - values["last", b] + values[control, b]
                for b in range(data["protocol"]["blocks"])
            )
        if filename in ("composition20", "development32"):
            ordinary = "ordinary" if filename == "composition20" else "HH-masked"
            entry["reader_dispatch"] = {
                "H_static": comparison(data, scenario, "dispatch_H", ordinary),
                "N_static": comparison(data, scenario, "dispatch_N", "NN-masked"),
                "H_mixed": comparison(data, scenario, "mixed_H", ordinary),
                "N_mixed": comparison(data, scenario, "mixed_N", "NN-masked"),
            }
        result[filename] = entry
    for depth in (2, 24):
        data = read(folder / f"instrument_depth{depth}.json")
        data["ideal_full_affected_block_removal_bound"] = 1 / (1 - data["median_fraction"])
        result[f"instrument_depth{depth}"] = data
    return result


def calibration_diagnostics(folder):
    source = read(folder / "development20.json")
    carry = choose_medians(source["medians_ms"]["20"])
    source_ms = source["medians_ms"]["20"][carry]
    result = dict(source_winner=carry, policies={})
    for name in ("original", "bracket", "paired", "additive"):
        path = folder / f"calibration_{name}.json"
        data = read(path)
        if not data["complete"]:
            path = folder / f"calibration_{name}_uncapped.json"
            data = read(path)
        entry = dict(
            source_file_sha256=file_digest(path),
            wall_s=data["total_wall_s"],
            slots=len(data["slots"]),
            shape_cells=data["completed_shape_cells"],
            observation_batches=len(data["events"]),
            complete=data["complete"],
            within_cap=data["within_cap"],
            status=data["status"],
            development={},
        )
        for count in (20, 32):
            predicted = predictions(data, load_groups(256, count), additive=(name == "additive"))
            decision = select(
                predicted,
                carry,
                source_ms,
                source["identity"]["config"]["layers"],
                revised=name == "bracket",
            )
            entry["development"][str(count)] = dict(prediction=predicted, selection=decision)
        if name == "bracket":
            residuals = []
            for cell in NATIVE:
                for field in ("write_only_us", "read_us"):
                    low, middle, high = [
                        data["fits"][key][cell][field] for key in ("7-low", "7-middle", "7-high")
                    ]
                    coordinates = {
                        r["tag"]: r["past"] for r in data["slots"] if r["source_step"] == 7
                    }
                    estimated = interpolate(
                        [(coordinates["low"], low), (coordinates["high"], high)],
                        coordinates["middle"],
                    )
                    residuals.append(
                        dict(
                            cell=cell,
                            field=field,
                            endpoint_prediction_us=estimated,
                            observed_middle_us=middle,
                            residual_us=middle - estimated,
                        )
                    )
            entry["leave_middle_out_residuals"] = residuals
        if name == "paired":
            target = load_groups(256, 24)
            entry["same_observations_on_24_steps"] = {
                mode: predictions(data, target, additive=additive)["total_layer_us"]
                for mode, additive in (("measured", False), ("imputed", True))
            }
            entry["measured_corner_interactions"] = [
                dict(
                    slot=slot,
                    reader=reader,
                    field=field,
                    additive_minus_measured_NN_us=values["NH-" + reader][field]
                    + values["HN-" + reader][field]
                    - values["HH-" + reader][field]
                    - values["NN-" + reader][field],
                )
                for slot, values in data["fits"].items()
                for reader in ("masked", "two")
                for field in ("write_only_us", "read_us")
            ]
        result["policies"][name] = entry
    result["held_back_shapes"] = read(folder / "development_shape_residuals.json")
    return result


def working_set(data):
    keys = sorted(
        {(r["heads"], r["dim"], r["past"], r["layout"], r["pool_size"]) for r in data["rows"]}
    )
    conditions = []
    for heads, dim, past, layout, pool in keys:
        rows = [
            r
            for r in data["rows"]
            if (r["heads"], r["dim"], r["past"], r["layout"], r["pool_size"])
            == (heads, dim, past, layout, pool)
        ]
        example = rows[0]
        n = example["added"] + example["queries"]
        canonical = 2 * data["internal_batch"] * heads * data["capacity"] * dim * 4
        q = data["internal_batch"] * heads * n * dim * 4
        explicit = example["cache_bytes"] + canonical + 2 * q + n * (past + n) * 4
        conditions.append(
            dict(
                heads=heads,
                dim=dim,
                past=past,
                layout=layout,
                pool_size=pool,
                cache_bytes=example["cache_bytes"],
                explicit_preparation_tensor_bytes=explicit,
                timing_us=dispersion(r["median_us"] for r in rows),
                setup_s=dispersion(r["setup_s"] for r in rows),
                total_initialization_s=sum(r["setup_s"] for r in rows),
                max_parity_error=max(r["max_parity_error"] for r in rows),
            )
        )
    return dict(
        conditions=conditions,
        scope=data["scope"],
        memory_limit_bytes=data["memory_limit_bytes"],
        total_resource_s=sum(r["resource_s"] for r in data["rows"]),
        memory_note="Explicit preparation includes cache pool, canonical K/V, Q, reference output and mask. The older raw initialization_upper_bound_bytes field omitted reference output and was not a process/workspace bound. These corrected counts preserve all raw timings. Neither process RSS nor physical cache misses was measured.",
    )


def analyze_development(folder):
    result = dict(
        schema="lpd.cache.development_analysis.v1",
        reductions=reductions(folder),
        calibration=calibration_diagnostics(folder),
        matched=matched_control(read(folder / "matched_schedules.json")),
        conversions=read(folder / "conversion_probes.json")["totals"],
        working_set=working_set(read(folder / "working_set.json")),
    )
    write(folder / "analysis_development.json", result, exclusive=True)
    return result


def deployment(folder, frozen, decisions, confirmation):
    target = read(folder / "selection24.json")
    common_preparation = target["preparation_s"]
    rows = {}
    for name, decision in decisions["choices"].items():
        cell = decision["choice"]
        ms = confirmation["medians_ms"]["24"][cell]
        setup = statistics.median(r["setup_s"] for r in confirmation["rows"] if r["cell"] == cell)
        initialization = statistics.median(
            r["setup_s"] + r["warmup_s"] for r in confirmation["rows"] if r["cell"] == cell
        )
        direct = name in ("short_direct", "full_direct")
        # Direct search already includes target preparation. Other policies pay it once here.
        cold = decision["selection_cost_s"] + initialization + (0 if direct else common_preparation)
        if direct:
            warm = cold
        else:
            ranking = 0 if name in ("fixed", "carry") else frozen["ranking_s"]
            warm = common_preparation + initialization + ranking
        rows[name] = dict(
            choice=cell,
            replay_ms=ms,
            winner_installation_s=setup,
            winner_installation_plus_warmup_s=initialization,
            raw_selection_cost_s=decision["selection_cost_s"],
            cold_setup_s=cold,
            warm_setup_s=warm,
            totals={
                mode: {str(n): deployment_cost(cost, ms, n) for n in (1, 10, 100, 1000, 10000)}
                for mode, cost in (("cold", cold), ("warm", warm))
            },
        )
    for name, row in rows.items():
        row["crossings"] = {}
        for baseline in ("carry", "short_direct", "full_direct"):
            other = rows[baseline]
            same = row["choice"] == other["choice"]
            resolved = (
                same or comparison(confirmation, "24", row["choice"], other["choice"])["resolved"]
            )
            row["crossings"][baseline] = {
                mode: deployment_crossing(
                    row[mode + "_setup_s"],
                    row["replay_ms"],
                    other[mode + "_setup_s"],
                    other["replay_ms"],
                    resolved,
                )
                for mode in ("cold", "warm")
            }
    return dict(
        policies=rows,
        common_target_preparation_s=common_preparation,
        warm_case="All permitted source measurements, source parity, source winner and dispatch calibration already exist for these exact weights and configuration. Target geometry preparation, winner installation and source ranking computation are charged. Direct target search still pays its full cost. No reuse across different target schedules is assumed.",
        scope="N identical teacher-forced requests after one measured installation and one charged warmup, which includes initial cache allocation. Binding/reset/embedding/blocks/head/CFG are in replay latency. Independent confirmation is evaluation cost, not available tuning information.",
    )


def analyze_target(folder):
    frozen = read(folder / "frozen24.json")
    decisions = read(folder / "decisions24.json")
    data = read(folder / "confirmation24.json")
    receipt = read(folder / "confirmation_receipt.json")
    if (
        file_digest(folder / "frozen24.json") != receipt["frozen_sha256"]
        or file_digest(folder / "decisions24.json") != receipt["decisions_sha256"]
        or file_digest(folder / "confirmation24.json") != receipt["confirmation_sha256"]
    ):
        raise ValueError("Frozen decision/confirmation receipt mismatch")
    choices = decisions["choices"]
    valid = data["medians_ms"]["24"]
    missing = {v["choice"] for v in choices.values()} - valid.keys()
    if missing:
        raise ValueError(f"Confirmation incomplete for selected implementations: {sorted(missing)}")
    eligible = [name for name in NATIVE if name in valid]
    policies = {}
    for name, decision in choices.items():
        cell = decision["choice"]
        policies[name] = {
            **decision,
            "confirmation": dispersion(r["median_ms"] for r in data["rows"] if r["cell"] == cell),
            "vs_carry": comparison(data, "24", cell, choices["carry"]["choice"]),
        }
    best = min(eligible, key=valid.get)
    for value in policies.values():
        value["descriptive_regret_to_lowest_native_ms"] = (
            data["medians_ms"]["24"][value["choice"]] - data["medians_ms"]["24"][best]
        )
    result = dict(
        schema="lpd.cache.confirmation_analysis.v1",
        receipt=receipt,
        primary=policies["revised"]["vs_carry"],
        policies=policies,
        medians_ms=data["medians_ms"]["24"],
        native_pairs={
            f"{a} minus {b}": comparison(data, "24", a, b)
            for i, a in enumerate(eligible)
            for b in eligible[i + 1 :]
        },
        one_switch=frozen["one_switch"],
        one_switch_vs_static={c: comparison(data, "24", "one_switch", c) for c in eligible},
        selection_medians_ms=read(folder / "selection24.json")["medians_ms"]["24"],
        lowest_native_observed=best,
        independent_first_choice_note="Every policy's first_choice is evaluated directly. No forced incumbent and no best-so-far scorer is used; short/full direct choose only from their own selection blocks.",
        inference_scope="One held-out schedule, one host and one initialization. Primary: revised vs carry. All other comparisons descriptive, with no multiplicity correction.",
        deployment=deployment(folder, frozen, decisions, data),
    )
    write(folder / "analysis24.json", result, exclusive=True)
    with (folder / "decisions24.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "policy",
                "choice",
                "selection_seconds",
                "confirmation_median_ms",
                "MAD_ms",
                "valid_blocks",
                "fallback",
            ]
        )
        for name, value in policies.items():
            writer.writerow(
                [
                    name,
                    value["choice"],
                    value["selection_cost_s"],
                    value["confirmation"]["median"],
                    value["confirmation"]["mad"],
                    value["confirmation"]["blocks"],
                    value.get("fallback"),
                ]
            )
    with (folder / "deployment.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["policy", "case", "requests", "total_seconds"])
        for name, value in result["deployment"]["policies"].items():
            for case, totals in value["totals"].items():
                for requests, seconds in totals.items():
                    writer.writerow([name, case, requests, seconds])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--phase", choices=("development", "target"), required=True)
    args = parser.parse_args(argv)
    function = analyze_development if args.phase == "development" else analyze_target
    function(args.evidence)
