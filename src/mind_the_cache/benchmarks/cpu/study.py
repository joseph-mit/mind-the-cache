"""Measure candidate implementations and freeze selection rules before target timing."""

import argparse
from dataclasses import replace
import math
from pathlib import Path
import statistics
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.cpu.experiment import prepared_probe, time_call
from mind_the_cache.benchmarks.replay import Config, make_model
from mind_the_cache.records import file_digest, read, write
from mind_the_cache.benchmarks.cpu.timing import (
    REDUCTIONS,
    STATIC,
    benchmark,
    identity,
    operation_counts,
    protocol,
    schedule_details,
)
from mind_the_cache.benchmarks.cpu.selection import calibrate, choose_medians, predictions, select, switch_plan
from mind_the_cache.benchmarks.cpu.working_set import instrument, working_set
from mind_the_cache.cache.layouts import CELLS, NATIVE
from mind_the_cache.cache.schedule import matched_schedules
from mind_the_cache.cache.schedule import load_groups, steps




def source_cost(data, scenario, cells, block_limit=None):
    gates = data["gates"][scenario]
    attributed = (
        data["preparation_s"]
        + sum(g["wall_s"] for entries in data["gates"].values() for g in entries.values())
        + sum(r["resource_s"] for r in data["rows"])
        + sum(r["resource_s"] for r in data["failures"])
    )
    # Charge all unattributed harness/file I/O once, even for a subset of its trials.
    overhead = max(0.0, data["total_wall_s"] - attributed)
    return (
        overhead
        + data["preparation_s"]
        + gates["reference"]["wall_s"]
        + sum(gates[c]["wall_s"] for c in cells)
        + sum(
            r["resource_s"]
            for r in data["rows"]
            if r["scenario"] == scenario
            and r["cell"] in cells
            and (block_limit is None or r["block"] < block_limit)
        )
        + sum(
            r["resource_s"]
            for r in data["failures"]
            if r["scenario"] == scenario and r["cell"] in cells
        )
    )


def prepare(folder):
    p = protocol()
    p.update(
        composition_rule="Choose fastest correct first arm on 20; within 3%/0.10ms prefer projection, lookup, shared_attention",
        cap_rule="ceil(1.5 * max(native original/bracket source pilot seconds) * 40 + carry cost); diagnostic arm cap twice native cap; pilot costs charged",
        pilot_probe_blocks=1,
        pilot_probe_repetitions=2,
        diagnostic_policies=["no_prefix", "interaction_paired", "interaction_additive"],
        confirmation_seed_offset=10000,
        selection_seed_offset=2000,
        scale=dict(
            head_geometries=[[4, 16], [16, 64]],
            pool_sizes=[1, 4],
            reader="masked",
            prepared_tensor_limit_bytes=134217728,
        ),
    )
    write(folder / "protocol.json", p, exclusive=True)
    schedules = {name: schedule_details(groups) for name, groups in matched_schedules().items()}
    for count in (20, 24, 32):
        schedules[str(count)] = schedule_details(load_groups(256, count))
    write(folder / "schedule_accounting.json", schedules, exclusive=True)
    write(
        folder / "operation_counts.json",
        {
            str(depth): {
                str(count): operation_counts(
                    load_groups(256, count), replace(Config(), layers=depth)
                )
                for count in (20, 32)
            }
            for depth in (2, 24)
        },
        exclusive=True,
    )


def development(folder):
    p = read(folder / "protocol.json")
    config = Config(**p["config"])
    specs = {c: dict(cell=c) for c in CELLS}
    specs["released"] = dict(cell="released")
    specs.update({k: v for k, v in REDUCTIONS.items() if k != "ordinary"})
    data = benchmark(config, {"20": load_groups(256, 20)}, specs, p, folder / "development20.json")
    medians = data["medians_ms"]["20"]
    arms = ["projection", "lookup", "shared_attention"]
    valid = [a for a in arms if a in medians]
    if not valid:
        raise RuntimeError("No correct first-block candidate")
    best = min(medians[a] for a in valid)
    threshold = max(0.1, 0.03 * best)
    first = next(a for a in arms if a in valid and medians[a] <= best + threshold)
    write(
        folder / "composition_freeze.json",
        dict(
            first=first,
            source_sha256=file_digest(folder / "development20.json"),
            rule=p["composition_rule"],
            first_arm_medians_ms={a: medians.get(a) for a in arms},
            combined=dict(cell="HH-masked", first_mode=first, last_queries=True),
            before_32_confirmation=True,
        ),
        exclusive=True,
    )


def development_rest(folder):
    p = read(folder / "protocol.json")
    config = Config(**p["config"])
    composition = read(folder / "composition_freeze.json")
    first = composition["first"]
    specs = dict(
        ordinary=REDUCTIONS["ordinary"],
        first=REDUCTIONS[first],
        last=REDUCTIONS["last"],
        combined=composition["combined"],
    )
    extra = {"NN-masked": STATIC["NN-masked"]}
    for layout in "HN":
        extra["dispatch_" + layout] = dict(
            cell=layout + layout + "-masked", reader_plan=["masked"] * 20
        )
        extra["mixed_" + layout] = dict(
            cell=layout + layout + "-masked", reader_plan=["masked"] * 10 + ["two"] * 10
        )
    benchmark(
        config,
        {"20": load_groups(256, 20)},
        {**specs, **extra},
        p,
        folder / "composition20.json",
        seed_offset=10,
    )
    all_specs = {
        **STATIC,
        "released": dict(cell="released"),
        **REDUCTIONS,
        "combined": composition["combined"],
    }
    for layout in "HN":
        all_specs["dispatch_" + layout] = dict(
            cell=layout + layout + "-masked", reader_plan=["masked"] * 32
        )
        all_specs["mixed_" + layout] = dict(
            cell=layout + layout + "-masked", reader_plan=["masked"] * 16 + ["two"] * 16
        )
    benchmark(
        config,
        {"32": load_groups(256, 32)},
        all_specs,
        p,
        folder / "development32.json",
        seed_offset=20,
    )
    controlled = {c: dict(cell=c) for c in CELLS}
    controlled["released"] = dict(cell="released")
    benchmark(
        config,
        matched_schedules(),
        controlled,
        p,
        folder / "matched_schedules.json",
        seed_offset=30,
    )
    deep = replace(config, layers=24)
    benchmark(deep, {"20": load_groups(256, 20)}, specs, p, folder / "depth24.json", seed_offset=40)
    instrument(config, folder / "instrument_depth2.json")
    instrument(deep, folder / "instrument_depth24.json")
    working_set(config, p, folder / "working_set.json")


def calibration(folder):
    p = read(folder / "protocol.json")
    config = Config(**p["config"])
    torch.set_num_threads(config.threads)
    pilot = {**p, "probe_blocks": 1, "probe_repetitions": 2}
    first = calibrate(config, pilot, "original", folder / "pilot_original20.json")
    second = calibrate(config, pilot, "bracket", folder / "pilot_bracket20.json")
    source = read(folder / "development20.json")
    carry_cost = source_cost(source, "20", NATIVE)
    pilot_cost = first["total_wall_s"] + second["total_wall_s"]
    cap = math.ceil(1.5 * max(first["total_wall_s"], second["total_wall_s"]) * 40 + carry_cost)
    cross_parity = sum(source["gates"]["20"][c]["wall_s"] for c in CELLS if c not in NATIVE)
    caps = dict(
        native_cap_s=cap,
        interaction_cap_s=2 * cap,
        carry_cost_s=carry_cost,
        pilot_cost_s=pilot_cost,
        crossed_parity_s=cross_parity,
        rule=p["cap_rule"],
    )
    write(folder / "cap_freeze.json", caps, exclusive=True)
    native_budget = max(0.0, cap - carry_cost - pilot_cost)
    diagnostic_budget = max(0.0, 2 * cap - carry_cost - pilot_cost - cross_parity)
    for name, kind, arm, budget in (
        ("original", "original", "native", native_budget),
        ("bracket", "bracket", "native", native_budget),
        ("paired", "bracket", "paired", diagnostic_budget),
        ("additive", "bracket", "additive", diagnostic_budget),
    ):
        data = calibrate(config, p, kind, folder / f"calibration_{name}.json", budget, arm)
        if not data["complete"] or not data["within_cap"]:
            calibrate(config, p, kind, folder / f"calibration_{name}_uncapped.json", None, arm)
    # These development outcomes diagnose interpolation; they never fit or choose the target policy.
    probes = read(folder / "calibration_bracket.json")
    if not probes["complete"]:
        probes = read(folder / "calibration_bracket_uncapped.json")
    prediction = predictions(probes, load_groups(256, 32))
    rows = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for index in (0, 15, 31):
            s = steps(load_groups(256, 32))[index]
            for cell in NATIVE:
                function, _ = prepared_probe(config, s, cell, 257)
                function(1)
                samples = [
                    time_call(lambda: function(1), p["probe_repetitions"])
                    for _ in range(p["probe_blocks"])
                ]
                estimated = prediction["per_step"][index]["us"][cell]
                rows.append(
                    dict(
                        step=index + 1,
                        cell=cell,
                        observations_us=samples,
                        predicted_us=estimated,
                        measured_median_us=statistics.median(samples),
                        residual_us=statistics.median(samples) - estimated,
                    )
                )
    write(
        folder / "development_shape_residuals.json",
        dict(scope="32-step development diagnostics only; no refitting", rows=rows),
        exclusive=True,
    )


def freeze(folder):
    start = time.perf_counter()
    p = read(folder / "protocol.json")
    config = Config(**p["config"])
    source = read(folder / "development20.json")
    caps = read(folder / "cap_freeze.json")
    current_identity = identity(make_model(config), config)
    composition = read(folder / "composition20.json")
    if source["identity"] != current_identity or composition["identity"] != current_identity:
        raise ValueError("Source timing and target selection require identical software and weights")
    groups = load_groups(256, 24)
    carry = choose_medians(source["medians_ms"]["20"])
    source_ms = source["medians_ms"]["20"][carry]
    carry_cost = source_cost(source, "20", NATIVE)
    choices = {
        "fixed": dict(choice="HH-masked", selection_cost_s=0.0, first_choice="HH-masked"),
        "carry": dict(choice=carry, selection_cost_s=carry_cost, first_choice=carry),
    }
    predictions_by_policy = {}
    uncapped = {}
    for name, probe_name, no_prefix, additive, revised in (
        ("original", "original", False, False, False),
        ("revised", "bracket", False, False, True),
        ("no_prefix", "original", True, False, False),
        ("interaction_paired", "paired", False, False, False),
        ("interaction_additive", "additive", False, True, False),
    ):
        data = read(folder / f"calibration_{probe_name}.json")
        cost = carry_cost + caps["pilot_cost_s"] + data["total_wall_s"]
        if name.startswith("interaction"):
            cost += sum(source["gates"]["20"][c]["wall_s"] for c in CELLS if c not in NATIVE)
        required = CELLS if name.startswith("interaction") else NATIVE
        source_correct = all(
            source["gates"]["20"][c]["passed"] is True and c in source["medians_ms"]["20"]
            for c in required
        )
        if not source_correct:
            selected = dict(
                choice=carry, predicted_choice=None, fallback="incorrect_source_candidate"
            )
        elif data["complete"]:
            predicted = predictions(data, groups, no_prefix, additive)
            predictions_by_policy[name] = predicted
            selected = select(predicted, carry, source_ms, config.layers, revised)
        else:
            selected = dict(choice=carry, predicted_choice=None, fallback="incomplete_calibration")
        if not data["within_cap"]:
            selected.update(choice=carry, fallback="source_time_cap")
        selected.update(
            selection_cost_s=cost,
            first_choice=selected["choice"],
            calibration_status=data["status"],
            cap_s=(
                caps["interaction_cap_s"]
                if name.startswith("interaction")
                else caps["native_cap_s"]
            ),
            calibration_allowance_s=data["cap_s"],
            cap_applies_to="all source evidence, parity, setup and pilots; unfinished nonpreemptible trial time remains charged",
        )
        choices[name] = selected
        path = folder / f"calibration_{probe_name}_uncapped.json"
        if path.exists():
            full = read(path)
            prediction = predictions(full, groups, no_prefix, additive)
            uncapped[name] = dict(
                selection=select(prediction, carry, source_ms, config.layers, revised),
                prediction=prediction,
                selection_cost_s=carry_cost + caps["pilot_cost_s"] + full["total_wall_s"],
            )
    dispatch = max(
        0.0,
        composition["medians_ms"]["20"]["dispatch_H"] - composition["medians_ms"]["20"]["ordinary"],
        composition["medians_ms"]["20"]["dispatch_N"]
        - composition["medians_ms"]["20"]["NN-masked"],
    )
    switch_cost = choices["revised"]["selection_cost_s"] + source_cost(
        composition, "20", ["ordinary", "NN-masked", "dispatch_H", "dispatch_N"]
    )
    if (
        "revised" in predictions_by_policy
        and choices["revised"]["calibration_status"] == "complete"
        and read(folder / "calibration_bracket.json")["within_cap"]
    ):
        switch = switch_plan(
            predictions_by_policy["revised"], groups, carry, source_ms, config.layers, dispatch
        )
    else:
        switch = dict(
            specification=dict(cell=carry, reader_plan=[carry[3:]] * 24),
            static=True,
            layout=carry[0],
            split=None,
            direction=[carry[3:], carry[3:]],
            fallback="incomplete_or_capped_calibration",
        )
    choices["one_switch"] = dict(
        choice="one_switch",
        first_choice="one_switch",
        selection_cost_s=switch_cost,
        fallback=switch.get("fallback"),
    )
    ranking_s = time.perf_counter() - start
    for name in choices:
        if name != "fixed":
            choices[name]["selection_cost_s"] += ranking_s
        if (
            name not in ("fixed", "carry", "one_switch")
            and choices[name]["selection_cost_s"] > choices[name]["cap_s"]
        ):
            choices[name].update(choice=carry, first_choice=carry, fallback="total_source_time_cap")
    if choices["revised"].get("fallback") in (
        "total_source_time_cap",
        "incorrect_source_candidate",
    ):
        switch = dict(
            specification=dict(cell=carry, reader_plan=[carry[3:]] * 24),
            static=True,
            layout=carry[0],
            split=None,
            direction=[carry[3:], carry[3:]],
            fallback=choices["revised"]["fallback"],
        )
        choices["one_switch"]["fallback"] = switch["fallback"]
    source_files = ["protocol.json", "cap_freeze.json", "development20.json", "composition20.json"]
    source_files += ["pilot_original20.json", "pilot_bracket20.json", "composition_freeze.json"]
    source_files += [f"calibration_{n}.json" for n in ("original", "bracket", "paired", "additive")]
    result = dict(
        schema="lpd.cache.frozen.v1",
        protocol=p,
        protocol_sha256=file_digest(folder / "protocol.json"),
        identity=current_identity,
        target_groups=groups,
        source_winner=carry,
        choices=choices,
        predictions=predictions_by_policy,
        uncapped_diagnostics=uncapped,
        one_switch=switch,
        dispatch_overhead_ms=dispatch,
        ranking_s=ranking_s,
        cost_accounting=dict(
            carry_execution_s=caps["carry_cost_s"],
            carry_including_bookkeeping_s=carry_cost,
            note="All otherwise unattributed source harness/I/O time charged once to each policy; ranking_s conservatively charges computation of all source policies to each. Diagnostic-only runs are excluded.",
        ),
        source_sha256={n: file_digest(folder / n) for n in source_files},
        direct_rules=dict(blocks=[2, 9], rule=p["direct_tie"], confirmation_blocks=9),
        primary="revised minus carry in independent confirmation",
        target_performance_seen=False,
    )
    write(folder / "frozen24.json", result, exclusive=True)


def verify_freeze(folder):
    frozen = read(folder / "frozen24.json")
    config = Config(**frozen["protocol"]["config"])
    if identity(make_model(config), config) != frozen["identity"]:
        raise ValueError("Code, environment or weights changed after freeze")
    if load_groups(256, 24) != frozen["target_groups"]:
        raise ValueError("Holdout schedule changed")
    for name, sha in frozen["source_sha256"].items():
        if file_digest(folder / name) != sha:
            raise ValueError("Source evidence changed: " + name)
    return frozen, config


def selection(folder):
    frozen, config = verify_freeze(folder)
    p = frozen["protocol"]
    selected = benchmark(
        config,
        {"24": frozen["target_groups"]},
        STATIC,
        p,
        folder / "selection24.json",
        p["selection_seed_offset"],
    )
    choices = dict(frozen["choices"])
    for limit, name in ((2, "short_direct"), (9, "full_direct")):
        tick = time.perf_counter()
        medians = {
            c: statistics.median(
                r["median_ms"] for r in selected["rows"] if r["cell"] == c and r["block"] < limit
            )
            for c in NATIVE
            if sum(r["cell"] == c and r["block"] < limit for r in selected["rows"]) == limit
        }
        chosen = choose_medians(medians)
        choices[name] = dict(
            choice=chosen,
            first_choice=chosen,
            selection_blocks=limit,
            selection_medians_ms=medians,
            selection_cost_s=source_cost(selected, "24", list(NATIVE), limit)
            + time.perf_counter()
            - tick,
        )
    write(
        folder / "decisions24.json",
        dict(
            schema="lpd.cache.decisions.v1",
            frozen_sha256=file_digest(folder / "frozen24.json"),
            selection_sha256=file_digest(folder / "selection24.json"),
            choices=choices,
            confirmation_not_started=True,
        ),
        exclusive=True,
    )


def confirmation(folder):
    frozen, config = verify_freeze(folder)
    decisions = read(folder / "decisions24.json")
    if decisions["frozen_sha256"] != file_digest(folder / "frozen24.json") or decisions[
        "selection_sha256"
    ] != file_digest(folder / "selection24.json"):
        raise ValueError("Selection or frozen decisions changed")
    specs = {
        **STATIC,
        "one_switch": frozen["one_switch"]["specification"],
        "released": dict(cell="released"),
    }
    p = {**frozen["protocol"], "blocks": frozen["protocol"]["confirmation_blocks"]}
    result = benchmark(
        config,
        {"24": frozen["target_groups"]},
        specs,
        p,
        folder / "confirmation24.json",
        p["confirmation_seed_offset"],
    )
    selection_data = read(folder / "selection24.json")
    if result["identity"] != frozen["identity"] or selection_data["identity"] != frozen["identity"]:
        raise ValueError("Benchmark identity differs from source-only freeze")
    if result["input_sha256"] != selection_data["input_sha256"]:
        raise ValueError("Selection and confirmation inputs differ")
    write(
        folder / "confirmation_receipt.json",
        dict(
            frozen_sha256=decisions["frozen_sha256"],
            decisions_sha256=file_digest(folder / "decisions24.json"),
            confirmation_sha256=file_digest(folder / "confirmation24.json"),
            source_choices_unchanged=all(
                decisions["choices"][k] == v for k, v in frozen["choices"].items()
            ),
            identical_weights_software_and_inputs=True,
            independent_blocks=True,
            complete=result["complete"],
        ),
        exclusive=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=[
            "prepare",
            "development",
            "development-rest",
            "calibration",
            "freeze",
            "selection",
            "confirmation",
        ],
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    functions = {
        "prepare": prepare,
        "development": development,
        "development-rest": development_rest,
        "calibration": calibration,
        "freeze": freeze,
        "selection": selection,
        "confirmation": confirmation,
    }
    functions[args.phase](args.out)
