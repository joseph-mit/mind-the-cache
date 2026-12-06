"""Paired timing, correctness checks and operation counts for fixed-token LPD decoding."""

from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.cache.accounting import account
from mind_the_cache.benchmarks.replay import ATOL, RTOL, Config, Replay, compare, make_model, weight_digest
from mind_the_cache.cache.harness import install
from mind_the_cache.records import digest, file_digest, write
from mind_the_cache.cache.layouts import NATIVE
from mind_the_cache.cache.schedule import steps

STATIC = {c: dict(cell=c) for c in NATIVE}
REDUCTIONS = {
    "ordinary": dict(cell="HH-masked"),
    "lookup": dict(cell="HH-masked", first_mode="lookup"),
    "projection": dict(cell="HH-masked", first_mode="projection"),
    "shared_attention": dict(cell="HH-masked", first_mode="shared_attention"),
    "last": dict(cell="HH-masked", last_queries=True),
}


def installed(replay, specification, observer=None):
    return install(
        torch,
        replay.model,
        replay.plan,
        replay.masks,
        observer=observer,
        observe_all=True,
        **specification,
    )


def trace_sequence(replays, specification, reference=None):
    """A/B/A may share one installation; traces compare every live layer cache."""
    request_index = 0
    tensors = {} if reference is None else reference["cache"]
    seen = set()
    errors = dict(cache=0.0, branch_logits=0.0, guided_logits=0.0)

    def observe(layer, index, step, k, v):
        for name, tensor in (("k", k), ("v", v)):
            key = (request_index, layer, index, name)
            actual = tensor[:, :, : step.end]
            seen.add(key)
            if reference is None:
                if not torch.isfinite(actual).all():
                    raise AssertionError(f"Nonfinite baseline cache {key}")
                tensors[key] = actual.clone()
            else:
                errors["cache"] = max(errors["cache"], compare(actual, tensors[key], str(key)))

    outputs = []
    start = time.perf_counter()
    with installed(replays[0], specification, observe):
        for request_index, replay in enumerate(replays):
            branch, guided = replay.run(collect=True, collect_guided=True)
            if reference is not None:
                for category, actuals, expected in (
                    ("branch_logits", branch, reference["outputs"][request_index][0]),
                    ("guided_logits", guided, reference["outputs"][request_index][1]),
                ):
                    for i, (actual, expected) in enumerate(zip(actuals, expected, strict=True)):
                        errors[category] = max(
                            errors[category],
                            compare(
                                actual, expected, f"{category} request {request_index} step {i}"
                            ),
                        )
            outputs.append((branch, guided))
    if reference is not None and seen != set(tensors):
        raise AssertionError("Incomplete request/layer/cache trace")
    return dict(cache=tensors, outputs=outputs), dict(
        passed=True,
        maxima=errors,
        requests=len(replays),
        cache_comparisons=len(seen) if reference is not None else 0,
        wall_s=time.perf_counter() - start,
        atol=ATOL,
        rtol=RTOL,
    )


def schedule_details(groups, layers=2):
    stages = steps(groups)
    pairs = Counter((s.added, s.queries) for s in stages)
    m = 1 + sum(groups)
    result = account(
        groups, output_batch=2, branches=2, heads=4, dim=16, layers=layers, element_bytes=4
    )
    result.update(
        groups=groups,
        closed_form_allowed=m * m - m * groups[-1] + sum(g * g for g in groups),
        dense_rectangles=sum((s.added + s.queries) * s.end for s in stages),
        ordered_pair_histogram=[
            dict(added=c, queries=g, count=n) for (c, g), n in sorted(pairs.items())
        ],
    )
    assert result["summary"]["allowed_pairs"] == result["closed_form_allowed"]
    return result


def operation_counts(groups, config):
    rows = []
    for i, step in enumerate(steps(groups)):
        duplicate = (
            config.output_batch * (step.added + step.queries - (i == 0)) if config.cfg != 1 else 0
        )
        rows.append(
            dict(
                step=i + 1,
                context_rows=step.added,
                query_rows=step.queries,
                projection_rows_eliminated=duplicate,
                duplicated_projected_rows_materialized=duplicate,
                duplicate_payload_bytes=duplicate * 3 * config.width * 4,
                final_context_output_mlp_rows_avoided=step.added
                * config.output_batch
                * (1 + (config.cfg != 1)),
            )
        )
    fraction = sum(s.added for s in steps(groups)) / (
        config.layers * sum(s.added + s.queries for s in steps(groups))
    )
    return dict(
        per_step=rows,
        final_mlp_row_fraction_removed=fraction,
        projection_rows_eliminated=sum(r["projection_rows_eliminated"] for r in rows),
        duplicate_payload_bytes=sum(r["duplicate_payload_bytes"] for r in rows),
        note="Operation/payload counts. CFG K/V still have both physical copies; no storage or DRAM saving claimed.",
    )


def identity(model, config):
    package = Path(__file__).resolve().parents[2]
    sources = ("benchmarks/cpu/timing.py", "benchmarks/replay.py", "benchmarks/cpu/experiment.py",
               "cache/schedule.py", "cache/layouts.py", "cache/harness.py", "cache/reductions.py",
               "cache/accounting.py", "benchmarks/probe.py", "benchmarks/cpu/selection.py", "records.py",
               "benchmarks/cpu/study.py", "benchmarks/cpu/working_set.py", "cache/group_sizes_lookup.json",
               "model/lpd.py", "model/block.py", "attention/registry.py", "model/mask.py")
    paths = [package / name for name in sources]
    return dict(
        config=asdict(config),
        weights_sha256=weight_digest(model),
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        threads=dict(intra_op=torch.get_num_threads(), inter_op=torch.get_num_interop_threads()),
        backend="SDPBackend.MATH",
        dtype="float32",
        device="cpu",
        code_sha256={p.relative_to(package).as_posix(): file_digest(p) for p in paths},
    )


def protocol():
    return dict(
        schema="lpd.cache.protocol.v1",
        config=asdict(Config()),
        blocks=9,
        repetitions=3,
        warmups=1,
        probe_blocks=5,
        probe_repetitions=16,
        read_counts=[0, 1, 2, 4, 8],
        tie=dict(relative=0.03, absolute_ms=0.10, sign_p=0.05),
        source_steps=20,
        development_steps=32,
        holdout_steps=24,
        selection_blocks=9,
        short_selection_blocks=2,
        confirmation_blocks=9,
        seed=41,
        primary="revised predictor minus carry-forward confirmation latency",
        direct_tie="Choose first in [HH-masked,NN-masked,HH-two,NN-two] within max(3% minimum median,0.10ms); no significance selection with two blocks",
        predictor_fallback="Carry source winner if unsupported prefix or predicted improvement <= max(3% source winner median,0.10ms), including layers",
        switch_rule="Minimize summed calibrated layer costs over fixed layout, static and both one-switch directions. Prefer static ties; use static if advantage <= resolution + measured dispatch overhead.",
        uncertainty="Paired sign test; deterministic 10000-resample paired bootstrap median CI (seed 41). Primary comparison prespecified, all other latency comparisons descriptive.",
        interaction_repeat="Additive arm repeats HH instead of measuring NN in each shape slot, for each reader",
        scope="fixed-token CPU replay including per-request order binding, embeddings, cache reset, blocks, head and CFG; excludes sampling, VQ, reusable preparation and evidence I/O",
    )


def benchmark(config, scenarios, specifications, protocol, out, seed_offset=0):
    """Interleave complete requests across both workload and implementation within blocks."""
    if Path(out).exists():
        raise ValueError("Use a new output path to preserve timing evidence")
    start = time.perf_counter()
    model = make_model(config)
    replays = {name: Replay(model, config, groups) for name, groups in scenarios.items()}
    result = dict(
        schema="lpd.cache.timings.v1",
        identity=identity(model, config),
        protocol=protocol,
        randomization_seed=protocol["seed"] + seed_offset,
        scenarios=scenarios,
        candidates=specifications,
        gates={},
        rows=[],
        failures=[],
        complete=False,
        preparation_s=time.perf_counter() - start,
        input_sha256={
            n: digest(
                dict(orders=r.orders.tolist(), tokens=r.tokens.tolist(), labels=r.labels.tolist())
            )
            for n, r in replays.items()
        },
    )
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for name, replay in replays.items():
            reference, gate = trace_sequence([replay], dict(cell="released"))
            result["gates"][name] = {"reference": gate}
            for cell, specification in specifications.items():
                tick = time.perf_counter()
                try:
                    _, result["gates"][name][cell] = trace_sequence(
                        [replay], specification, reference
                    )
                except (ValueError, RuntimeError, AssertionError) as exc:
                    result["gates"][name][cell] = dict(
                        passed=False, error=str(exc), wall_s=time.perf_counter() - tick
                    )
            del reference
        jobs = [
            (name, cell)
            for name in scenarios
            for cell in specifications
            if result["gates"][name][cell]["passed"]
        ]
        rng = random.Random(protocol["seed"] + seed_offset)
        for block in range(protocol["blocks"]):
            order = jobs.copy()
            rng.shuffle(order)
            for position, (name, cell) in enumerate(order):
                if any(f["scenario"] == name and f["cell"] == cell for f in result["failures"]):
                    continue
                replay = replays[name]
                tick = time.perf_counter()
                try:
                    setup = time.perf_counter()
                    with installed(replay, specifications[cell]):
                        setup_s = time.perf_counter() - setup
                        warmup_start = time.perf_counter()
                        for _ in range(protocol["warmups"]):
                            replay.run()
                        warmup_s = time.perf_counter() - warmup_start
                        samples = []
                        for _ in range(protocol["repetitions"]):
                            clock = time.perf_counter_ns()
                            replay.run()
                            samples.append((time.perf_counter_ns() - clock) / 1e6)
                    result["rows"].append(
                        dict(
                            scenario=name,
                            cell=cell,
                            block=block,
                            order=position,
                            samples_ms=samples,
                            median_ms=statistics.median(samples),
                            setup_s=setup_s,
                            warmup_s=warmup_s,
                            resource_s=time.perf_counter() - tick,
                        )
                    )
                except (ValueError, RuntimeError, AssertionError) as exc:
                    result["failures"].append(
                        dict(
                            scenario=name,
                            cell=cell,
                            error=str(exc),
                            resource_s=time.perf_counter() - tick,
                        )
                    )
                write(out, result)
    result.update(complete=True, total_wall_s=time.perf_counter() - start)
    result["medians_ms"] = {
        name: {
            c: statistics.median(
                r["median_ms"] for r in result["rows"] if r["scenario"] == name and r["cell"] == c
            )
            for c in specifications
            if sum(r["scenario"] == name and r["cell"] == c for r in result["rows"])
            == protocol["blocks"]
        }
        for name in scenarios
    }
    write(out, result)
    return result


def paired(values):
    values = list(values)
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Need finite paired differences")
    nonzero = [v for v in values if v != 0]
    n = len(nonzero)
    k = min(sum(v > 0 for v in nonzero), sum(v < 0 for v in nonzero))
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n) if n else 1.0
    rng = np.random.default_rng(41)
    medians = np.median(rng.choice(values, (10000, len(values)), replace=True), axis=1)
    return dict(
        raw_differences=values,
        median=statistics.median(values),
        mean=statistics.mean(values),
        median_ci95=np.quantile(medians, [0.025, 0.975]).tolist(),
        sign_p=p,
        valid_blocks=len(values),
    )


def comparison(data, scenario, a, b):
    rows = {
        (r["cell"], r["block"]): r["median_ms"] for r in data["rows"] if r["scenario"] == scenario
    }
    ids = range(data["protocol"]["blocks"])
    if a not in data["medians_ms"][scenario] or b not in data["medians_ms"][scenario]:
        raise ValueError(f"Incomplete timing for {scenario}: {a} versus {b}")
    result = paired(rows[a, i] - rows[b, i] for i in ids)
    median_a = data["medians_ms"][scenario][a]
    median_b = data["medians_ms"][scenario][b]
    threshold = max(0.10, 0.03 * min(median_a, median_b))
    result.update(
        a=a,
        b=b,
        median_a_ms=median_a,
        median_b_ms=median_b,
        resolution_ms=threshold,
        resolved=abs(median_a - median_b) > threshold and result["sign_p"] <= 0.05,
    )
    return result
