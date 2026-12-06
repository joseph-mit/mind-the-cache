"""Seven-shape calibrations, bounded source selection and a linear one-switch search."""

import math
from dataclasses import asdict
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.cpu.experiment import prepared_probe, time_call
from mind_the_cache.benchmarks.probe import fit_line
from mind_the_cache.records import nonnegative, write
from mind_the_cache.cache.layouts import CELLS, NATIVE
from mind_the_cache.cache.schedule import Step, load_groups, steps


def slots(kind):
    plan = steps(load_groups(256, 20))
    result = []
    if kind == "original":
        for i in (0, 6, 13, 19):
            s = plan[i]
            for tag, past in (("full", s.past), ("short", s.past // 2)):
                if tag == "short" and s.past == 0:
                    continue
                result.append(
                    dict(
                        id=f"{i+1}-{tag}",
                        source_step=i + 1,
                        tag=tag,
                        past=past,
                        added=s.added,
                        queries=s.queries,
                    )
                )
    elif kind == "bracket":
        for i in (0, 6, 19):
            s = plan[i]
            upper = 257 - s.added - s.queries
            for tag, past in (("low", 0), ("high", upper)):
                result.append(
                    dict(
                        id=f"{i+1}-{tag}",
                        source_step=i + 1,
                        tag=tag,
                        past=past,
                        added=s.added,
                        queries=s.queries,
                    )
                )
            if i == 6:
                result.append(
                    dict(
                        id="7-middle",
                        source_step=7,
                        tag="middle",
                        past=upper // 2,
                        added=s.added,
                        queries=s.queries,
                    )
                )
    else:
        raise ValueError(kind)
    assert len(result) == 7
    return result


def calibrate(config, protocol, kind, out, cap_s=None, arm="native"):
    """The cap includes preparation, warmup, measurement and fitting; partial evidence is retained."""
    if Path(out).exists():
        raise ValueError("Preserve prior calibration files")
    if cap_s is not None:
        nonnegative(cap_s, "cap_s")
    shapes = slots(kind)
    choices = {c: c for c in (NATIVE if arm == "native" else CELLS)}
    if arm == "additive":
        for method in ("masked", "two"):
            choices.pop("NN-" + method)
            choices["HH-repeat-" + method] = "HH-" + method
    if arm not in ("native", "paired", "additive"):
        raise ValueError("Unknown calibration arm")
    begin = time.perf_counter()
    rng = random.Random(protocol["seed"])
    result = dict(
        schema="lpd.cache.probes.v1",
        kind=kind,
        arm=arm,
        slots=shapes,
        cells=choices,
        config=asdict(config),
        environment=dict(
            torch=str(torch.__version__),
            numpy=np.__version__,
            python=platform.python_version(),
            platform=platform.platform(),
            threads=torch.get_num_threads(),
        ),
        read_counts=protocol["read_counts"],
        blocks=protocol["probe_blocks"],
        repetitions=protocol["probe_repetitions"],
        events=[],
        fits={},
        complete=False,
        cap_s=cap_s,
        status="running",
        setup_events=[],
    )
    functions = {}
    raw = {}

    def expired():
        return cap_s is not None and time.perf_counter() - begin >= cap_s

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for shape in shapes:
            for name, cell in choices.items():
                if expired():
                    break
                tick = time.perf_counter()
                step = Step(shape["past"], shape["added"], shape["queries"])
                try:
                    functions[shape["id"], name] = prepared_probe(config, step, cell, 257)[0]
                    for count in protocol["read_counts"]:
                        functions[shape["id"], name](count)
                        raw[shape["id"], name, count] = []
                    result["setup_events"].append(
                        dict(slot=shape["id"], cell=name, wall_s=time.perf_counter() - tick)
                    )
                except (RuntimeError, ValueError) as exc:
                    result.update(status="failed", error=str(exc))
                    result["setup_events"].append(
                        dict(
                            slot=shape["id"],
                            cell=name,
                            wall_s=time.perf_counter() - tick,
                            error=str(exc),
                        )
                    )
                    break
            if expired() or result["status"] == "failed":
                break
        jobs = [
            (shape["id"], name, count)
            for shape in shapes
            for name in choices
            for count in protocol["read_counts"]
        ]
        for block in range(protocol["probe_blocks"]):
            rng.shuffle(jobs)
            for position, (slot, name, count) in enumerate(jobs):
                if expired() or result["status"] == "failed" or (slot, name) not in functions:
                    break
                tick = time.perf_counter()
                try:
                    function = functions[slot, name]
                    value = time_call(lambda: function(count), protocol["probe_repetitions"])
                    nonnegative(value, "probe time")
                    raw[slot, name, count].append(value)
                    result["events"].append(
                        dict(
                            block=block,
                            order=position,
                            slot=slot,
                            cell=name,
                            reads=count,
                            us=value,
                            wall_s=time.perf_counter() - tick,
                        )
                    )
                except (RuntimeError, ValueError) as exc:
                    result.update(status="failed", error=str(exc))
                    break
            write(out, result)
            if expired() or result["status"] == "failed":
                break
    for shape in shapes:
        result["fits"][shape["id"]] = {}
        for name in choices:
            observations = {
                str(c): raw.get((shape["id"], name, c), []) for c in protocol["read_counts"]
            }
            if all(len(v) == protocol["probe_blocks"] for v in observations.values()):
                fitted = fit_line(
                    protocol["read_counts"],
                    [statistics.median(observations[str(c)]) for c in protocol["read_counts"]],
                )
                fitted.update(
                    write_only_us=statistics.median(observations["0"]), observations_us=observations
                )
                result["fits"][shape["id"]][name] = fitted
    complete = all(len(cells) == len(choices) for cells in result["fits"].values())
    result.update(
        complete=complete,
        status=(
            "complete"
            if complete
            else ("failed" if "error" in result else ("timeout" if expired() else "incomplete"))
        ),
        total_wall_s=time.perf_counter() - begin,
        completed_shape_cells=sum(len(c) for c in result["fits"].values()),
        expected_shape_cells=7 * len(choices),
        cap_overshoot_s=max(0.0, time.perf_counter() - begin - cap_s) if cap_s is not None else 0.0,
    )
    result["within_cap"] = cap_s is None or result["total_wall_s"] <= cap_s
    if complete and not result["within_cap"]:
        result["status"] = "completed_after_cap"
    write(out, result)
    return result


def interpolate(points, past):
    points = sorted(points)
    if len(points) < 2:
        raise ValueError("Two observed prefix endpoints are required")
    left, right = (points[0], points[1]) if past <= points[0][0] else (points[-2], points[-1])
    for a, b in zip(points, points[1:]):
        if a[0] <= past <= b[0]:
            left, right = a, b
            break
    if right[0] == left[0]:
        raise ValueError("Duplicate interpolation coordinates")
    ratio = (past - left[0]) / (right[0] - left[0])
    return left[1] + ratio * (right[1] - left[1])


def predictions(probes, groups, no_prefix=False, additive=False):
    if not probes.get("complete"):
        raise ValueError("Incomplete calibration cannot select a predictor")
    shape_rows = probes["slots"]
    pairs = {r["source_step"]: (r["added"], r["queries"]) for r in shape_rows}
    per_step = []
    for i, s in enumerate(steps(groups)):
        match = min(
            pairs, key=lambda k: (abs(pairs[k][0] - s.added) + abs(pairs[k][1] - s.queries), k)
        )
        measured = [r for r in shape_rows if r["source_step"] == match]
        lo = min(r["past"] for r in measured)
        hi = max(r["past"] for r in measured)
        if lo == hi:
            status = "endpoint" if s.past == lo else "outside"
        elif not lo <= s.past <= hi:
            status = "outside"
        else:
            status = "endpoint" if s.past in (lo, hi) else "interpolated"
        estimate = {}
        for cell in probes["cells"]:
            if probes["kind"] == "original":
                full = next(r for r in measured if r["tag"] == "full")
                short = next((r for r in measured if r["tag"] == "short"), full)
                a = probes["fits"][full["id"]][cell]
                b = probes["fits"][short["id"]][cell]
                delta = full["past"] - short["past"]
                slope = (a["read_us"] - b["read_us"]) / delta if delta else 0.0
                estimate[cell] = a["write_only_us"] + max(
                    0.0, a["read_us"] + (0 if no_prefix else s.past - full["past"]) * slope
                )
            else:
                w = interpolate(
                    [(r["past"], probes["fits"][r["id"]][cell]["write_only_us"]) for r in measured],
                    s.past,
                )
                r = interpolate(
                    [(r["past"], probes["fits"][r["id"]][cell]["read_us"]) for r in measured],
                    s.past,
                )
                estimate[cell] = max(0.0, w) + max(0.0, r)
        if additive:
            for method in ("masked", "two"):
                base = estimate["HH-" + method]
                repeat = "HH-repeat-" + method
                if repeat in estimate:
                    base = (base + estimate[repeat]) / 2
                estimate["HH-" + method] = base
                estimate["NN-" + method] = (
                    estimate["NH-" + method] + estimate["HN-" + method] - base
                )
        per_step.append(
            dict(
                step=i + 1,
                past=s.past,
                added=s.added,
                queries=s.queries,
                source_step=match,
                row_distance=abs(pairs[match][0] - s.added) + abs(pairs[match][1] - s.queries),
                sampled_prefix=[lo, hi],
                coverage=status,
                us={c: estimate[c] for c in NATIVE},
            )
        )
    totals = {c: sum(r["us"][c] for r in per_step) for c in NATIVE}
    return dict(
        per_step=per_step,
        total_layer_us=totals,
        order=sorted(NATIVE, key=lambda c: (totals[c], NATIVE.index(c))),
        outside_steps=[r["step"] for r in per_step if r["coverage"] == "outside"],
    )


def choose_medians(medians):
    valid = {c: v for c, v in medians.items() if c in NATIVE and math.isfinite(v) and v >= 0}
    if not valid:
        raise ValueError("No correct timed native candidate")
    minimum = min(valid.values())
    threshold = max(0.1, 0.03 * minimum)
    return next(c for c in NATIVE if c in valid and valid[c] <= minimum + threshold)


def select(prediction, carry, source_ms, layers, revised=False):
    choice = prediction["order"][0]
    threshold = max(0.1, 0.03 * source_ms)
    advantage = (
        (prediction["total_layer_us"][carry] - prediction["total_layer_us"][choice]) * layers / 1000
    )
    reason = None
    if revised and prediction["outside_steps"]:
        reason = "unsupported_prefix"
    elif revised and advantage <= threshold:
        reason = "below_source_resolution"
    return dict(
        choice=carry if reason else choice,
        predicted_choice=choice,
        fallback=reason,
        predicted_advantage_ms=advantage,
        threshold_ms=threshold,
    )


def switch_plan(prediction, groups, carry, source_ms, layers, overhead_ms=0.0):
    length = len(groups)
    choices = []
    for layout in "HN":
        arrays = {
            m: [r["us"][layout + layout + "-" + m] for r in prediction["per_step"]]
            for m in ("masked", "two")
        }
        sums = {m: np.r_[0.0, np.cumsum(a)] for m, a in arrays.items()}
        for method in ("masked", "two"):
            choices.append((float(sums[method][-1]), 0, layout, method, method, 0))
        for first, second in (("masked", "two"), ("two", "masked")):
            for split in range(1, length):
                cost = float(sums[first][split] + sums[second][-1] - sums[second][split])
                choices.append((cost, 1, layout, first, second, split))
    best = min(choices)
    static = min(c for c in choices if c[1] == 0)
    gain = (static[0] - best[0]) * layers / 1000
    threshold = max(0.1, 0.03 * source_ms) + max(0.0, overhead_ms)
    reason = None
    if prediction["outside_steps"]:
        layout, method = carry[0], carry[3:]
        best = (prediction["total_layer_us"][carry], 0, layout, method, method, 0)
        reason = "unsupported_prefix"
    elif best[1] and gain <= threshold:
        best = static
        reason = "below_resolution_and_dispatch_cost"
    _, mixed, layout, first, second, split = best
    plan = [first] * split + [second] * (length - split) if mixed else [first] * length
    return dict(
        specification=dict(cell=layout + layout + "-" + first, reader_plan=plan),
        layout=layout,
        split=split if mixed else None,
        direction=[first, second],
        static=not mixed,
        predicted_layer_us=best[0],
        predicted_gain_ms=gain,
        threshold_ms=threshold,
        fallback=reason,
        alternatives=4 + 4 * (length - 1),
        complexity="O(steps) prefix sums, no search in request loop",
    )


def deployment_cost(selection_s, latency_ms, requests):
    nonnegative(selection_s, "selection_s")
    nonnegative(latency_ms, "latency_ms")
    if type(requests) is not int or requests < 0:
        raise ValueError("Requests must be a nonnegative integer")
    return selection_s + requests * latency_ms / 1000


def deployment_crossing(cost_a, ms_a, cost_b, ms_b, resolved=True):
    for n, v in (("cost_a", cost_a), ("ms_a", ms_a), ("cost_b", cost_b), ("ms_b", ms_b)):
        nonnegative(v, n)
    extra = cost_a - cost_b
    saving = (ms_b - ms_a) / 1000
    result = dict(extra_selection_s=extra, saved_seconds_per_request=saving, requests=None)
    if not resolved:
        result["status"] = "latency_uncertain"
        return result
    if saving == 0:
        result["status"] = "equal" if extra == 0 else ("dominates" if extra < 0 else "never_repays")
    elif saving > 0:
        if extra <= 0:
            result["status"] = "dominates"
        else:
            result.update(status="wins_above", requests=extra / saving)
    elif extra >= 0:
        result["status"] = "never_repays"
    else:
        result.update(status="wins_below", requests=extra / saving)
    return result
