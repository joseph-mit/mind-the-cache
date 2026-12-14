"""Reconstruct the execution, regrouping and transfer experiments on a CPU.

A process, a request block and an image ID are different sampling units. Keep
their contrasts separate even when two studies use the same model and GPU.
"""

import argparse
import csv
import hashlib
from importlib.resources import files
from io import BytesIO
import itertools
import json
import math
from pathlib import Path

import numpy as np

from mind_the_cache.cache.schedule import steps
from mind_the_cache.results import comparisons, experiments
from mind_the_cache.results.integrity import require

DATA = files("mind_the_cache.results").joinpath("studies")
MODES = ("ordinary_normal", "ordinary", "prepared", "step_graph", "whole_graph", "compile")
LABELS = ("Eager, cached weights", "Eager, uncached", "Prepared", "Step graphs", "Sampler graph", "Compiled")
READERS = ("released", "direct", "fused", "selective_fused")


def table(name):
    with DATA.joinpath(name + ".csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def document(name):
    return json.loads(DATA.joinpath(name + ".json").read_text(encoding="utf8"))


def verify():
    hashes = document("SHA256")
    for name, expected in hashes.items():
        digest = hashlib.sha256(DATA.joinpath(name).read_bytes()).hexdigest()
        require(digest == expected, f"Checksum mismatch in {name}")
    return len(hashes)


def paired(rows, field, arms, value, n):
    """Return arms × blocks, requiring exactly one observation in each cell."""
    times = np.full((len(arms), n), np.nan)
    for row in rows:
        i, j = arms.index(row[field]), int(row["block"])
        require(0 <= j < n and np.isnan(times[i, j]), f"Duplicate or invalid block {i}/{j}")
        times[i, j] = float(row[value])
    require(np.all(np.isfinite(times) & (times > 0)), f"Incomplete or nonpositive {value}")
    return times


def interval(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def request_costs(modes, count):
    """Compare setup plus warm latency for a sequence of single-image requests."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("Expected a positive number of requests")
    totals = {}
    for name in ("ordinary_normal", "prepared", "step_graph"):
        mode = modes[name]
        totals[name] = dict(
            estimate_ms=mode["setup_s"] * 1000 + count * mode["ms"],
            campaign_ms=[s + count * t for s, t in zip(mode["campaign_setup_ms"], mode["campaign_ms"], strict=True)],
        )
    best = min(row["estimate_ms"] for row in totals.values())
    minima = [min(costs) for costs in zip(*(row["campaign_ms"] for row in totals.values()), strict=True)]
    for row in totals.values():
        row["lowest_estimate"] = row["estimate_ms"] == best
        row["lowest_in_campaign"] = [value == low for value, low in zip(row["campaign_ms"], minima)]
    return totals


def execution():
    times, meta = table("requests"), table("execution")
    medians, setup, diagnostics, setup_ms = {}, {}, {}, {}
    require(len(times) == 1080 and len(meta) == 36, "Expected 36 processes of 30 requests")
    slots = {(int(r["campaign"]), int(r["position"])) for r in meta}
    require(slots == set(itertools.product(range(6), repeat=2)), "Missing or duplicate process position")
    # The same draw must reach all six implementations in each block.
    for t in times:
        expected = 41 + 1000 * int(t["campaign"]) + 100 + int(t["block"])
        require(int(t["seed"]) == expected, "Mismatched request seed")
    for mode in MODES:
        runs = sorted([r for r in meta if r["mode"] == mode], key=lambda r: int(r["campaign"]))
        require(sorted(int(r["position"]) for r in runs) == list(range(6)), "Incomplete rotation")
        requests = []
        for i, r in enumerate(runs):
            require(int(r["campaign"]) == i and int(r["warmups"]) == 5, "Process order or warm-up mismatch")
            rows = [t for t in times if t["mode"] == mode and int(t["campaign"]) == i]
            require(all(int(t["input"]) == int(t["block"]) % 2 for t in rows), "Input rotation mismatch")
            requests.append(paired(rows, "mode", [mode], "wall_ms", 30)[0])
        medians[mode] = np.median(requests, axis=1)
        setup[mode] = float(np.median([float(r["execution_setup_s"]) for r in runs]))
        setup_ms[mode] = np.array([float(r["execution_setup_s"]) * 1000 for r in runs])
        agreement = [float(r["reference_token_agreement"]) for r in runs]
        diagnostics[mode] = dict(
            timed_requests=int(np.size(requests)),
            slowest_ms=float(np.max(requests)),
            anchor_range=[min(agreement), max(agreement)],
            histories=sum(int(r["histories"]) for r in runs),
            strict_passes=sum(int(r["strict_passes"]) for r in runs),
        )
        for k in ("max_cache_error", "max_guided_error", "max_envelope_ratio"):
            diagnostics[mode][k] = max((float(r[k]) for r in runs if r[k]), default=None)
    # Enumerate every ordered resample of the six campaigns. No simulation noise.
    ix = np.array(list(itertools.product(range(6), repeat=6)))
    modes = {
        m: dict(
            ms=float(np.median(x)),
            ci=interval(np.median(x[ix], axis=1)),
            setup_s=setup[m],
            campaign_ms=x.tolist(),
            campaign_setup_ms=setup_ms[m].tolist(),
            **diagnostics[m],
        )
        for m, x in medians.items()
    }
    contrasts = {}
    for a, b in itertools.combinations(MODES, 2):
        diff = medians[a] - medians[b]
        saving = float(np.median(diff))
        cost = max(0.0, setup[b] - setup[a])
        contrasts[f"{a}/{b}"] = dict(
            speedup=modes[a]["ms"] / modes[b]["ms"],
            speedup_ci=interval(np.median(medians[a][ix], axis=1) / np.median(medians[b][ix], axis=1)),
            leave_one_out=[
                float(np.median(np.delete(medians[a], j)) / np.median(np.delete(medians[b], j))) for j in range(6)
            ],
            faster_with_setup={str(n): int((diff * n > setup_ms[b] - setup_ms[a]).sum()) for n in range(1, 10)},
            saving_ms=saving,
            ci=interval(np.median(diff[ix], axis=1)),
            break_even=math.ceil(1000 * cost / saving) if saving > 0 else None,
        )
    # Take differences before pooling. The medians of two differences need
    # not sum to the median of their total.
    stages = []
    for i, (e, p, r) in enumerate(zip(medians["ordinary_normal"], medians["prepared"], medians["step_graph"])):
        stages.append(
            dict(
                campaign=i,
                eager_ms=float(e),
                prepared_ms=float(p),
                replay_ms=float(r),
                preparation_saved_ms=float(e - p),
                replay_saved_ms=float(p - r),
                replay_share=float((p - r) / (e - r)) if e > r else None,
            )
        )
    costs = {str(n): request_costs(modes, n) for n in range(1, 9)}
    return dict(modes=modes, contrasts=contrasts, stages=stages, request_costs=costs)


def activity():
    """Merge overlapping Nsight kernel, copy and memset intervals in integer nanoseconds."""
    with np.load(BytesIO(DATA.joinpath("activity.npz").read_bytes()), allow_pickle=False) as records:
        for r in table("traces"):
            data = records[r["mode"] + "_" + r["trace"]]
            starts = data[:, 0].cumsum()
            ends = np.maximum.accumulate(starts + data[:, 1])
            separate = starts[1:] > ends[:-1]
            left, right = starts[np.r_[True, separate]], ends[np.r_[separate, True]]
            busy = float((right - left).sum() / 1e6)
            require(abs(busy - float(r["gpu_busy_ms"])) < 1e-5, "Trace union disagrees with recorded total")
            gaps = left[1:] - right[:-1]
            yield (
                r["mode"],
                dict(
                    trace=int(r["trace"]),
                    kernels=int(r["kernel_count"]),
                    window_ms=float(r["window_ms"]),
                    busy_ms=busy,
                    busy_pct=100 * busy / float(r["window_ms"]),
                    gaps_10us=int((gaps > 10000).sum()),
                    gaps_5us=int((gaps > 5000).sum()),
                ),
                left,
                right,
            )


def context(groups):
    """Count earlier image positions visible to each target, in prediction order."""
    plan = steps(groups)
    return np.repeat([s.live - 1 for s in plan], groups)


def counts(groups):
    plan = steps(groups)
    return dict(
        visits=sum(s.past for s in plan),
        committed=plan[-1].live,
        allowed=sum(s.added * s.live + s.queries * s.end for s in plan),
        dense=sum((s.added + s.queries) * s.end for s in plan),
        peak=max(s.added + s.queries for s in plan),
    )


def schedules():
    out = {}
    for key, study in document("schedules").items():
        arms = study["arms"]
        names = [a["name"] for a in arms]
        times = [t for t in table("schedule_blocks") if t["study"] == key]
        ms = paired(times, "name", names, "ms_image", 30)
        require(len({(t["block"], t["seed"], t["order"]) for t in times}) == 30, "Unpaired inputs")
        draws = [r for r in table("schedule_draws") if r["study"] == key]
        require([int(r["draw"]) for r in draws] == list(range(study["resamples"])), "Missing FID resamples")
        ix = np.random.default_rng(165).integers(30, size=(10000, 30))
        boot = np.median(ms[:, ix], axis=-1)
        for a, values in zip(arms, ms):
            a.update(ms=float(np.median(values)), **counts(a["groups"]))
        change = context(arms[1]["groups"]) - context(arms[0]["groups"])
        out[key] = dict(
            **study,
            delta_ms=arms[1]["ms"] - arms[0]["ms"],
            ms_ci=interval(boot[1] - boot[0]),
            delta_fid=arms[1]["fid"] - arms[0]["fid"],
            fid_ci=interval([float(r["delta_fid"]) for r in draws]),
            more=int((change > 0).sum()),
            fewer=int((change < 0).sum()),
            gained=int(change[change > 0].sum()),
            lost=int(-change[change < 0].sum()),
            prior_pairs=int(context(arms[0]["groups"]).sum()),
            changed=int(np.count_nonzero(change)),
        )
    return out


def step_sweep():
    times = table("step_blocks")
    quality = {(float(r["cfg"]), int(r["steps"])): float(r["fid50k"]) for r in table("step_quality")}
    out = []
    for cfg, n in ((4.8, 16), (4.8, 20), (4.8, 24), (4.8, 32), (5.4, 32)):
        rows = [r for r in times if float(r["cfg"]) == cfg and int(r["steps"]) == n]
        x, y = paired(rows, "arm", ["released", "HH-masked"], "ms", 30)
        out.append(
            dict(
                cfg=cfg,
                steps=n,
                released=float(np.median(x)),
                range_ms=float(np.median(y)),
                wins=int((y < x).sum()),
                reported_fid=quality.get((cfg, n)),
            )
        )
    return out


def transfer():
    result = {}
    for batch, q in document("randar_quality").items():
        rows = [t for t in table("randar") if t["batch"] == batch]
        times = paired(rows, "reader", READERS, "decoded_ms", 72) / int(batch)
        orders = [
            tuple(t["reader"] for t in sorted(rows, key=lambda z: int(z["position"])) if int(t["block"]) == b)
            for b in range(72)
        ]
        for i in (0, 24, 48):
            require(set(orders[i : i + 24]) == set(itertools.permutations(READERS)), "Missing reader permutation")
        contrast = q["selective_vs_full_fusion"]["selective_fused_vs_fused"]
        # The original logger divided allocated bytes by 1024² before recording peak_mem_mb.
        stream = q["stream_timing"]
        peak = {reader: stream[reader]["peak_mem_mb"] for reader in READERS}
        require(all(math.isfinite(v) and v > 0 for v in peak.values()), "Invalid peak allocation")
        result[batch] = dict(
            ms=dict(zip(READERS, np.median(times, axis=1).tolist())),
            peak_mib=peak,
            memory_reduction={reader: 1 - v / peak["released"] for reader, v in peak.items()},
            sampler_images_per_second={reader: stream[reader]["imgs_per_sec"] for reader in READERS},
            fused_wins=int((times.argmin(axis=0) == READERS.index("fused")).sum()),
            selective_cache_max=q["replay"]["selective_fused"]["cache_max_err"],
            reported_delta=contrast["delta_fid"],
            reported_ci=[contrast["ci95_low"], contrast["ci95_high"]],
        )
    return result


def tuning_cost():
    """Recover the cost per request for the measured A100 mix in Table 4."""
    summary = document("a100_tuning")
    observations = table("a100_reader_selection")
    gains = {int(r["batch"]): float(r["ms_saved_per_request"]) for r in observations}
    # The PyTorch contrast was reported only for the equal mix.
    mix = summary["requests_per_batch_size"]
    sizes = {1, 16, 24, 64}
    require(mix == {str(b): 1 for b in sizes}, "The reported PyTorch comparison needs one request per size")
    require(len(observations) == len(sizes) and set(gains) == sizes, "Missing or duplicate A100 batch")
    total = math.fsum(gains.values())
    cost = summary["reported_tuning_seconds"]
    contrasts = {
        "H20 rule": total / len(gains),
        "PyTorch": summary["reported_mean_saving_vs_pytorch_ms"],
    }
    require(math.isfinite(cost) and cost > 0, "Invalid tuning cost")
    require(all(math.isfinite(v) and v > 0 for v in contrasts.values()), "No finite tuning break-even point")
    return dict(
        tuning_seconds=cost,
        savings_ms=contrasts,
        batch24_fraction=gains[24] / total,
        # Inputs are rounded. Report estimates to the nearest hundred requests.
        approximate_requests={k: int(round(cost * 1000 / v, -2)) for k, v in contrasts.items()},
    )


def frontier():
    """Compare completed, validated programs at the same elapsed time in each run."""
    records = table("h20_search_frontier")
    runs = []
    for seed in ("41", "42", "43"):

        def events(policy):
            return [r for r in records if r["seed"] == seed and r["policy"] == policy and r["best_correct_ms"]]

        manual, whole = events("manual"), events("whole")
        finish = float(manual[-1]["finish_s"])

        def best(rows, cutoff=math.inf):
            return min(float(r["best_correct_ms"]) for r in rows if float(r["elapsed_s"]) <= cutoff)

        runs.append(
            dict(
                seed=int(seed),
                cutoff_s=finish,
                enumeration_ms=best(manual),
                equal_time_ms=best(whole, finish),
                final_ms=best(whole),
            )
        )
    return dict(runs=runs, **{k: float(np.median([r[k] for r in runs])) for k in runs[0] if k.endswith("_ms")})


def layout_effect():
    """Resample eight schedule pairs without materializing 8**8 ordered samples."""
    records = table("h20_reuse_pairs")
    require(len(records) == len({r["pair"] for r in records}) == 8, "Expected eight schedule pairs")

    def gap(row, order):
        return float(row[order + "_HH_ms"]) - float(row[order + "_NN_ms"])

    changes = np.array([gap(r, "large_first") - gap(r, "small_first") for r in records])
    ix = np.array(list(itertools.combinations_with_replacement(range(8), 8)))
    factorials = np.array([math.factorial(i) for i in range(9)])
    multiplicities = np.array([(ix == i).sum(axis=1) for i in range(8)])
    weights = factorials[8] // factorials[multiplicities].prod(axis=0)
    require(weights.sum() == 8**8, "Incorrect resampling weights")
    medians = np.median(changes[ix], axis=1)
    order = medians.argsort()
    select = np.searchsorted(weights[order].cumsum(), np.array([0.025, 0.975]) * 8**8)
    return dict(ms=float(np.median(changes)), ci=medians[order[select]].tolist(), pairs_ms=changes.tolist())


def key_error():
    (row,) = table("randar_saved_key")
    return dict(
        write_step=int(row["write_step"]),
        read_step=int(row["read_step"]),
        rows=int(row["earlier_key_rows"]),
        factor=float(row["rmse_fused_keys"]) / float(row["rmse_released_keys"]),
    )


def analyze():
    n = verify()
    traces = {m: [] for m in MODES}
    for mode, r, _, _ in activity():
        traces[mode].append(r)
    require(all(len(v) == 3 for v in traces.values()), "Expected three traces per mode")
    profiles = {
        m: {k: float(np.median([r[k] for r in rows])) for k in rows[0] if k != "trace"} for m, rows in traces.items()
    }
    data = dict(
        files=n,
        execution=execution(),
        profiles=profiles,
        traces=traces,
        schedules=schedules(),
        sweep=step_sweep(),
        randar=transfer(),
        a100=tuning_cost(),
        search=frontier(),
        refinement=experiments.refinement(table, document),
        tiles=experiments.projection(document("tile_blocks")),
        latency=experiments.latency(table),
        grid=document("paired_grid"),
        layout_effect=layout_effect(),
        key_error=key_error(),
        native_models=table("scaling"),
        variants=document("variants"),
        layout_cost=comparisons.layout_cost(),
        writers=comparisons.writer_comparisons(table("writer_matrix")),
        schedule_search=comparisons.schedule_search(document("search512")),
    )
    data["sampling"] = comparisons.sampling_times(data["variants"])
    study = document("step_pairs")
    data.update(comparisons.step_evidence(study, table("step_blocks"), table("step_digests")))
    scores = {r["steps"]: r["fid"]["released"] for r in study["quality"]}
    for r in data["sweep"]:
        if r["cfg"] == 4.8:
            require(round(scores[r["steps"]], 4) == r["reported_fid"], "Published FID differs from final run")
    data["highlights"] = experiments.highlights(data)
    data["payback"] = experiments.payback(data)
    return data


def report(data):
    lines = comparisons.sampler_table(data) + [
        "## Sampler execution",
        "",
        "Each row summarizes six process medians on H20. "
        "Latency includes image decoding. Activity columns are medians of three separate traces per mode.",
        "",
        "| Mode | ms/image | Setup (s) | Kernels | Gaps >10 µs | Active time |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in zip(MODES, LABELS):
        r = data["execution"]["modes"][name]
        p = data["profiles"][name]
        lines.append(
            f"| {label} | {r['ms']:.2f} | {r['setup_s']:.3f} | {p['kernels']:,.0f} | "
            f"{p['gaps_10us']:,.0f} | {p['busy_pct']:.1f}% |"
        )
    lines += [
        "",
        "### What does replay save?",
        "",
        "Speedups divide medians. For time saved, subtract within each campaign before taking the median.",
        "Intervals use all 46,656 paired resamples of six campaigns.",
        "",
        "| Comparison | Speedup [95% interval] | Time saved in ms [95% interval] |",
        "| :--- | ---: | ---: |",
    ]
    contrasts = data["execution"]["contrasts"]
    for key, label in (
        ("ordinary_normal/step_graph", "Eager to step replay"),
        ("prepared/step_graph", "Prepared to step replay"),
        ("step_graph/whole_graph", "Step replay to a single graph"),
    ):
        row = contrasts[key]
        lo, hi = row["speedup_ci"]
        a, b = row["ci"]
        lines.append(
            f"| {label} | {row['speedup']:.2f}× [{lo:.2f}, {hi:.2f}] | {row['saving_ms']:.2f} [{a:.2f}, {b:.2f}] |"
        )
    lines += [
        "",
        "### Where does the time go?",
        "",
        "Each row pairs three processes from one campaign. Preparation replaces eager execution. "
        "Replay then runs the prepared steps as CUDA Graphs with standard PyTorch attention.",
        "Divide the second saving by the total saving in the same row to get the replay share.",
        "",
        "| Campaign | Eager (ms) | Prepared (ms) | Replayed (ms) | Saved by preparation (ms) | Saved by replay (ms) | Replay share |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage in data["execution"]["stages"]:
        share = stage["replay_share"]
        fraction = f"{share:.1%}" if share is not None else "—"
        lines.append(
            f"| {stage['campaign'] + 1} | {stage['eager_ms']:.2f} | {stage['prepared_ms']:.2f} | "
            f"{stage['replay_ms']:.2f} | {stage['preparation_saved_ms']:.2f} | {stage['replay_saved_ms']:.2f} | {fraction} |"
        )
    leave = contrasts["ordinary_normal/step_graph"]["leave_one_out"]
    step = data["execution"]["modes"]["step_graph"]
    eager = contrasts["ordinary_normal/step_graph"]["faster_with_setup"]
    cost = contrasts["prepared/step_graph"]["faster_with_setup"]
    lines += [
        "",
        f"The slowest of {step['timed_requests']} timed requests with step replay took "
        f"{step['slowest_ms']:.2f} ms after warmup. The inputs alternated between two class and order pairs. "
        f"Omitting one campaign at a time gives {min(leave):.2f}–{max(leave):.2f}× versus eager execution.",
        "",
        "To estimate total time, add setup to the median request time multiplied by the number of images. "
        f"Replay beat eager execution in {eager['4']}/6 campaigns at four images and {eager['6']}/6 at six. "
        f"It beat preparation alone in {cost['6']}/6 campaigns at six images and {cost['8']}/6 at eight.",
        "",
        "## Regrouping the same spatial order",
        "",
        "Each change subtracts the first schedule from the second. Timing uses 30 paired blocks. "
        "Quality intervals use saved paired differences in Fréchet Inception Distance (FID).",
        "",
        "| Change | Time in ms [95% interval] | FID [95% interval] |",
        "| :--- | ---: | ---: |",
    ]
    for key, label in (
        ("reuse", "Small groups first → large groups first"),
        ("resolution512", "Released → final groups of 32"),
    ):
        x = data["schedules"][key]
        lines.append(
            f"| {label} | {x['delta_ms']:+.2f} [{x['ms_ci'][0]:+.2f}, {x['ms_ci'][1]:+.2f}] | "
            f"{x['delta_fid']:+.4f} [{x['fid_ci'][0]:+.4f}, {x['fid_ci'][1]:+.4f}] |"
        )
    r = data["schedules"]["reuse"]
    a, b = r["arms"]
    eff = data["layout_effect"]
    lines += [
        "",
        f"Both orders allow {a['allowed']:,} of {a['dense']:,} attention pairs. "
        f"Visits to earlier rows rise from {a['visits']:,} to {b['visits']:,}. "
        f"The swap replaces {r['lost']} of {r['prior_pairs']:,} visible token pairs ({100 * r['lost'] / r['prior_pairs']:.1f}%). "
        f"Of 256 predictions, {r['more']} see more tokens, {r['fewer']} see fewer and {256 - r['changed']} see the same tokens.",
        "",
        f"The change in the head-major minus token-major timing gap was {eff['ms']:+.2f} ms "
        f"[{eff['ci'][0]:.2f}, {eff['ci'][1]:.2f}] over eight matched pairs.",
    ]
    lines += [
        "",
        "## Step count",
        "",
        "| Steps | Guidance | Released (ms) | Our cache (ms) | Wins / 30 | Reported FID |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["sweep"]:
        fid = f"{r['reported_fid']:.4f}" if r["reported_fid"] is not None else "—"
        lines.append(f"| {r['steps']} | {r['cfg']} | {r['released']:.2f} | {r['range_ms']:.2f} | {r['wins']} | {fid} |")
    lines += comparisons.quality_tables(data)
    search = data["search"]
    lines += [
        "",
        "## Search at equal elapsed time",
        "",
        f"Median latency over three runs was {search['enumeration_ms']:.2f} ms "
        f"for the eight handwritten choices. Search over the full sampler reached {search['equal_time_ms']:.2f} ms "
        f"by the time enumeration finished and {search['final_ms']:.2f} ms by the end of its own budget.",
        "",
        "### A second search from an optimized sampler",
        "",
        "Five repeats per strategy. Times are median ms per decoded image. Gain is the median of five "
        "paired savings against the starting program. The last two columns force the selected program "
        "on a batch of four new classes and orders.",
        "",
        "| Strategy | Search | New seed | Gain (ms) | Batch 4, 20 steps | Batch 4, 32 steps |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    ref = data["refinement"]
    for r in ref["rows"]:
        values = ["—" if value is None else f"{value:.2f}" for k, value in r.items() if k != "method"]
        lines.append(f"| {r['method']} | " + " | ".join(values) + " |")
    lines += [
        "",
        "### Which proposals passed?",
        "",
        "| Feedback | Round 1 | Round 2 | Round 3 | Later proposals |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for mode, label in zip(experiments.MODES, ("None", "Checks only", "Checks and times")):
        cells = [f"{n}/{d}" for n, d in ref["counts"][mode]]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    cost = ref["totals"]
    lines += [
        "",
        f"The 35 main runs used {cost['gpu_s']:,.2f} GPU-side seconds and "
        f"{cost['search_wall_s']:,.2f} summed elapsed seconds, including {cost['api_completed']:.0f} calls "
        f"with {cost['input_tokens']:,.0f} input and {cost['output_tokens']:,.0f} output tokens. "
        "The ten checks-only runs are separate.",
        "",
        "### Projecting 20 markers in one attention layer",
        "",
        "Medians of eleven timing blocks on H20. Saving is the median percentage saved within a block. "
        "Each block times 32 calls. Equal outputs refer to this synthetic input.",
        "",
        "| Batch | Rows | Original (µs) | Compact (µs) | Saving | Faster blocks | Equal outputs |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in data["tiles"]:
        t = r["median_gpu_us"]
        lines.append(f"| {r['batch']} | {r['total_rows']} | {t['current']:.2f} | {t['compact']:.2f} | "
                     f"{r['paired_saving_pct']:+.2f}% | {r['faster_blocks']}/11 | "
                     f"{'Yes' if r['gate']['output_bitwise_equal'] else 'No'} |")
    lines += [
        "",
        "### The 16-image grid",
        "",
        "The recorded run matched all 4,096 token IDs and all decoded pixels. The SHA-256 prefix for "
        f"the raw pixels was `{data['grid']['reported']['pixel_sha256_prefix']}`. "
        "Use `./reproduce.sh --grid` to run the comparison on a GPU.",
        "",
        "## RandAR",
        "",
        "Median milliseconds per image through decoding on H20. Quality estimates come from saved summaries.",
        "",
        "| Batch | Released | Direct | Fused | Selective | Fused fastest / 72 | FID, selective − fused [95% interval] |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b, q in data["randar"].items():
        lines.append(
            f"| {b} | "
            + " | ".join(f"{q['ms'][m]:.2f}" for m in READERS)
            + f" | {q['fused_wins']} | {q['reported_delta']:+.4f} [{q['reported_ci'][0]:+.4f}, {q['reported_ci'][1]:+.4f}] |"
        )
    lines += [
        "",
        "### Peak GPU memory during the RandAR quality runs",
        "",
        "Throughput covers sampling. Peak allocation includes decoding and feature extraction.",
        "",
        "| Batch | Reader | Sampling (images/s) | Peak (MiB) | Reduction vs. released |",
        "| ---: | :--- | ---: | ---: | ---: |",
    ]
    for b, q in data["randar"].items():
        for reader in READERS:
            name = reader.replace("_", " ").capitalize()
            change = "—" if reader == "released" else f"{q['memory_reduction'][reader]:.1%}"
            lines.append(
                f"| {b} | {name} | {q['sampler_images_per_second'][reader]:.2f} | "
                f"{q['peak_mib'][reader]:,.0f} | {change} |"
            )
    tune = data["a100"]
    lines += [
        "",
        "## When does tuning on A100 recover its cost?",
        "",
        f"Tuning took {tune['tuning_seconds']:.2f} s for batches of 1, 16, 24 and 64. "
        "Each request returns one batch. All four sizes occur equally often.",
        "",
        "| Starting policy | Saved per request | Approximate requests to break even |",
        "| :--- | ---: | ---: |",
    ]
    for policy, ms in tune["savings_ms"].items():
        lines.append(f"| {policy} | {ms:.2f} ms | {tune['approximate_requests'][policy]:,.0f} |")
    lines += [
        "",
        f"Batch 24 accounts for {tune['batch24_fraction']:.0%} of the saving over the H20 rule. "
        "We use the reported mean saving over PyTorch with range writes. "
        "Break-even divides the one-time cost by the mean saving per request.",
    ]
    err = data["key_error"]
    lines += [
        "",
        f"In a separate A100 trace, restoring {err['rows']} earlier keys reduced the root mean square error "
        f"at step {err['read_step']} by a factor of {err['factor']:.0f}.",
        "",
        "## Native LPD checkpoints",
        "",
        "Mean milliseconds per image on H20 using random position orders.",
        "",
        "| Model | Pixels per side | Batch | PyTorch | Fixed split | Direct | Fused | Two kernels | Projection variant |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = {}
    for row in data["native_models"]:
        key = row["model"].replace("lpd_", "LPD-").upper(), row["img_size"], row["batch"]
        groups.setdefault(key, {})[row["kernel"]] = float(row["ms_per_img"])
    for key, methods in groups.items():
        vals = [
            methods[name]
            for name in (
                "baseline",
                "split_cq_qq_unified_fixed",
                "query_buffer_triton",
                "fused_query",
                "split_cq_qq_triton",
                "s54_query_fused",
            )
        ]
        lines.append(
            "| " + " | ".join(list(key) + [f"**{v:.2f}**" if v == min(vals) else f"{v:.2f}" for v in vals]) + " |"
        )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = analyze()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in [("table4", data["payback"]),
                          ("sampling", data["sampling"]), ("writers", data["writers"]),
                          ("step_pairs", data["step_pairs"]), ("schedule_search", data["schedule_search"]["decisions"]),
                          ("latency", [dict(method=k, **v) for k, v in data["latency"].items()]),
                          ("refinement", data["refinement"]["rows"]), ("winners", data["refinement"]["winners"])]:
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    with (args.out / "table1.csv").open("w", newline="", encoding="utf8") as stream:
        table1 = csv.writer(stream)
        table1.writerow(["comparison", "unit", "before", "after", "change", "evidence"])
        table1.writerows(data["highlights"])
    (args.out / "studies.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (args.out / "studies.md").write_text(report(data), encoding="utf8")
    print(f"Verified {data['files']} study files. Results in {args.out / 'studies.md'}")


if __name__ == "__main__":
    main()
