"""Paired comparisons, block timings and the five-repeat H20 refinement study."""

import hashlib
import itertools
import math
from collections import Counter
from importlib.resources import files
from statistics import median

import numpy as np

from mind_the_cache.benchmarks.extended.tiles import summarize
from mind_the_cache.results.data import load_json, rows
from mind_the_cache.results.integrity import require


STRATEGIES = {
    "handwritten": "Fixed handwritten code",
    "start": "Starting program",
    "autotune": "Conventional tuning",
    "random_valid": "Random search",
    "astra_blind": "GPT-6 Astra, no feedback",
    "astra_feedback": "GPT-6 Astra, checks and times",
    "sol_blind": "GPT-6.1 Sol, no feedback",
    "sol_feedback": "GPT-6.1 Sol, checks and times",
}
MODELS = ("astra", "sol")
MODES = ("blind", "correctness", "feedback")
WORKLOADS = ("primary", "heldout20", "heldout32")


def projection(records):
    """Measure each change within its shuffled timing block."""
    keys = {(r["batch"], r["total_rows"]) for r in records}
    expected = set(itertools.product((16, 24, 32), (31, 32, 33, 40)))
    require(keys == expected and len(records) == len(keys), "Incomplete tile sweep")
    result = []
    for r in records:
        n = r["total_rows"]
        require(r["queries"] == 20 and r["prefix"] == (217 if n == 40 else 192), "Wrong tile input")
        gate = r["gate"]
        require(gate["committed_context_kv_exact"] and 0 <= gate["relative_l2"] <= .005, "Tile parity failed")
        times = r["timed_gpu_us"]
        for variant in ("current", "compact"):
            t = times[variant]
            require(len(t) == 11 and all(math.isfinite(v) and v > 0 for v in t), "Incomplete tile timings")
            require(median(t) == r["median_gpu_us"][variant], "Tile median mismatch")
            shape = r["resources"][variant]
            height = 32 if n <= 32 else 64
            require(shape["attention_tile_rows"] == height, "Attention height changed")
            require(shape["projection_tile_rows"] == (height if variant == "current" else 32), "Projection height")
            if r["batch"] == 24:
                counter = r["fused_kernel_ncu"][variant]
                require(counter["registers_per_thread"] == shape["registers_per_thread"], "Register count")
        result.append(dict(**r, **summarize(times)))
    return sorted(result, key=lambda r: (r["batch"], r["total_rows"]))


def reconstruct(lines, operations):
    """Apply replacements at zero-based source line offsets, without executing the program."""
    pos, text = 0, []
    for start, stop, replacement in operations:
        require(pos <= start <= stop <= len(lines), "Overlapping or out-of-range replacement")
        text.extend(lines[pos:start])
        text.append(replacement)
        pos = stop
    return "".join(text + lines[pos:])


def verify_edits(changes, candidates):
    source = files("mind_the_cache.search").joinpath("frozen", "whole-seed-43.txt").read_bytes()
    parent = hashlib.sha256(source).hexdigest()
    lines = source.decode("utf8").splitlines(keepends=True)
    for digest, edits in changes.items():
        code = reconstruct(lines, edits)
        require(hashlib.sha256(code.encode("utf8")).hexdigest() == digest, "Source reconstruction failed")
    actual = {r["source"] for r in candidates if r["source"]}
    require(actual == set(changes) | {parent}, "Unaccounted program version")
    return parent


def confirmation(records):
    """Treat repeated uses of the same frozen program as a single timing."""
    by_key, measured = {}, {}
    for r in records:
        i, workload, arm = int(r["replicate"]), r["workload"], r["arm"]
        key = i, workload, arm
        require(key not in by_key and r["status"] == "passed", "Duplicate or failed confirmation")
        samples = tuple(float(r[f"request_{j}_ms"]) for j in (1, 2, 3))
        require(all(math.isfinite(t) and t > 0 for t in samples), "Invalid request time")
        require(math.isclose(median(samples), float(r["ms"])), "Confirmation median")
        ref = i, workload, r["measured_as"]
        require(measured.setdefault(ref, samples) == samples, "Shared timing mismatch")
        by_key[key] = float(r["ms"])
    require(set(by_key) == set(itertools.product(range(5), WORKLOADS, STRATEGIES)), "Missing confirmations")
    for r in records:
        i, w = int(r["replicate"]), r["workload"]
        require(by_key[i, w, "start"] == float(r["frozen_start_ms"]), "Mismatched starting program")
        if r["deployed_route"]:
            require(r["deployed_status"] == "passed", "Route failed")
            if w != "primary":
                require(r["deployed_route"] == "start", "Unexpected batch-four route")
            require(float(r["deployed_ms"]) == by_key[i, w, r["deployed_route"]], "Routed time")
    require(len(measured) == 96 and set(measured) <= set(by_key), "Incorrect measurement count")
    return by_key


def refinement(table, document):
    events = document("candidates")
    parent = verify_edits(document("source_changes"), events)
    selected = table("refinement_runs")
    confirm = confirmation(table("confirmation"))
    index = {(r["arm"], int(r["replicate"])): r for r in selected}
    require(len(selected) == len(index) == 35, "Expected five runs per main strategy")
    graph, winners, selection = Counter(), [], []
    for arm, name in STRATEGIES.items():
        values, gains = [], []
        for i in range(5):
            start = confirm[i, "primary", "start"]
            gains.append(start - confirm[i, "primary", arm])
            if arm == "start":
                continue
            run = index[arm, i]
            trials = [e for e in events if (e["arm"], e["repeat"]) == (arm, i)]
            valid = [e for e in trials if e["status"] == "passed" and e["in_budget"]]
            require(valid and float(run["gpu_s"]) <= 180, "No eligible selection")
            if arm == "handwritten":
                value = median(e["ms"] for e in valid)
            else:
                (best,) = [e for e in valid if e["trial"] == run["winner"]]
                value = min(e["ms"] for e in valid)
                require(best["ms"] == value, "Selected program is not the fastest eligible choice")
                graph["start" if best["trial"] == "start" else best["graph"]] += 1
                winners.append(best)
            require(math.isclose(value, float(run["search_correct_ms"])), "Selection time")
            values.append(value)
        medians = [median(confirm[i, w, arm] for i in range(5)) for w in WORKLOADS]
        selection.append(dict(method=name, selection_ms=median(values) if values else None,
                              fresh_ms=medians[0], paired_gain_ms=median(gains),
                              batch4_20_ms=medians[1], batch4_32_ms=medians[2]))
    rounds, counts = {}, {}
    for mode in MODES:
        rounds[mode] = {}
        for model in MODELS:
            runs = []
            for i in range(5):
                trials = [r for r in events if r["arm"] == model + "_" + mode and r["repeat"] == i]
                require(trials[0]["source"] == parent, "Different initial program")
                calls = [[r["status"] == "passed" for r in trials if r["trial"].startswith(f"candidate-{j}-")]
                         for j in range(3)]
                require([len(c) for c in calls] in ([2, 2, 2], [0, 2, 2]), "Missing proposals")
                runs.append(calls)
            rounds[mode][model] = runs
        pooled = [[v for runs in rounds[mode].values() for calls in runs for v in calls[j]] for j in range(3)]
        counts[mode] = [[sum(p), len(p)] for p in (*pooled, pooled[1] + pooled[2])]
    cost = {key: math.fsum(float(r[key]) for r in selected)
            for key in ("gpu_s", "search_wall_s", "api_completed", "input_tokens", "output_tokens")}
    matched = {}
    for model in MODELS:
        pairs = [r for r in table("matched_timing") if r["model"] == model and r["valid_trials"] == "3"]
        require(len(pairs) == 5 and all(r["paired_at_k"] == "True" for r in pairs), "Missing timing controls")
        matched[model] = dict(delta_ms=median(float(p["full_feedback_ms"]) - float(p["correctness_only_ms"])
                                              for p in pairs),
                              delta_pp=median(float(p["full_minus_correctness_normalized_pp"]) for p in pairs))
    return dict(rows=selection, winners=winners, counts=counts, rounds=rounds, totals=cost, chosen=dict(graph),
                timing_controls=matched, parent=parent)


def contrast(x, y):
    """Compare medians. Resample intact blocks, preserving their shared input."""
    x, y = np.array(x), np.array(y)
    n = len(x)
    require(n in (6, 7, 30) and len(y) == n, "Wrong timing block count")
    if n == 30:
        ix = np.random.default_rng(0).integers(n, size=(50000, n))
    else:
        ix = np.indices((n,) * n, dtype=np.int8).reshape(n, -1).T
    samples = 100 * (np.median(y[ix], axis=1) / np.median(x[ix], axis=1) - 1)
    a, b = float(np.median(x)), float(np.median(y))
    return dict(before=a, after=b, delta=100 * (b / a - 1), interval=np.quantile(samples, [.025, .975]).tolist(),
                faster=int((x > y).sum()), blocks=n)


def latency(table):
    def pair(records, col, field, left, right):
        def arm(name):
            subset = sorted((r for r in records if r[col] == name), key=lambda r: int(r["block"]))
            require(len({r["block"] for r in subset}) == len(subset), "Duplicate block")
            return [int(r["block"]) for r in subset], [float(r[field]) for r in subset]
        ids, x = arm(left)
        other, y = arm(right)
        require(ids == other, "Unmatched blocks")
        return contrast(x, y)

    comparisons = {}
    cache = rows("cache_requests.csv")
    for name, run, base in [("Range write", "source20", "HH-indexed"), ("Cache redesign", "source20", "released"),
                            ("Redesign, 32 steps", "confirm32", "released")]:
        comparisons[name] = pair([r for r in cache if r["run"] == run], "cell", "request_ms", base, "HH-masked")
    requests = table("requests")
    for mode, name in [("prepared", "Preparation"), ("compile", "Compilation"), ("step_graph", "Step replay")]:
        def times(label):
            return [median(float(r["wall_ms"]) for r in requests if int(r["campaign"]) == i and r["mode"] == label)
                    for i in range(6)]
        comparisons[name] = contrast(times("ordinary_normal"), times(mode))
    sweep = [r for r in table("step_blocks") if r["cfg"] == "4.8" and r["steps"] == "20"]
    comparisons["Redesign, step study"] = pair(sweep, "arm", "ms", "released", "HH-masked")
    readers = [r for r in rows("reader_sweep.csv") if r["batch"] == "1"]
    comparisons["Fusion"] = pair(readers, "implementation", "ms_per_image", "contiguous", "fused_query")
    return comparisons


def payback(data):
    """Recover Table 4. Each cost and saving refers to the same starting policy."""
    result = []

    def record(method, baseline, cost_s, saving_ms, requests, approximate=False):
        result.append(dict(method=method, baseline=baseline, cost_s=cost_s, saving_ms=saving_ms,
                           requests=requests, approximate=approximate))

    execution = data["execution"]
    for mode, name in (("step_graph", "H20 step replay"), ("compile", "H20 compilation")):
        comparison = execution["contrasts"]["ordinary_normal/" + mode]
        record(name, "Eager PyTorch", execution["modes"][mode]["setup_s"],
               comparison["saving_ms"], comparison["break_even"])

    runs = rows("search_runs.csv")
    saving = data["search"]["enumeration_ms"] - data["search"]["final_ms"]
    for column, label in (("spent_gpu_s", "GPU time"), ("search_wall_s", "elapsed time")):
        def cost(policy):
            return median(float(r[column]) for r in runs if r["policy"] == policy)

        extra = cost("whole") - cost("manual")
        record("H20 search, " + label, "Eight choices", extra, saving, math.ceil(1000 * extra / saving))

    tuning = data["a100"]
    for baseline in ("H20 rule", "PyTorch"):
        record("A100 reader selection", baseline, tuning["tuning_seconds"], tuning["savings_ms"][baseline],
               tuning["approximate_requests"][baseline], approximate=True)
    return result


def highlights(data):
    """Return the nine contrasts from Table 1, each with its own control and units."""
    result = []
    for name in ("Range write", "Cache redesign", "Step replay"):
        r = data["latency"][name]
        lo, hi = r["interval"]
        result.append((name, "ms", r["before"], r["after"], f"{r['delta']:+.1f}%", f"[{lo:.1f}, {hi:.1f}]"))
    quality = load_json("environments.json")["quality"]
    require(quality["all_feature_rows_identical"], "Feature mismatch")
    result.append(("Combined write", "FID", quality["fid"]["baseline"], quality["fid"]["contiguous"],
                   "0", "Identical features"))
    study = data["schedules"]["reuse"]
    lo, hi = study["fid_ci"]
    result.append(("Large groups first", "FID", *(a["fid"] for a in study["arms"]),
                   f"{study['delta_fid']:+.3f}", f"[{lo:.3f}, {hi:.3f}]"))
    for batch in ("16", "24"):
        entry = data["randar"][batch]
        a, b = entry["ms"]["released"], entry["ms"]["fused"]
        result.append((f"RandAR fusion, batch {batch}", "ms/image", a, b, f"{100*(b/a-1):+.1f}%",
                       f"{entry['fused_wins']}/72"))
    for steps in (20, 32):
        runs = [r for r in rows("search_heldout.csv") if r["workload"] == f"heldout{steps}"]
        def values(policy):
            return {r["replicate"]: float(r["ms_per_image"]) for r in runs if r["policy"] == policy}
        a, b = values("manual"), values("whole")
        require(a.keys() == b.keys() and len(a) == 3, "Unpaired search results")
        x, y = median(a.values()), median(b.values())
        wins = sum(b[i] < a[i] for i in a)
        result.append((f"LPD search, {steps} steps", "ms/image", x, y, f"{100*(y/x-1):+.1f}%", f"{wins}/3"))
    return result
