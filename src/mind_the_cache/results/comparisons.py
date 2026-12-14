"""Paired cache tests and independent checks of the frozen schedule search."""

from itertools import combinations, product
from math import comb, isclose
from pathlib import Path
import re

import numpy as np

from mind_the_cache.benchmarks.extended import schedule_utils as schedules
from mind_the_cache.results.data import rows
from mind_the_cache.results.integrity import require

METHODS = {
    "baseline": "Baseline",
    "ranged_writes": "Range writes",
    "hh_layout": "Matched layout",
    "hn_layout": "Layout conversion",
    "final_query_only": "Last layer",
    "split_unified_fixed": "Split attention",
    "direct_reader": "Direct reader",
    "fused_reader": "Fused reader",
    "ml_patch": "Program search",
}


def sampling_times(study):
    """Compare mean sampling times within each batch size. The timer ends before decoding."""
    arms = study["latency"]
    require(arms.keys() == METHODS.keys(), "Expected the nine sampling implementations")
    result = []
    for key, label in METHODS.items():
        for batch in ("1", "64"):
            run = arms[key][batch]
            ms = run["mean_ms"]
            require(0 < ms < np.inf, f"Invalid time for {key}, batch {batch}")
            speedup = arms["baseline"][batch]["mean_ms"] / ms
            require(isclose(speedup, run["speedup_mean"]), f"Wrong reference for {key}, batch {batch}")
            require(isclose(run["imgs_per_sec"], 1000 * int(batch) / ms), "Throughput must count the whole batch")
            result.append(dict(method=label, batch=int(batch), mean_ms=ms, speedup=speedup,
                               grids_per_second=run["imgs_per_sec"]))
    return result


def writer_comparisons(records):
    readers = {"Masked attention", "Unified, fixed tiles", "Unified, tuned tiles", "Two-kernel split"}
    cells = set(product(readers, [(1, 20), (16, 20), (16, 32)]))
    result = []
    for row in records:
        key = row["reader"], (int(row["batch"]), int(row["steps"]))
        require(key in cells, f"Unexpected or repeated writer comparison {key}")
        cells.remove(key)
        index, span, direct = (float(row[k]) for k in ("indexed_ms", "range_ms", "direct_query_ms"))
        require(all(0 < t < np.inf for t in (index, span, direct)), "Invalid time per decoded image")
        result.append(dict(reader=key[0], batch=key[1][0], steps=key[1][1], indexed_ms=index,
                           range_ms=span, direct_query_ms=direct, saving_pct=100 * (1 - span / index)))
    require(not cells, "Incomplete reader and writer matrix")
    return result


def median_interval(values):
    """Exact percentile bootstrap for a median over an odd number of paired rounds.

    For n ordered samples, the resampled median falls among the first k when a
    majority of n draws come from those k. Invert this binomial CDF at both tails.
    """
    x = sorted(float(v) for v in values)
    n = len(x)
    require(n % 2 == 1, "An odd number of rounds is required")
    cdf = [sum(comb(n, j) * k**j * (n - k)**(n - j) for j in range(n // 2 + 1, n + 1)) / n**n
           for k in range(1, n + 1)]
    return [x[int(np.searchsorted(cdf, q))] for q in (0.025, 0.975)]


def layout_cost():
    """Estimate the extra time to read and write in different orders within a timing round."""
    result = {}
    for name, steps in (("source20", 20), ("confirm32", 32)):
        arms = ["HH-masked", "HN-masked", "NH-masked", "NN-masked"]
        times = np.full((4, 7), np.nan)
        for row in rows("cache_requests.csv"):
            if row["run"] != name or row["cell"] not in arms:
                continue
            i, j = arms.index(row["cell"]), int(row["block"]) - 1
            require(0 <= j < 7 and np.isnan(times[i, j]) and int(row["steps"]) == steps, "Invalid layout round")
            times[i, j] = float(row["request_ms"])
        require(np.all(np.isfinite(times) & (times > 0)), "Incomplete layout round")
        hh, hn, nh, nn = times
        penalty = (hn + nh - hh - nn) / 2
        result[name] = dict(steps=steps, blocks=len(hh), penalty_ms=float(np.median(penalty)),
                            interval=median_interval(penalty), wins=int(sum(penalty > 0)),
                            token_minus_head_ms=float(np.median(nn - hh)), order_interval=median_interval(nn - hh))
    return result


def check_chunks(protocol, digests):
    """Match saved array hashes only within a schedule and image range."""
    stop, size = protocol["images"], protocol["chunk"]
    expected = set(product(protocol["steps"], range(0, stop, size)))
    for r in digests:
        key = int(r["steps"]), int(r["first_image"])
        require(key in expected, f"Duplicate or invalid image chunk {key}")
        expected.remove(key)
        for kind in ("tokens", "features"):
            digest = r[kind + "_released"]
            require(re.fullmatch("[a-f0-9]{64}", digest) and digest == r[kind + "_cache"],
                    f"Mismatch in {kind} at {key}")
    require(not expected, "Missing image chunks")
    return stop * len(protocol["steps"])


def step_evidence(study, times, digests):
    """Recompute all 28 differences. FID intervals come from the supplied paired analysis."""
    p = study["protocol"]
    n = study["blocks"]
    require(p["blocks"] == n == 30 and p["steps"] == [16, 20, 24, 32] and p["cfg"] == 4.8, "Wrong protocol")
    require(p["images"] == study["images"] == 50000 and p["chunk"] == 100, "Wrong evaluation size")
    verified = check_chunks(p, digests)
    draws = np.random.default_rng(study["seed"] + 1).integers(n, size=(study["resamples"], n))
    quality = {arm["steps"]: arm for arm in study["quality"]}
    require(set(quality) == set(p["steps"]) and len(study["quality"]) == 4, "Incomplete quality study")
    points = {}
    for steps in p["steps"]:
        q = quality[steps]
        require(q["complete"] and q["images"] == p["images"] and q["cfg"] == p["cfg"], "Incomplete FID result")
        require(q["arm_agreement"]["identical_tokens"] == 1 and len(set(q["fid"].values())) == 1,
                f"Within-schedule disagreement at {steps} steps")
        for arm in p["arms"]:
            records = [r for r in times if float(r["cfg"]) == p["cfg"] and int(r["steps"]) == steps and r["arm"] == arm]
            records.sort(key=lambda r: int(r["block"]))
            require([int(r["block"]) for r in records] == list(range(n)), "Missing paired timing blocks")
            x = np.array([float(r["ms"]) for r in records])
            points[f"{steps}:{p['cfg_tag']}:{arm}"] = (np.median(x), np.median(x[draws], axis=1), q["fid"][arm])

    expected = set(combinations(points, 2))
    comparisons = []
    for row in study["contrasts"]:
        a, b = row["reference"], row["alternative"]
        require((a, b) in expected, f"Unexpected or repeated comparison {a} to {b}")
        expected.remove((a, b))
        (x, bx, fx), (y, by, fy) = points[a], points[b]
        lo, hi = np.percentile(by - bx, [2.5, 97.5])
        require(np.allclose([y - x, lo, hi], [row["delta_ms"], *row["delta_ms_ci"]], atol=1e-8, rtol=0),
                f"Timing contrast changed for {a} to {b}")
        require(isclose(fy - fx, row["delta_fid"], abs_tol=1e-10), f"FID contrast changed for {a} to {b}")
        low, high = row["delta_fid_ci"]
        require(np.isfinite([low, high]).all() and low <= high, "Invalid paired FID interval")
        comparisons.append(dict(reference=a, alternative=b, delta_ms=float(y - x), ms_low=float(lo), ms_high=float(hi),
                                delta_fid=fy - fx, reported_fid_low=low, reported_fid_high=high))
    require(not expected, "Missing step comparisons")
    selected = []
    for before, after in ((16, 20), (20, 24), (20, 32)):
        a, b = f"{before}:cfg4.8:released", f"{after}:cfg4.8:HH-masked"
        r = next(item for item in comparisons if (item["reference"], item["alternative"]) == (a, b))
        selected.append(dict(before=before, after=after, delta_fid=r["delta_fid"],
                             delta_fid_ci=[r["reported_fid_low"], r["reported_fid_high"]]))
    return dict(verified_pairs=verified, step_pairs=comparisons, step_contrasts=selected)


def schedule_search(study):
    """Rebuild the shortlist and choose schedules before reading confirmation measurements."""
    original = schedules.load_groups(Path(__file__).resolve().parents[1], 512, 48)
    pool = schedules.pool(original, schedules.tail32(original), seed=41)
    require(pool == study["candidate_pool"], "Candidate set changed")
    estimates = study["estimates_ms_request"]
    tile = min(study["valid_tiles"], key=lambda t: estimates[str(t)]["tail32"])
    require(tile == study["tile"], "Context tile changed")
    predicted = estimates[str(tile)]
    policies = schedules.choose_screen(pool, predicted, 30041, study["budgets"])
    require(policies == study["policies"], "Shortlist changed")
    screen = study["screen"]["points"]
    require(set(screen) == set(policies["all"]) and not study["screen"]["failures"], "Incomplete schedule screen")
    ranks = []
    for a, b in combinations(screen, 2):
        correct = (predicted[a] - predicted[b]) * (screen[a]["ms_image"] - screen[b]["ms_image"]) > 0
        ranks.append((len(pool[a]) != len(pool[b]), correct))
    choice = schedules.selection(screen, policies, study["budgets"])
    require(choice["decisions"] == study["decisions"], "Decision changed before confirmation")
    held = {r["name"]: r for r in study["confirmation"]}
    require(set(held) == set(choice["selected"]) and len(held) == len(study["confirmation"]), "Wrong held-out set")
    for name, row in held.items():
        require(row["groups"] == pool[name] and row["images"] == 50000, "Invalid confirmation run")
    records = []
    require(len(study["deadlines"]) == len(choice["decisions"]), "Missing decisions")
    for d, recorded in zip(choice["decisions"], study["deadlines"], strict=True):
        r = held.get(d["selected"], {})
        met = r["ms_image"] <= d["budget_ms_image"] if r else None
        require(recorded == dict(policy=d["policy"], ratio=d["ratio"], selected=d["selected"], confirm_budget_met=met),
                "Confirmation does not match the frozen budget")
        records.append(dict(**d, steps=len(r["groups"]) if r else None, confirm_ms=r.get("ms_image"),
                            confirm_fid=r.get("fid"), met=met))
    return dict(decisions=records, pairs=len(ranks), correct=sum(c for _, c in ranks),
                different_steps=sum(d for d, _ in ranks), correct_different_steps=sum(d and c for d, c in ranks),
                selection_s=study["search_cost"]["search_invocation_wall_s_before_confirmation"],
                total_s=study["wall_s"])


def sampler_table(data):
    """Format one row per implementation, with separate references for each batch."""
    lines = [
        "## Nine implementations under the same timer",
        "",
        "Mean sampling time for the entire batch on one H20, in milliseconds. Each method uses "
        "32 steps at guidance 5.4. The timer stops before spatial reordering and pixel decoding. "
        "Speedup divides the baseline mean by the method mean for the same batch size.",
        "",
        "| Method | 1 image (ms) | Speedup | 64 images (ms) | Speedup |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name in METHODS.values():
        a, b = [r for r in data["sampling"] if r["method"] == name]
        lines.append(f"| {name} | {a['mean_ms']:.2f} | {a['speedup']:.2f}× | "
                     f"{b['mean_ms']:.2f} | {b['speedup']:.2f}× |")
    lines += ["", "### Reader and writer layout", "",
              "Within each round, subtract the mean of the two matching layouts from the mean of "
              "the two mismatched layouts. Positive values favor sharing the same order.", "",
              "| Steps | No conversion faster | Median saving, ms [95% interval] | Token minus head, ms [95% interval] |",
              "| ---: | ---: | ---: | ---: |"]
    for r in data["layout_cost"].values():
        lo, hi = r["interval"]
        a, b = r["order_interval"]
        lines.append(f"| {r['steps']} | {r['wins']}/{r['blocks']} | {r['penalty_ms']:.2f} [{lo:.2f}, {hi:.2f}] "
                     f"| {r['token_minus_head_ms']:+.2f} [{a:.2f}, {b:.2f}] |")
    writers = data["writers"]
    saved = [r["saving_pct"] for r in writers]
    lines += ["", f"With the reader fixed, range writes beat indexing in {sum(s > 0 for s in saved)} of "
              f"{len(saved)} comparisons. Savings range from {min(saved):.1f}% to {max(saved):.1f}% "
              "(see `writers.csv`).", ""]
    return lines


def quality_tables(data):
    lines = [
        "",
        f"The saved token and feature hashes match across {data['verified_pairs']:,} pairs at fixed schedules. "
        "The comparisons below vary the schedule. Negative differences favor our cache with the longer schedule. "
        "The timing intervals are recomputed. The paired FID intervals come from the 50,000-image analysis.",
        "",
        "| Released steps → our steps | Change in ms [95% interval] | Change in FID [95% interval] |",
        "| :--- | ---: | ---: |",
    ]
    for pair in data["step_contrasts"]:
        a, b = pair["before"], pair["after"]
        r = next(row for row in data["step_pairs"] if row["reference"] == f"{a}:cfg4.8:released"
                 and row["alternative"] == f"{b}:cfg4.8:HH-masked")
        lo, hi = pair["delta_fid_ci"]
        lines.append(f"| {a} → {b} | {r['delta_ms']:+.2f} [{r['ms_low']:.2f}, {r['ms_high']:.2f}] "
                     f"| {r['delta_fid']:+.4f} [{lo:.4f}, {hi:.4f}] |")
    search = data["schedule_search"]
    lines += ["", "### Choosing a schedule at 512 × 512", "",
              f"The timing model ranked {search['correct']} of {search['pairs']} screened pairs correctly. "
              "Each policy chose the best screening FID within its time limit. We froze each choice "
              "before estimating its FID on 50,000 fresh images. A dash means no candidate met the limit.",
              "", "| Budget (ms) | Policy | Choice | Steps | Fresh ms/image | Fresh FID | Within budget |",
              "| ---: | :--- | :--- | ---: | ---: | ---: | :--- |"]
    for r in search["decisions"]:
        start = f"| {r['budget_ms_image']:.2f} | {r['policy'].replace('_', ' ')}"
        if r["selected"] is None:
            lines.append(start + " | — | — | — | — | — |")
        else:
            lines.append(start + f" | {r['selected']} | {r['steps']} | {r['confirm_ms']:.2f} "
                         f"| {r['confirm_fid']:.4f} | {'Yes' if r['met'] else 'No'} |")
    return lines
