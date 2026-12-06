"""The pretrained cache study: a 20-step source schedule, a held-out 32-step target and matched pairs.

Stages run as separate processes so that a failed stage leaves its log and the rest of
the study can still be inspected. The published run used one NVIDIA H20.
"""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import random
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

from mind_the_cache import __version__
from mind_the_cache.assets import resolve

from mind_the_cache.search.rank import LAYOUTS
from mind_the_cache.records import read, write
from mind_the_cache.search.score import score
from mind_the_cache.cache.schedule import matched_schedules, schedule_summary, steps

CONTROL = ("HH-masked", "NN-masked", "HH-unified-fixed", "NN-unified-fixed")
COMMON = ("released", *LAYOUTS)


def paired_orders(count, seed):
    if count < 2 or count % 2:
        raise ValueError("Use an even number of schedule pairs (at least two)")
    order = [("small_first", "large_first"), ("large_first", "small_first")] * (count // 2)
    random.Random(seed).shuffle(order)
    return order


def estimate(groups):
    stages = steps(groups)
    result = schedule_summary(groups)
    result.update(allowed_pairs=sum(s.added * s.live + s.queries * s.end for s in stages),
                  dense_entries=sum((s.added + s.queries) * s.end for s in stages))
    return result


def by_block(run, cells, blocks):
    """Require an explicit pass and exactly one finite latency per cell and block."""
    if not run.get("complete"):
        return None
    values = {i: {} for i in range(blocks)}
    for cell in cells:
        if cell in run["failures"] or not run["parity"].get(cell, {}).get("passed"):
            return None
    for row in run["timings"]:
        cell = row["cell"]
        if cell not in cells:
            continue
        b, t = row["block"], row["full_wall_ms"]
        if b not in values or cell in values[b] or not math.isfinite(t) or t <= 0:
            return None
        values[b][cell] = t
    if any(set(row) != set(cells) for row in values.values()):
        return None
    return values


def contrasts(values):
    hh, hn = values["HH-masked"], values["HN-masked"]
    nh, nn = values["NH-masked"], values["NN-masked"]
    return dict(native_saving_ms=hh - nn, interaction_ms=hn + nh - hh - nn)


def matched_result(pairs):
    diffs = []
    missing = []
    for i, pair in enumerate(pairs):
        rows = [by_block(pair.get(name, {}), LAYOUTS, 1) for name in ("small_first", "large_first")]
        if any(row is None for row in rows):
            missing.append(i)
            continue
        small, large = [contrasts(row[0]) for row in rows]
        diffs.append(dict(pair=i, small_first=small, large_first=large,
                          change_in_native_saving_ms=large["native_saving_ms"] - small["native_saving_ms"]))
    return dict(pairs=diffs, incomplete_pairs=missing,
                median_change_in_native_saving_ms=(
                    statistics.median(p["change_in_native_saving_ms"] for p in diffs)
                    if diffs and not missing else None))


def run_cost(run, cells):
    return sum(run["parity_wall_s"][c] + run["failed_trial_wall_s"].get(c, 0)
               + sum(row["trial_wall_s"] for row in run["timings"] if row["cell"] == c)
               for c in cells)


def make_policies(source, ranking, blocks, seed, calibration_s):
    order = list(LAYOUTS)
    shuffled = order.copy()
    random.Random(seed).shuffle(shuffled)
    policies = {"enumerate": (order, 0), "random": (shuffled, 0)}
    measured = by_block(source, COMMON, blocks)
    if measured:
        ranked = sorted(order, key=lambda c: statistics.median(row[c] for row in measured.values()))
        policies["carry_existing_source"] = (ranked, 0)
        policies["carry_new_source"] = (ranked, run_cost(source, COMMON))
    if ranking:
        for kind in ("joint", "no_reuse", "additive"):
            policies[kind] = (ranking["order"][kind], calibration_s)
    return {name: dict(order=cells, diagnostic_s=cost) for name, (cells, cost) in policies.items()}


def target_scores(policies, target, confirm, budgets, blocks):
    required = set(COMMON)
    if not target.get("complete") or not required <= set(target.get("parity_wall_s", {})):
        return {}
    independent = {}
    for c in COMMON:
        m = by_block(confirm, [c], blocks)
        if m:
            independent[c] = statistics.median(row[c] for row in m.values())
    reports = {}
    for budget in budgets:
        reports[str(budget)] = {}
        for name, policy in policies.items():
            trial = score(policy["order"], target, budget, policy["diagnostic_s"])
            trial["confirmation_ms"] = independent.get(trial["best_cell"])
            reports[str(budget)][name] = trial
    return reports


def generate_args(opt, steps_count, order, seed, cells, blocks):
    # Both schedules use guidance 4.8 here so that the 32-step target differs only in its schedule.
    args = ["--resolution", 256, "--steps", steps_count, "--cfg", 4.8, "--batch", opt.batch,
            "--seed", seed, "--blocks", blocks, "--warmups", opt.warmups, "--group-order", order,
            "--cells", *cells]
    return args + (["--assets", opt.assets] if opt.assets else [])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="asset manifest (default: the one written by 'prepare')")
    parser.add_argument("--batch", type=int, default=1, help="output images per request")
    parser.add_argument("--blocks", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--matched-pairs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--budgets", nargs="+", type=float, default=[15, 60, 180, 600],
                        help="retrospective target-search budgets in seconds")
    parser.add_argument("--out", type=Path, help="a new results directory")
    parser.add_argument("--plan", action="store_true", help="show the protocol without downloads or GPU work")
    parser.add_argument("--allow-other-gpu", action="store_true",
                        help="run on a GPU other than the H20 used for the published study")
    opt = parser.parse_args(argv)
    if min(opt.batch, opt.blocks, opt.warmups) < 1 or opt.matched_pairs < 2 or opt.matched_pairs % 2:
        parser.error("Use a positive batch, blocks and warmups, and a positive even number of schedule pairs")
    if any(not math.isfinite(b) or b <= 0 for b in opt.budgets):
        parser.error("Budgets must be positive finite seconds")
    return opt


def main(argv=None):
    opt = parse_args(argv)
    pairs = paired_orders(opt.matched_pairs, opt.seed)
    schedules = {k: estimate(v) for k, v in matched_schedules().items()}
    plan = dict(model="LPD-L-256", precision="BF16 autocast", cfg=4.8, output_batch=opt.batch,
                seed=opt.seed, blocks=opt.blocks, warmups=opt.warmups, budgets_s=opt.budgets,
                stages=["20-step probes", "20-step layouts and indexed-write control", "freeze 32-step proposals",
                        "32-step trials", "32-step independent confirmation", "paired 20-step group orders",
                        "fixed-tile key-split reader with both layouts"],
                candidates=list(LAYOUTS), matched_order=pairs, matched_schedule_counts=schedules)
    if opt.plan:
        import json
        print(json.dumps(plan, indent=2))
        return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        sys.exit("This study requires a CUDA allocation with BF16 support. Use --plan to inspect the protocol.")
    gpu = torch.cuda.get_device_name()
    if not re.search(r"\bH20\b", gpu, re.IGNORECASE) and not opt.allow_other_gpu:
        sys.exit(f"The published study used an NVIDIA H20; the selected device is {gpu}. "
                 "Pass --allow-other-gpu to run it anyway.")
    if opt.out:
        out = opt.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        parent = Path.cwd() / "runs" / "cache-study"
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = Path(tempfile.mkdtemp(prefix=f"{stamp}-b{opt.batch}-", dir=parent))
    print(f"Results: {out}", flush=True)
    plan.update(gpu=gpu, torch=str(torch.__version__), cuda=torch.version.cuda, package_version=__version__)
    write(out / "protocol.json", plan, exclusive=True)
    resolve(opt.assets, check=True)
    journal = {}

    def stage(label, command_name, args):
        path = out / (label + ".json")
        command = list(map(str, [sys.executable, "-m", "mind_the_cache", command_name, *args, "--out", path]))
        print(f"[{label}] {shlex.join(command)}", flush=True)
        start = time.perf_counter()
        with (out / (label + ".log")).open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        journal[label] = dict(exit_code=result.returncode, wall_s=time.perf_counter() - start)
        write(out / "stages.json", journal)
        if result.returncode:
            print(f"[{label}] exit {result.returncode}; see {label}.log", file=sys.stderr, flush=True)
        return read(path) if path.is_file() and result.returncode == 0 else {}

    def generation(label, n, order, seed, cells, blocks):
        return stage(label, "request", generate_args(opt, n, order, seed, cells, blocks))

    probes = stage("probe20", "probe", ["--steps", 20, "--batch", opt.batch, "--anchors", 4,
                                           "--family", "masked-layouts", "--seed", opt.seed])
    source = generation("source20", 20, "released", opt.seed, (*LAYOUTS, "HH-indexed"), opt.blocks)
    if not source.get("parity", {}).get("released", {}).get("passed"):
        sys.exit(f"The source baseline failed. See {out}/source20.log before spending more GPU time.")
    ranking = {}
    if probes.get("complete"):
        ranking = stage("rank32", "rank", [out / "probe20.json", "--steps", 32, "--family",
                                              "masked-layouts", "--seed", opt.seed])
    calibration_s = journal["probe20"]["wall_s"] + journal.get("rank32", {}).get("wall_s", 0)
    policies = make_policies(source, ranking, opt.blocks, opt.seed, calibration_s)
    write(out / "frozen_orders.json", policies, exclusive=True)
    target = generation("target32", 32, "released", opt.seed, LAYOUTS, opt.blocks)
    confirm = generation("confirm32", 32, "released", opt.seed + 1000, LAYOUTS, opt.blocks)
    scores = target_scores(policies, target, confirm, opt.budgets, opt.blocks)
    write(out / "search.json", scores)
    matched = []
    for i, pair in enumerate(pairs):
        records = {}
        for order in pair:
            records[order] = generation(f"pair{i:02d}-{order}", 20, order, opt.seed + i + 1, LAYOUTS, 1)
        matched.append(records)
        write(out / "matched.json", matched_result(matched))
    fixed = generation("fixed_reader20", 20, "released", opt.seed, CONTROL, opt.blocks)
    runs = dict(source20=source, target32=target, confirm32=confirm, fixed_reader20=fixed)
    summary = {}
    for name, data in runs.items():
        rows = by_block(data, LAYOUTS, opt.blocks)
        summary[name] = dict(median_full_ms=data.get("median_full_ms", {}), failures=data.get("failures", {}),
                             failed_parity=[k for k, v in data.get("parity", {}).items() if not v.get("passed")],
                             complete=data.get("complete", False))
        if rows:
            summary[name]["paired_layout_contrasts_ms"] = [contrasts(row) for row in rows.values()]
    kernel_blocks = by_block(fixed, CONTROL, opt.blocks)
    if kernel_blocks:
        summary["fixed_reader20"]["masked_minus_fixed_ms_by_block"] = [
            {layout: row[layout + "-masked"] - row[layout + "-unified-fixed"] for layout in ("HH", "NN")}
            for row in kernel_blocks.values()
        ]
    summary["matched"] = matched_result(matched)
    summary["policies_evaluated"] = list(policies)
    summary["independent_confirmation"] = "confirm32; new timing blocks and sampling seed, same spatial orders and labels"
    summary["failed_stages"] = [k for k, item in journal.items() if item["exit_code"]]
    write(out / "summary.json", summary)
    print(f"Return this entire directory, including the logs: {out}", flush=True)
    if summary["failed_stages"] or summary["matched"]["incomplete_pairs"] or not scores or not ranking:
        sys.exit(2)
