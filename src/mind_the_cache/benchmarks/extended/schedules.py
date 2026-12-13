#!/usr/bin/env python3
"""Compare fixed spatial orders under different prediction groups."""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from mind_the_cache.benchmarks.extended.schedule_eval import (
    GATE_BATCH,
    GATE_REPLICATES,
    Engine,
    Orders,
    arm,
    fid_features,
    timing,
)
from mind_the_cache.benchmarks.extended.schedule_stats import analyze, point_fid, protocol_match, timing_stats
from mind_the_cache.benchmarks.extended.schedule_utils import (
    bind,
    calibration_shapes,
    choose_screen,
    counts,
    digest,
    load_groups,
    load_orders,
    lpd_order,
    pool,
    predicted,
    read,
    tail32,
    verify_reuse,
    write,
)


def verify_upstream(repo, orig256, orig512):
    """Compare the efficient implementation to the actual checkout; fail closed."""
    p = repo / "benchmarks/extended/lpd_order.py"
    spec = importlib.util.spec_from_file_location("upstream_lpd_order", p)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    checks = []
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        for g, grid, rep, seeds in [
            ([1, 2, 3, 4, 6], 4, 1, [7, 13, 41]),
            (orig256, 16, 2, [7, 41]),
            (orig512, 32, 4, [41]),
        ]:
            for seed in seeds:
                random.seed(seed)
                np.random.seed(seed)
                ref = upstream.lpd_order_schedule(
                    group_sizes=g, grid_size=grid, proximity_threshold=1, repulsion_threshold=rep
                )
                got = lpd_order(g, grid, seed, rep)
                checks.append(dict(grid=grid, seed=seed, steps=len(g), equal=ref == got))
                if ref != got:
                    raise RuntimeError(f"Optimized LPD order generator differs from checkout: grid {grid}, seed {seed}")
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    return checks


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.set_defaults(repo=Path(__file__).resolve().parents[2])
    p.add_argument("--out", type=Path, required=True)
    for s in ("256", "512"):
        p.add_argument("--checkpoint-" + s, type=Path)
        p.add_argument("--orders-" + s, type=Path)
        p.add_argument("--stats-" + s, type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--gpu", default="H20")
    p.add_argument("--only", choices=["all", "reuse", "resolution512", "search"], default="all")
    p.add_argument("--batch", type=int, default=1, help="Use same output batch for timing, calibration and FID")
    p.add_argument("--images", type=int, default=50000)
    p.add_argument("--screen-images", type=int, default=1000)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--blocks", type=int, default=30)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pool-size", type=int, default=48)
    p.add_argument("--per-budget", type=int, default=2)
    p.add_argument("--budgets", type=float, nargs="+", default=[0.9, 1.0, 1.1])
    p.add_argument("--reader", choices=["query_buffer_triton", "fused_query"], default="query_buffer_triton")
    p.add_argument("--cal-reps", type=int, default=10)
    p.add_argument("--cal-warmups", type=int, default=3)
    p.add_argument("--stats-device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument(
        "--timing-only",
        action="store_true",
        help="Controls and search timing/calibration only; skip quality evaluation",
    )
    a = p.parse_args()
    a.repo = a.repo.resolve()
    a.out = a.out.resolve()
    if a.pilot_only:
        a.images = a.screen_images = max(2 * a.batch, math.ceil(32 / a.batch) * a.batch)
        a.chunk = max(a.batch, math.ceil(16 / a.batch) * a.batch)
        a.blocks = 2
        a.warmups = 1
        a.resamples = 4
        a.pool_size = 8
        a.per_budget = 1
        a.cal_reps = 2
        a.cal_warmups = 1
    if (
        min(
            a.batch,
            a.images,
            a.screen_images,
            a.chunk,
            a.blocks,
            a.warmups,
            a.resamples,
            a.workers,
            a.pool_size,
            a.per_budget,
            a.cal_reps,
            a.cal_warmups,
        )
        < 1
        or a.seed < 0
        or a.seed > 10**8
        or a.batch > 64
        or min(a.images, a.screen_images, a.blocks, a.resamples) < 2
        or a.pool_size < 8
    ):
        p.error("Invalid counts; batch 1..64, seed 0..1e8")
    if a.images % a.batch or a.screen_images % a.batch or a.chunk % a.batch:
        p.error("Images, screen images and chunk must be divisible by batch (e.g. batch 8, chunk 200)")
    if not a.pilot_only and not a.plan_only and a.images != 50000:
        p.error("Full runs use 50K; use --pilot-only for a small validation run")
    if not a.pilot_only and not a.plan_only and a.screen_images % 1000:
        p.error("Full search screening should cover all 1000 classes evenly")
    if not a.budgets or any(not math.isfinite(x) or x <= 0 for x in a.budgets) or len(set(a.budgets)) != len(a.budgets):
        p.error("Budgets must be distinct positive finite ratios")
    a.budgets = sorted(a.budgets)
    for res in (256, 512):
        k = f"stats_{res}"
        value = getattr(a, k)
        setattr(a, k, (value or a.repo / f"fid_stats/adm_in{res}_stats.npz").resolve())
    for k in ("checkpoint_256", "checkpoint_512", "orders_256", "orders_512", "tokenizer"):
        v = getattr(a, k)
        setattr(a, k, v.resolve() if v else None)
    return a


def check_assets(a):
    needed = ["tokenizer"]
    if a.only in ("all", "reuse"):
        needed += ["checkpoint_256", "orders_256", "stats_256"]
    if a.only in ("all", "resolution512", "search"):
        needed += ["checkpoint_512", "stats_512"]
    if a.only in ("all", "resolution512"):
        needed += ["orders_512"]
    for k in needed:
        if a.timing_only and k.startswith("stats_"):
            continue
        path = getattr(a, k)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"--{k.replace('_', '-')} must identify a real file")
        if k.startswith("stats_") and not a.timing_only:
            with np.load(path, allow_pickle=False) as z:
                if (
                    z["mu"].shape != (2048,)
                    or z["sigma"].shape != (2048, 2048)
                    or not np.isfinite(z["mu"]).all()
                    or not np.isfinite(z["sigma"]).all()
                ):
                    raise ValueError(f"Invalid FID stats: {path}")


def run_control(a, res, arms, root):
    start = time.perf_counter()
    fixed_path = getattr(a, f"orders_{res}")
    fixed_hash = digest(fixed_path)
    need = max(a.batch * a.blocks, a.batch, GATE_BATCH * GATE_REPLICATES, a.images if not a.timing_only else 0)
    fixed = load_orders(fixed_path, (res // 16) ** 2, need)
    e = Engine(a.repo, getattr(a, f"checkpoint_{res}"), a.tokenizer, res, 4.8 if res == 256 else 7.3, a.gpu)
    o = Orders(e, fixed, 1)
    seed = a.seed + (10000 if res == 256 else 20000)
    root = Path(root)
    try:
        if not a.timing_only:
            e.ensure_fe()
        r = timing(e, o, arms, "controlled", seed, a.batch, a.blocks, a.warmups, root, fixed_hash)
        names = [v["name"] for v in arms]
        if r.get("failures") or set(r.get("medians", {})) != set(names):
            raise RuntimeError(f"Controlled timing/gate failed: {r.get('failures')}")
        if a.timing_only:
            p, points, contrasts = timing_stats(root, names)
            write(root / "timing_analysis.json", dict(points=points, contrasts=contrasts))
            return {"status": "timing_only", "wall_s": time.perf_counter() - start}
        ref = getattr(a, f"stats_{res}")
        froot = root / "quality"
        for v in arms:
            fid_features(e, o, v, seed + 100, a.batch, a.images, a.chunk, froot, fixed_hash, ref)
    finally:
        o.close()
        del o, e
        gc.collect()
        __import__("torch").cuda.empty_cache()
    result = analyze(root, froot, names, ref, a.stats_device, a.resamples, a.seed + 123, a.pilot_only)
    return dict(
        status=result["status"],
        wall_s=time.perf_counter() - start,
        points=result["points"],
        contrasts=result["contrasts"],
    )


def selection(screen, policies, budgets):
    """Freeze absolute budgets from screen baseline, never select on held-out data."""
    base = screen.get("tail32")
    if base is None:
        raise ValueError("Search baseline must pass timing and FID")
    policy_names = {
        "cost_guided": list(dict.fromkeys(["tail32", *policies["cost_guided"]])),
        "random_control": list(dict.fromkeys(["tail32", *policies["random_control"]])),
        "uniform_control": ["tail32", *policies["uniform_control"]],
        "all_screened": policies["all"],
    }
    decisions = []
    for ratio in budgets:
        limit = base["ms_image"] * ratio
        for policy, names in policy_names.items():
            eligible = [screen[k] for k in names if k in screen and screen[k]["ms_image"] <= limit]
            chosen = min(eligible, key=lambda x: (x["fid"], x["ms_image"], x["name"])) if eligible else None
            decisions.append(
                dict(
                    policy=policy,
                    ratio=ratio,
                    budget_ms_image=limit,
                    selected=chosen["name"] if chosen else None,
                    screen_fid=chosen["fid"] if chosen else None,
                    screen_ms_image=chosen["ms_image"] if chosen else None,
                )
            )
    selected = list(dict.fromkeys(["tail32", *[d["selected"] for d in decisions if d["selected"] is not None]]))
    return dict(
        decisions=decisions,
        selected=selected,
        notes="Selection uses only screening data. Confirm candidates on fresh seeds/orders; a miss of the frozen budget is reported as a miss, not retuned.",
    )


def search_plot(root, screen, estimate, decisions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.7), layout="constrained")
    for name, r in screen.items():
        ax.scatter(r["ms_image"], r["fid"], color="C0")
        ax.annotate(name, (r["ms_image"], r["fid"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set(
        xlabel="Screen median latency (ms/image)",
        ylabel="Screen FID (not final 50K quality)",
        title="Candidate screening only",
    )
    ax.grid(alpha=0.2)
    ax.margins(0.15)
    fig.savefig(root / "screen_frontier.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    for name, r in screen.items():
        ax.scatter(estimate[name], r["ms_image"])
        ax.annotate(name, (estimate[name], r["ms_image"]), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set(
        xlabel="Predicted sum of synthetic block GPU spans (ms/request)",
        ylabel="Measured end-to-end wall time (ms/image)",
        title="Cost model calibration check (not equality)",
    )
    ax.grid(alpha=0.2)
    fig.savefig(root / "predicted_vs_measured.pdf")
    plt.close(fig)


def run_search(a, orig, modified, entries, root):
    root = Path(root)
    start = time.perf_counter()
    e = Engine(a.repo, a.checkpoint_512, a.tokenizer, 512, 7.3, a.gpu)
    o = Orders(e, None, a.workers)
    ref = a.stats_512
    seed = a.seed + 30000
    result = {"status": "running"}
    write(root / "status.json", result)
    try:
        if not a.timing_only:
            e.ensure_fe()
        shapes = calibration_shapes()
        if a.pilot_only:
            shapes = [(0, 1, 1), (256, 8, 8), (512, 8, 9), (768, 16, 16), (512, 16, 17), (960, 32, 32)]
        rows = e.calibration(shapes, a.reader, a.batch, a.cal_reps, a.cal_warmups, seed, root / "calibration")
        valid_tiles = [
            tile
            for tile in (16, 32, 64)
            if len([r for r in rows if r["tile"] == tile and r["status"] == "complete"]) == len(shapes)
        ]
        if not valid_tiles:
            raise RuntimeError("No context tile completed the calibration; see measurements.json")
        estimates = {
            str(tile): {k: predicted(g, rows, tile, len(e.model.blocks)) for k, g in entries.items()}
            for tile in valid_tiles
        }
        tile = min(valid_tiles, key=lambda t: estimates[str(t)]["tail32"])
        pred = estimates[str(tile)]
        policies = choose_screen(entries, pred, seed, a.budgets, a.per_budget)
        frozen = dict(
            tile=tile,
            reader=a.reader,
            valid_tiles=valid_tiles,
            estimates_ms_request=estimates,
            policies=policies,
            calibration_wall_s=sum(r["wall_s"] for r in rows),
            candidate_pool=entries,
            budgets=a.budgets,
            selection_rule="same global context tile selected by tail32 estimated latency; diverse low-cost shortlist and equal-size random control, plus uniform control",
        )
        bind(root / "frozen_search.json", frozen)
        screen_arms = [arm(k, entries[k], a.reader, tile, "lpd") for k in policies["all"]]
        sr = root / "screen"
        sseed = seed + 10000
        st = timing(e, o, screen_arms, "search_screen", sseed, a.batch, a.blocks, a.warmups, sr, None)
        passing = [
            v
            for v in screen_arms
            if v["name"] in st.get("medians", {})
            and v["name"] not in st.get("failures", {})
            and st.get("gates", {}).get(v["name"], {}).get("passed")
        ]
        if "tail32" not in [v["name"] for v in passing]:
            raise RuntimeError(
                "Search tail32 same-reader reference failed gate or timing; no search inference is allowed"
            )
        timing_stats(sr, [v["name"] for v in passing])
        result.update(
            tile=tile,
            reader=a.reader,
            screen_failures=st.get("failures", {}),
            screen_attempted=len(screen_arms),
            screen_timing_passed=len(passing),
            calibration_wall_s=frozen["calibration_wall_s"],
        )
        write(root / "status.json", result)
        if a.timing_only:
            result.update(status="timing_only", wall_s=time.perf_counter() - start)
            write(root / "status.json", result)
            return result
        screen = {}
        feature_failures = {}
        first_protocol = None
        froot = sr / "quality"
        for v in passing:
            k = v["name"]
            begin = time.perf_counter()
            try:
                path = fid_features(e, o, v, sseed + 200, a.batch, a.screen_images, a.chunk, froot, None, ref)
                p = read(path / "protocol.json")
                if first_protocol is None:
                    first_protocol = p
                else:
                    protocol_match(first_protocol, p, [key for key in first_protocol if key != "arm"])
                screen[k] = dict(
                    name=k,
                    ms_image=st["medians"][k],
                    fid=point_fid(path, ref, a.stats_device),
                    predicted_block_sum_ms_request=pred[k],
                    fid_wall_s=time.perf_counter() - begin,
                )
            except Exception as exc:
                feature_failures[k] = str(exc)
                print("screen FID failed", k, exc, flush=True)
            write(
                root / "screen_results.json",
                dict(points=screen, failures=feature_failures, images_per_arm=a.screen_images),
            )
        decisions = selection(screen, policies, a.budgets)
        bind(root / "frozen_selection.json", decisions)
        search_plot(root, screen, pred, decisions)
        write(
            root / "search_cost.json",
            dict(
                calibration_wall_s=frozen["calibration_wall_s"],
                screen_timing_wall_s=st.get("wall_s"),
                screen_order_preparation_s=st.get("order_preparation_s"),
                screen_quality_wall_s=sum(v["fid_wall_s"] for v in screen.values()),
                search_invocation_wall_s_before_confirmation=time.perf_counter() - start,
                notes="Calibration includes compilation and failures. Cached/resumed invocations are not full end-to-end cost; preserve original logs.",
            ),
        )
        # A distinct seed domain for all generation and order RNGs; no screening observations used for final quality.
        cseed = seed + 10000000
        confirm_arms = [arm(k, entries[k], a.reader, tile, "lpd") for k in decisions["selected"]]
        cr = root / "confirm"
        croot = cr / "quality"
        ct = timing(e, o, confirm_arms, "search_confirm", cseed, a.batch, a.blocks, a.warmups, cr, None)
        if ct.get("failures") or set(ct.get("medians", {})) != set(decisions["selected"]):
            raise RuntimeError(f"Held-out confirmation timing failed: {ct.get('failures')}")
        for v in confirm_arms:
            fid_features(e, o, v, cseed + 200, a.batch, a.images, a.chunk, croot, None, ref)
    finally:
        o.close()
        del o, e
        gc.collect()
        __import__("torch").cuda.empty_cache()
    final = analyze(cr, croot, decisions["selected"], ref, a.stats_device, a.resamples, a.seed + 123, a.pilot_only)
    by = {p["name"]: p for p in final["points"]}
    ctable = []
    for d in decisions["decisions"]:
        k = d["selected"]
        v = by.get(k)
        ctable.append(
            dict(
                **d,
                confirm_ms_image=v["ms_image"] if v else None,
                confirm_fid=v["fid"] if v else None,
                confirm_fid_ci=v["fid_ci"] if v else None,
                confirm_budget_met=(v["ms_image"] <= d["budget_ms_image"]) if v else None,
            )
        )
    write(root / "budget_confirmation.json", ctable)
    with (root / "budget_confirmation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ctable[0]))
        w.writeheader()
        w.writerows(ctable)
    # An honest partial result: all failed shortlist candidates are retained and charged.
    # The experiment is incomplete if a required screening arm failed. No nonbaseline
    # candidate meeting the budget is a valid negative result if all arms passed.
    failures = {**st.get("failures", {}), **feature_failures}
    all_policies_evaluated = not failures and set(screen) == set(policies["all"])
    has_alt = len(decisions["selected"]) > 1
    status = ("pilot" if a.pilot_only else "complete") if all_policies_evaluated else "incomplete"
    result.update(
        status=status,
        screen_quality_passed=len(screen),
        screen_failures=failures,
        has_nonbaseline_selected=has_alt,
        heldout=final["points"],
        budget_confirmation=ctable,
        wall_s=time.perf_counter() - start,
        notes="No qualifying nonbaseline schedule is a valid negative result, not proof of optimality. If a selected schedule misses the held-out budget, do not reselect on held-out data. No search over model weights or retraining. Cost-guided and random arms share calibration overhead; no claim of an equal-GPU-time search without a separate budgeted comparison.",
    )
    write(root / "status.json", result)
    return result


def main():
    a = parse()
    orig256 = load_groups(a.repo, 256, 20)
    orig512 = load_groups(a.repo, 512, 48)
    mod = tail32(orig512)
    reuse = verify_reuse(a.repo)
    entries = pool(orig512, mod, a.seed, a.pool_size)
    config = dict(
        resolution512={"released48": orig512, "tail32": mod},
        reuse=reuse,
        counts={k: counts(g) for k, g in {"released48": orig512, "tail32": mod, **reuse}.items()},
        search_pool=entries,
        search_reader=a.reader,
        gpu=a.gpu,
        cfg={"256": 4.8, "512": 7.3},
        batch=a.batch,
        images=a.images,
        screen_images=a.screen_images,
        chunk=a.chunk,
        seed=a.seed,
        blocks=a.blocks,
        warmups=a.warmups,
        resamples=a.resamples,
        workers=a.workers,
        budgets=a.budgets,
        per_budget=a.per_budget,
        cal_reps=a.cal_reps,
        cal_warmups=a.cal_warmups,
        stats_device=a.stats_device,
        pilot=a.pilot_only,
        timing_only=a.timing_only,
        only=a.only,
    )
    if a.plan_only:
        print(json.dumps(config, indent=2))
        return
    check_assets(a)
    a.out.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (a.out / ".run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another process is writing this output directory")
    bind(a.out / "launch_protocol.json", config)
    tests = verify_upstream(a.repo, orig256, orig512)
    write(a.out / "order_generator_checks.json", tests)
    stages = {}
    tasks = []
    if a.only in ("all", "reuse"):
        tasks.append(("reuse", lambda: run_control(a, 256, [arm(k, g) for k, g in reuse.items()], a.out / "reuse")))
    if a.only in ("all", "resolution512"):
        tasks.append(
            (
                "resolution512",
                lambda: run_control(a, 512, [arm("released48", orig512), arm("tail32", mod)], a.out / "resolution512"),
            )
        )
    if a.only in ("all", "search"):
        tasks.append(("search", lambda: run_search(a, orig512, mod, entries, a.out / "search")))
    for name, fn in tasks:
        begin = time.perf_counter()
        try:
            stages[name] = fn()
        except Exception as exc:
            stages[name] = {
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "wall_s": time.perf_counter() - begin,
            }
            traceback.print_exc()
            gc.collect()
            try:
                __import__("torch").cuda.empty_cache()
            except Exception:
                pass
        write(a.out / "summary.json", dict(stages=stages, pilot=a.pilot_only, timing_only=a.timing_only))
    failed = [k for k, v in stages.items() if v["status"] not in ("complete", "pilot", "timing_only")]
    print("FAILED OR INCOMPLETE:", failed, flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
