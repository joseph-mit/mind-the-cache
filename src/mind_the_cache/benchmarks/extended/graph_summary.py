"""Fail-closed Nsight analysis and campaign-level latency estimates."""

import argparse
import csv
import itertools
import json
import math
import sqlite3
from pathlib import Path

import numpy as np

MODES = ("ordinary_normal", "ordinary", "prepared", "step_graph", "whole_graph", "compile")


def union_ns(intervals):
    total = 0
    end = None
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if end is None or s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total


def trace(path, mode=None, expected=None):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}

        def rows(t):
            return [dict(r) for r in con.execute('SELECT * FROM "' + t + '"')] if t in tables else []

        strings = {r["id"]: r["value"] for r in rows("StringIds")}

        def label(r):
            return r.get("text") or strings.get(r.get("textId"), "")

        events = rows("NVTX_EVENTS")
        requests = [r for r in events if str(label(r)).startswith("request/")]

        def valid(r):
            return r.get("end") is not None and r["end"] > r["start"]

        if not requests or not all(valid(r) for r in requests):
            raise ValueError("Missing or incomplete request ranges")
        requests.sort(key=lambda r: r["start"])
        if mode is None:
            mode = label(requests[0]).split("/")[1]
        if expected is None:
            expected = len(requests)
        if [label(r) for r in requests] != [f"request/{mode}/{i}" for i in range(expected)]:
            raise ValueError("Wrong mode, order, or request count")
        if any(a["end"] > b["start"] for a, b in zip(requests, requests[1:])):
            raise ValueError("Overlapping requests")
        kt = next((t for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL") if rows(t)), None)
        if not kt:
            raise ValueError("Missing kernel activity")
        activity = [
            (t, r)
            for t in (kt, "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
            for r in rows(t)
            if valid(r)
        ]
        runtime = rows("CUPTI_ACTIVITY_KIND_RUNTIME")
        driver = rows("CUPTI_ACTIVITY_KIND_DRIVER")
        if not runtime:
            raise ValueError("Missing CUDA runtime records")
        result = []
        for req in requests:
            s, e = req["start"], req["end"]
            duration = e - s

            def same_thread(r):
                return req.get("globalTid") is None or r.get("globalTid") == req["globalTid"]

            def sub(name):
                candidates = [
                    r
                    for r in events
                    if label(r) == name and same_thread(r) and valid(r) and s <= r["start"] < r["end"] <= e
                ]
                if len(candidates) != 1:
                    raise ValueError(f"Missing/duplicate {name} for {label(req)}")
                return candidates[0]["start"], candidates[0]["end"]

            sampler, decode, bench = (sub(n) for n in ("sampler", "decode", "benchmark_sync"))
            if not sampler[1] <= decode[0] < decode[1] <= bench[0]:
                raise ValueError("Invalid stage order")
            clipped = [(max(s, r["start"]), min(e, r["end"])) for t, r in activity if r["start"] < e and r["end"] > s]
            kernels = [r for t, r in activity if t == kt and r["start"] < e and r["end"] > s]
            if not kernels:
                raise ValueError("No kernels in request")

            def apis(source):
                out = []
                for r in source:
                    if not valid(r) or not same_thread(r) or not (s <= r["start"] < r["end"] <= e):
                        continue
                    name = strings.get(r.get("nameId")) or r.get("name")
                    if not name:
                        raise ValueError("Unresolved CUDA API name")
                    out.append((name, r["start"], r["end"]))
                return out

            rt = apis(runtime)
            dr = apis(driver)

            def launch_ids(w, graph_only=False):
                ids = set()
                for r in runtime + driver:
                    if not valid(r) or not same_thread(r) or not (w[0] <= r["start"] < r["end"] <= w[1]):
                        continue
                    name = strings.get(r.get("nameId")) or r.get("name") or ""
                    launch = "GraphLaunch" in name or (
                        not graph_only and ("LaunchKernel" in name or "LaunchCooperativeKernel" in name)
                    )
                    if launch and r.get("correlationId") is not None:
                        ids.add(r["correlationId"])
                return ids

            def matched_kernel_count(ids):
                return sum(r.get("correlationId") in ids for r in kernels)

            sampler_ids, decode_ids = launch_ids(sampler), launch_ids(decode)
            graph_ids = launch_ids(sampler, True)
            graph_nodes = sum(bool(r.get("graphNodeId") or r.get("graphId")) for r in kernels)
            graph_fields = any("graphNodeId" in r or "graphId" in r for r in kernels)
            correlation_fields = any("correlationId" in r for r in kernels)
            sampler_matches = matched_kernel_count(sampler_ids) if correlation_fields and sampler_ids else None
            decode_matches = matched_kernel_count(decode_ids) if correlation_fields and decode_ids else None
            graph_matches = matched_kernel_count(graph_ids) if correlation_fields and graph_ids else None
            if mode in ("step_graph", "whole_graph") and not (graph_nodes or graph_matches):
                raise ValueError("No device kernel evidence of graph replay; check node-level Nsight trace/schema")
            if mode not in ("step_graph", "whole_graph") and sampler_matches == 0:
                raise ValueError("No kernel correlated to sampler launches")
            if decode_matches == 0:
                raise ValueError("No kernel correlated to decode launches")
            if not rt:
                raise ValueError("No runtime calls in request")

            def stats(entries):
                def summarize(pred):
                    x = [(a, b) for n, a, b in entries if pred(n, a, b)]
                    return {"count": len(x), "union_ms": union_ns(x) / 1e6}

                def sync(n):
                    return "Synchronize" in n or ("Memcpy" in n and "Async" not in n)

                def inside(a, b, w):
                    return w[0] <= a < b <= w[1]

                return {
                    "sampler_sync": summarize(lambda n, a, b: sync(n) and inside(a, b, sampler)),
                    "decode_sync": summarize(lambda n, a, b: sync(n) and inside(a, b, decode)),
                    "benchmark_sync": summarize(lambda n, a, b: sync(n) and inside(a, b, bench)),
                    "other_sync": summarize(
                        lambda n, a, b: sync(n) and not any(inside(a, b, w) for w in (sampler, decode, bench))
                    ),
                    "kernel_launch": summarize(
                        lambda n, a, b: "LaunchKernel" in n or "LaunchCooperativeKernel" in n or "LaunchKernelEx" in n
                    ),
                    "graph_launch": summarize(lambda n, a, b: "GraphLaunch" in n),
                }

            rs = stats(rt)
            ds = stats(dr) if driver else None
            if not rs["benchmark_sync"]["count"]:
                raise ValueError("Missing benchmark synchronization API")
            if (
                not rs["kernel_launch"]["count"]
                + rs["graph_launch"]["count"]
                + (ds["kernel_launch"]["count"] + ds["graph_launch"]["count"] if ds else 0)
            ):
                raise ValueError("Missing launch APIs")
            for w in (sampler, decode):
                if not any(
                    w[0] <= a < b <= w[1]
                    and ("LaunchKernel" in n or "LaunchCooperativeKernel" in n or "GraphLaunch" in n)
                    for n, a, b in rt + dr
                ):
                    raise ValueError("Missing launch in sampler or decode range")
            if mode in ("step_graph", "whole_graph") and not rs["graph_launch"]["count"] + (
                ds["graph_launch"]["count"] if ds else 0
            ):
                raise ValueError("Missing CUDA graph launch")
            busy = union_ns(clipped)
            result.append(
                {
                    "request": label(req),
                    "window_ms": duration / 1e6,
                    "gpu_busy_ms": busy / 1e6,
                    "gpu_idle_ms": (duration - busy) / 1e6,
                    "gpu_busy_pct": 100 * busy / duration,
                    "kernel_count": len(kernels),
                    "graph_node_kernel_count": graph_nodes if graph_fields else None,
                    "graph_launch_correlated_kernel_count": graph_matches,
                    "sampler_launch_correlated_kernel_count": sampler_matches,
                    "decode_launch_correlated_kernel_count": decode_matches,
                    "runtime": rs,
                    "driver": ds,
                    "sampler_host_enqueue_ms": (sampler[1] - sampler[0]) / 1e6,
                    "decode_host_enqueue_ms": (decode[1] - decode[0]) / 1e6,
                    "benchmark_sync_host_ms": (bench[1] - bench[0]) / 1e6,
                    "gpu_intervals_ms": [
                        [(max(s, r["start"]) - s) / 1e6, (min(e, r["end"]) - s) / 1e6]
                        for t, r in activity
                        if r["start"] < e and r["end"] > s
                    ],
                    "stage_intervals_ms": {
                        n: [(w[0] - s) / 1e6, (w[1] - s) / 1e6]
                        for n, w in [("sampler", sampler), ("decode", decode), ("benchmark_sync", bench)]
                    },
                }
            )
        return {
            "status": "complete",
            "mode": mode,
            "requests": result,
            "notes": "Activity measures the union of GPU intervals on an exclusive device. Runtime and driver calls may overlap. Stage spans measure host time.",
        }


def break_even(setup_delta_s, saving_ms_per_request):
    return math.ceil(max(0.0, setup_delta_s) * 1000 / saving_ms_per_request) if saving_ms_per_request > 0 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--campaigns", type=int, required=True)
    p.add_argument("--profile-blocks", type=int, default=3)
    p.add_argument("--no-profile", action="store_true")
    a = p.parse_args()
    rng = np.random.default_rng(41)
    if min(a.campaigns, a.bootstrap, a.profile_blocks) < 1:
        p.error("positive counts required")
    result = {
        "modes": {},
        "contrasts": {},
        "profiles": {},
        "campaigns": a.campaigns,
        "limitations": "Contrasts pair process medians within each campaign on one GPU allocation. Setup includes first execution and excludes the numerical audit and model loading.",
    }
    records = {}
    base = None
    draws = {}
    medians = {}
    keys = [
        "gpu",
        "torch",
        "cuda",
        "batch",
        "steps",
        "cfg",
        "groups",
        "blocks",
        "warmups",
        "source_commit",
        "source_sha256",
        "assets",
        "input_order_ids",
        "input_class_ids",
        "timing_boundary",
    ]
    for mode in MODES:
        try:
            vals = []
            for c in range(a.campaigns):
                v = json.loads((a.out / "timing" / f"{c}_{mode}.json").read_text())
                if v.get("status") != "complete" or v.get("mode") != mode or v.get("campaign") != c:
                    raise ValueError(f"Failed or wrong record: campaign {c}")
                if base is None:
                    base = v
                if any(v.get(x) != base.get(x) for x in keys):
                    raise ValueError("Incompatible timing protocol")
                if [r["block"] for r in v["timings"]] != list(range(v["blocks"])):
                    raise ValueError("Incomplete timings")
                if v.get("autocast_cache_enabled") != (mode == "ordinary_normal"):
                    raise ValueError("Wrong autocast setting")
                x = np.array([r["wall_ms"] / v["batch"] for r in v["timings"]])
                if not np.all(np.isfinite(x) & (x > 0)):
                    raise ValueError("Invalid latency")
                vals.append(v)
            xmed = np.array([np.median([r["wall_ms"] / v["batch"] for r in v["timings"]]) for v in vals])
            result["modes"][mode] = {
                "status": "complete",
                "median_ms_per_image": float(np.median(xmed)),
                "campaign_medians": xmed.tolist(),
                "setup_s": float(np.median([v["execution_setup_s"] for v in vals])),
                "median_sampler_gpu_span_ms": float(
                    np.median([r["sampler_gpu_span_ms"] for v in vals for r in v["timings"]])
                ),
                "median_decode_gpu_span_ms": float(
                    np.median([r["decode_gpu_span_ms"] for v in vals for r in v["timings"]])
                ),
                "peak_allocated_bytes": max(v["peak_allocated_bytes"] for v in vals),
                "peak_reserved_bytes": max(v.get("peak_reserved_bytes", 0) for v in vals),
                "setup_campaign_s": [v["execution_setup_s"] for v in vals],
                "audit_campaign_s": [v.get("audit_s") for v in vals],
            }
            records[mode] = vals
            medians[mode] = xmed
        except Exception as e:
            result["modes"][mode] = {"status": "failed", "error": str(e)}
    if records:
        for c in range(a.campaigns):
            if len({v[c]["seed"] for v in records.values()}) != 1:
                raise ValueError("Campaign seeds differ across modes")
    # The six-campaign protocol admits exact enumeration of all 46,656 resamples.
    if a.campaigns <= 6:
        idx = np.array(list(itertools.product(range(a.campaigns), repeat=a.campaigns)))
    else:
        idx = rng.integers(0, a.campaigns, (a.bootstrap, a.campaigns))

    def ci(x):
        return np.quantile(x, [0.025, 0.975]).tolist() if a.campaigns > 1 else None

    for m, x in medians.items():
        draws[m] = np.median(x[idx], axis=1)
        result["modes"][m]["ci95"] = ci(draws[m])
    for b in ("ordinary_normal", "ordinary", "prepared", "step_graph"):
        if b not in medians:
            continue
        for m in medians:
            if m == b:
                continue
            diff = medians[b] - medians[m]
            saving = float(np.median(diff))
            setup = result["modes"][m]["setup_s"] - result["modes"][b]["setup_s"]
            bounds = ci(np.median(diff[idx], axis=1))
            result["contrasts"][b + "__" + m] = {
                "saving_ms_per_image": saving,
                "ci95": bounds,
                "incremental_setup_s": setup,
                "break_even_requests": break_even(setup, saving * base["batch"]),
                "positive_saving_resolved": bounds is not None and bounds[0] > 0,
            }
    if not a.no_profile:
        for m in MODES:
            try:
                v = json.loads((a.out / "profiles" / f"{m}_timing.json").read_text())
                if v.get("status") != "complete" or v.get("mode") != m or v.get("blocks") != a.profile_blocks:
                    raise ValueError("Incomplete profile driver")
                if base is None or any(v.get(k) != base.get(k) for k in keys if k != "blocks"):
                    raise ValueError("Profile protocol mismatch")
                if [t["block"] for t in v["timings"]] != list(range(a.profile_blocks)) or v.get(
                    "autocast_cache_enabled"
                ) != (m == "ordinary_normal"):
                    raise ValueError("Invalid profile timing metadata")
                raw = a.out / "profiles" / f"{m}.nsys-rep"
                if not raw.is_file() or not raw.stat().st_size:
                    raise ValueError("Missing raw Nsight report")
                r = trace(a.out / "profiles" / f"{m}.sqlite", m, a.profile_blocks)
                for req, t in zip(r["requests"], v["timings"]):
                    req.update(
                        sampler_device_span_ms=t["sampler_gpu_span_ms"], decode_device_span_ms=t["decode_gpu_span_ms"]
                    )
                result["profiles"][m] = r
            except Exception as e:
                result["profiles"][m] = {"status": "failed", "error": str(e)}
    result["timing_complete"] = all(v["status"] == "complete" for v in result["modes"].values())
    result["profile_complete"] = not a.no_profile and all(
        v["status"] == "complete" for v in result["profiles"].values()
    )
    result["status"] = (
        "complete"
        if result["timing_complete"] and result["profile_complete"]
        else ("timing_only" if result["timing_complete"] and a.no_profile else "incomplete")
    )
    (a.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    with (a.out / "timing_summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "mode",
                "status",
                "median_ms_per_image",
                "ci_low",
                "ci_high",
                "setup_s",
                "sampler_device_span_ms",
                "decode_device_span_ms",
                "peak_allocated_bytes",
                "error",
            ]
        )
        for m, v in result["modes"].items():
            w.writerow(
                [
                    m,
                    v["status"],
                    v.get("median_ms_per_image"),
                    *(v.get("ci95") or [None, None]),
                    v.get("setup_s"),
                    v.get("median_sampler_gpu_span_ms"),
                    v.get("median_decode_gpu_span_ms"),
                    v.get("peak_allocated_bytes"),
                    v.get("error"),
                ]
            )
    with (a.out / "amortization.csv").open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "comparison",
                "saving_ms_per_image",
                "ci95",
                "incremental_setup_s",
                "break_even_requests",
                "positive_saving_resolved",
            ],
        )
        w.writeheader()
        for k, v in result["contrasts"].items():
            w.writerow(dict(comparison=k, **v))
    with (a.out / "profile_summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "mode",
                "request",
                "window_ms",
                "gpu_busy_ms",
                "gpu_idle_ms",
                "gpu_busy_pct",
                "kernel_count",
                "sampler_host_enqueue_ms",
                "decode_host_enqueue_ms",
                "sampler_device_span_ms",
                "decode_device_span_ms",
                "api_source",
                "api_type",
                "api_count",
                "api_union_ms",
            ]
        )
        for mode, v in result["profiles"].items():
            if v["status"] != "complete":
                continue
            for r in v["requests"]:
                prefix = [mode] + [
                    r[k]
                    for k in [
                        "request",
                        "window_ms",
                        "gpu_busy_ms",
                        "gpu_idle_ms",
                        "gpu_busy_pct",
                        "kernel_count",
                        "sampler_host_enqueue_ms",
                        "decode_host_enqueue_ms",
                        "sampler_device_span_ms",
                        "decode_device_span_ms",
                    ]
                ]
                for source in ("runtime", "driver"):
                    for kind, stats in (r[source] or {}).items():
                        w.writerow(prefix + [source, kind, stats["count"], stats["union_ms"]])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if medians:
        fig, ax = plt.subplots(figsize=(8, 4))
        names = list(medians)
        y = [result["modes"][m]["median_ms_per_image"] for m in names]
        ax.bar(names, y, color=["#215B92" if "graph" in m else "#9AB9D6" for m in names])
        for i, m in enumerate(names):
            bounds = result["modes"][m]["ci95"]
            if bounds is not None:
                ax.vlines(i, *bounds, color="black", linewidth=1.5)
                ax.hlines(bounds, i - 0.08, i + 0.08, color="black")
        ax.set_ylabel("Median campaign latency (ms/image)")
        ax.set_title(
            "Execution latency" if result["timing_complete"] else "Incomplete execution latency (passing arms only)"
        )
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(a.out / "execution_latency.pdf")
        plt.close(fig)
    good_profiles = [(m, r["requests"][0]) for m, r in result["profiles"].items() if r["status"] == "complete"]
    if good_profiles:
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, (m, r) in enumerate(good_profiles):
            ax.broken_barh([(s, e - s) for s, e in r["gpu_intervals_ms"]], (i - 0.35, 0.3), facecolors="#215B92")
            for n, (s, e) in r["stage_intervals_ms"].items():
                ax.broken_barh(
                    [(s, e - s)],
                    (i, 0.25),
                    facecolors={"sampler": "#8DB6DA", "decode": "#AB3449", "benchmark_sync": "tab:gray"}[n],
                )
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(color=c, label=n)
                for c, n in [
                    ("#215B92", "GPU activity"),
                    ("#8DB6DA", "Sampler host range"),
                    ("#AB3449", "Decode host range"),
                    ("tab:gray", "Benchmark sync"),
                ]
            ],
            fontsize=7,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.25),
            ncol=2,
        )
        ax.set_title(
            "First profiled request per mode"
            if result["profile_complete"]
            else "Incomplete profiles (passing modes only)",
            pad=35,
        )
        ax.set_yticks(range(len(good_profiles)), [m for m, r in good_profiles])
        ax.set_xlabel("Milliseconds from request start (GPU activity below host ranges)")
        fig.tight_layout()
        fig.savefig(a.out / "request_timeline.pdf")
        plt.close(fig)
    print(json.dumps(result["modes"], indent=2))
    raise SystemExit(
        any(v["status"] != "complete" for v in result["modes"].values())
        or any(v["status"] != "complete" for v in result["profiles"].values())
    )


if __name__ == "__main__":
    main()
