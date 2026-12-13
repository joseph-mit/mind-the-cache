"""Plot measured FID/latency points from pareto_stats.json, with no interpolated claims.

Reads an analysis directory written by pareto_stats.py and writes pareto.csv,
pareto_comparisons.json, pareto.pdf and pareto.png next to it. Points are labelled
with their step count and, when more than one CFG is present, their CFG.

pareto_comparisons.json leads with the headline: released LPD at 20 steps vs optimized
LPD at 32 steps (the ~242 vs ~248 ms question), with paired 95% intervals; the plot draws
it as an arrow. "Same wait" allows optimized points up to --latency-tolerance slower (default 3%).
"Same FID" counts an optimized point whose paired FID difference has an
upper 95% bound within --fid-margin, rather than comparing noisy point estimates.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from mind_the_cache.benchmarks.extended.pareto import ARMS, digest

STYLE = {"released": ("Released LPD", "o", "#697586", 7), "HH-masked": ("Optimized LPD", "s", "#1768a6", -12)}


def read(p):
    return json.loads(Path(p).read_text())


def dominates(a, b):
    return a["ms"] <= b["ms"] and a["fid"] <= b["fid"] and (a["ms"] < b["ms"] or a["fid"] < b["fid"])


def contrast(stats, ref, alt):
    if alt is None:
        return None
    for c in stats["contrasts"]:
        if (c["reference"], c["alternative"]) == (ref["name"], alt["name"]):
            return c
        if (c["reference"], c["alternative"]) == (alt["name"], ref["name"]):
            return dict(
                reference=ref["name"],
                alternative=alt["name"],
                **{k: -c[k] for k in ("delta_fid", "delta_ms")},
                **{k: [-c[k][1], -c[k][0]] for k in ("delta_fid_ci", "delta_ms_ci")},
            )
    raise ValueError(f"Missing contrast {ref['name']} vs {alt['name']}")


def verdict(ci, lower, higher):
    lo, hi = ci
    return lower if hi < 0 else higher if lo > 0 else "no clear difference"


def headline(stats, rows):
    """Released LPD at 20 steps vs optimized LPD at 32 steps, for every CFG pairing present."""
    out = []
    for r in rows:
        if r["arm"] != "released" or r["steps"] != 20:
            continue
        for q in rows:
            if q["arm"] == "released" or q["steps"] != 32:
                continue
            c = contrast(stats, r, q)
            out.append(
                dict(
                    released=r["name"],
                    optimized=q["name"],
                    released_ms=r["ms"],
                    optimized_ms=q["ms"],
                    released_fid=r["fid"],
                    optimized_fid=q["fid"],
                    delta_fid=c["delta_fid"],
                    delta_fid_ci=c["delta_fid_ci"],
                    delta_ms=c["delta_ms"],
                    delta_ms_ci=c["delta_ms_ci"],
                    fid=verdict(c["delta_fid_ci"], "better", "worse"),
                    latency=verdict(c["delta_ms_ci"], "faster", "slower"),
                )
            )
    return out


def comparisons(stats, rows, fid_margin, latency_tolerance=0.0):
    """For each released point: best FID within its latency (strict, and up to latency_tolerance
    slower as a fraction of the released median), and the fastest point with matching FID."""
    out = []
    optimized = [q for q in rows if q["arm"] != "released"]
    for r in (r for r in rows if r["arm"] == "released"):
        within_ms = [q for q in optimized if q["ms"] <= r["ms"]]
        within_tol = [q for q in optimized if q["ms"] <= r["ms"] * (1 + latency_tolerance)]
        within_fid = [q for q in optimized if q["fid"] <= r["fid"]]
        matched = [q for q in optimized if contrast(stats, r, q)["delta_fid_ci"][1] <= fid_margin]
        q = min(within_ms, key=lambda q: q["fid"]) if within_ms else None
        t = min(within_tol, key=lambda q: q["fid"]) if within_tol else None
        z = min(within_fid, key=lambda q: q["ms"]) if within_fid else None
        m = min(matched, key=lambda q: q["ms"]) if matched else None
        out.append(
            dict(
                released=r["name"],
                released_steps=r["steps"],
                released_cfg=r["cfg"],
                within_latency_budget=q,
                better_fid=(r["fid"] - q["fid"]) if q else None,
                latency_budget_contrast=contrast(stats, r, q),
                within_latency_tolerance=t,
                better_fid_within_tolerance=(r["fid"] - t["fid"]) if t else None,
                extra_ms_within_tolerance=(t["ms"] - r["ms"]) if t else None,
                latency_tolerance_contrast=contrast(stats, r, t),
                within_fid_budget_point_estimate=z,
                point_estimate_ms_saved=(r["ms"] - z["ms"]) if z else None,
                fid_budget_contrast=contrast(stats, r, z),
                fid_match=m,
                fid_match_ms_saved=(r["ms"] - m["ms"]) if m else None,
                fid_match_contrast=contrast(stats, r, m),
            )
        )
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, required=True, help="Directory holding pareto_stats.json")
    p.add_argument("--allow-pilot", action="store_true", help="Allow fewer than 50K images; plots are labelled PILOT")
    p.add_argument(
        "--fid-margin",
        type=float,
        default=0.1,
        help="Largest FID increase still counted as the same FID (upper 95%% bound of the paired difference)",
    )
    p.add_argument(
        "--latency-tolerance",
        type=float,
        default=0.03,
        help="Same wait: optimized points up to this fraction slower than the released median (0.03 = 3%%)",
    )
    a = p.parse_args(argv)
    if not math.isfinite(a.fid_margin) or a.fid_margin < 0:
        p.error("--fid-margin must be finite and non-negative")
    if not math.isfinite(a.latency_tolerance) or not 0 <= a.latency_tolerance < 1:
        p.error("--latency-tolerance must be a fraction in [0, 1)")
    d = a.analysis
    stats = read(d / "pareto_stats.json")
    if stats["batch"] != 1:
        raise ValueError("Primary plot requires FID at the same batch (1) as latency")
    if stats["images"] != 50000 and not a.allow_pilot:
        raise ValueError("Require 50,000 images or --allow-pilot")
    stale = {**stats["result_hashes"], **{k: v for r in stats["runs"] for k, v in r["protocol_hashes"].items()}}
    for path, h in stale.items():
        if digest(path) != h:
            raise ValueError("Stale bootstrap results; rerun pareto_stats.py: " + path)
    rows = []
    for b in stats["points"]:
        r = dict(
            name=b["name"], steps=b["steps"], cfg=b["cfg"], cfg_tag=b["cfg_tag"], arm=b["arm"], ms=b["ms"], fid=b["fid"]
        )
        if not all(math.isfinite(r[k]) for k in ("ms", "fid")) or r["ms"] <= 0:
            raise ValueError("Invalid result " + b["name"])
        for k in ("fid", "ms"):
            r[k + "_lo"], r[k + "_hi"] = b[k + "_ci"]
        rows.append(r)
    if not rows:
        raise ValueError("No points")
    for r in rows:
        r["pareto"] = not any(dominates(q, r) for q in rows)
    with (d / "pareto.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    heads = headline(stats, rows)
    (d / "pareto_comparisons.json").write_text(
        json.dumps(
            dict(
                headline=heads,
                fid_margin=a.fid_margin,
                latency_tolerance=a.latency_tolerance,
                comparisons=comparisons(stats, rows, a.fid_margin, a.latency_tolerance),
                notes=[
                    "headline: released LPD at 20 steps vs optimized LPD at 32 steps, the report question "
                    "(about 242 vs 248 ms on the H20). Verdicts use the paired 95% intervals.",
                    "within_latency_budget (no slower than released) and within_fid_budget_point_estimate pick by "
                    "point estimates and are descriptive only.",
                    f"within_latency_tolerance: best-FID optimized point whose median latency is at most "
                    f"{a.latency_tolerance:.0%} above the released median (the same wait, allowing timing noise); "
                    f"read latency_tolerance_contrast for the paired intervals.",
                    f"fid_match: fastest optimized point whose paired FID difference (optimized minus released) has "
                    f"an upper 95% bound <= fid_margin ({a.fid_margin}), i.e. no more than that much worse.",
                ],
            ),
            indent=2,
        )
    )
    for h in heads:
        print(
            f"{h['released']} ({h['released_ms']:.1f} ms) vs {h['optimized']} ({h['optimized_ms']:.1f} ms): "
            f"FID {h['delta_fid']:+.3f} [{h['delta_fid_ci'][0]:+.3f}, {h['delta_fid_ci'][1]:+.3f}] ({h['fid']}), "
            f"latency {h['delta_ms']:+.1f} ms [{h['delta_ms_ci'][0]:+.1f}, {h['delta_ms_ci'][1]:+.1f}] ({h['latency']})"
        )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfgs = sorted({r["cfg"] for r in rows})
    primary = min(cfgs, key=lambda c: (-sum(r["cfg"] == c for r in rows), c))
    fig, ax = plt.subplots(figsize=(6.6, 4.5), layout="constrained")
    for arm in ARMS:
        label, marker, color, dy = STYLE[arm]
        for cfg in cfgs:
            pts = sorted((r for r in rows if r["arm"] == arm and r["cfg"] == cfg), key=lambda r: r["ms"])
            if not pts:
                continue
            solid = cfg == primary
            name = label if len(cfgs) == 1 else f"{label}, CFG {cfg:g}"
            ax.plot(
                [r["ms"] for r in pts],
                [r["fid"] for r in pts],
                marker=marker,
                color=color,
                label=name,
                linestyle="--" if solid else ":",
                linewidth=1,
                markerfacecolor=color if solid else "white",
            )
            for r in pts:
                # Percentile intervals need not contain the point estimate (FID bias).
                ax.hlines(r["fid"], r["ms_lo"], r["ms_hi"], color=color, alpha=0.65)
                ax.vlines(r["ms"], r["fid_lo"], r["fid_hi"], color=color, alpha=0.65)
                text = str(r["steps"]) if len(cfgs) == 1 else f"{r['steps']}@{r['cfg']:g}"
                ax.annotate(text, (r["ms"], r["fid"]), xytext=(5, dy), textcoords="offset points", fontsize=9)
    point = {r["name"]: r for r in rows}
    for i, h in enumerate(heads):
        # Headline: released 20 steps -> optimized 32 steps, with its paired FID difference.
        r, q = point[h["released"]], point[h["optimized"]]
        ax.annotate(
            "",
            xy=(q["ms"], q["fid"]),
            xytext=(r["ms"], r["fid"]),
            arrowprops=dict(arrowstyle="->", color="#b54708", lw=1.2),
        )
        lo, hi = h["delta_fid_ci"]
        ax.annotate(
            f"ΔFID {h['delta_fid']:+.2f} [{lo:+.2f}, {hi:+.2f}]\nΔ {h['delta_ms']:+.0f} ms",
            ((r["ms"] + q["ms"]) / 2, (r["fid"] + q["fid"]) / 2),
            xytext=(8, 10 + 22 * i),
            textcoords="offset points",
            fontsize=8,
            color="#b54708",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
        )
    pilot = "PILOT " if stats["images"] != 50000 else ""
    cfg_text = ", ".join(f"{c:g}" for c in cfgs)
    ax.set(
        xlabel="Median latency (ms/image, batch 1)",
        ylabel="FID (lower is better)",
        title=f"{stats['generation_gpu']} · {pilot}{stats['images']:,} images per point · CFG {cfg_text}",
    )
    ax.legend(title="95% marginal bootstrap intervals", fontsize=8)
    ax.grid(alpha=0.18)
    ax.margins(0.15)
    fig.savefig(d / "pareto.pdf")
    fig.savefig(d / "pareto.png", dpi=220)


if __name__ == "__main__":
    main()
