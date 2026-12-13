"""Assemble the timing controls, detailed comparisons and study tables for a run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def controls(groups, studies):
    """Pair only measurements from the same experiment, even for identical labels."""

    def comparison(group, baseline, candidate):
        (row,) = (
            r
            for r in groups[group]
            if r["baseline"] == baseline
            and r["candidate"] == candidate
            and (group != "cache" or r["detail"]["run"] == "source20")
        )
        return row["baseline_value"], row["candidate_value"]

    def entry(experiment, reference, change, times, records):
        before, after = times
        return dict(
            experiment=experiment, reference=reference, before_ms=before, change=change, after_ms=after, records=records
        )

    modes = studies["execution"]["modes"]
    (sweep,) = (r for r in studies["sweep"] if r["steps"] == 20 and r["cfg"] == 4.8)
    return [
        entry(
            "Cache", "Released LPD", "Full redesign", comparison("cache", "released", "HH-masked"), "cache_requests.csv"
        ),
        entry(
            "Addressing",
            "Reusable cache, list",
            "Range only",
            comparison("cache", "HH-indexed", "HH-masked"),
            "cache_requests.csv",
        ),
        entry(
            "Execution",
            "Eager PyTorch",
            "Prepare and replay",
            (modes["ordinary_normal"]["ms"], modes["step_graph"]["ms"]),
            "execution.csv + requests.csv",
        ),
        entry("Step count", "Released LPD", "Revised cache", (sweep["released"], sweep["range_ms"]), "step_blocks.csv"),
        entry(
            "Attention",
            "PyTorch, range writes",
            "Fused kernel",
            comparison("readers", "contiguous", "fused_query"),
            "reader_sweep.csv",
        ),
    ]


def summary(groups, studies, rows):
    lines = [
        "# Mind the Cache",
        "",
        "## Main results on H20",
        "",
        "Each row uses its own baseline. Intervals are paired 95% intervals. The last four rows count "
        "paired runs in which the method was faster.",
        "",
        "| Comparison | Unit | Before | After | Change | Evidence |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for method, unit, before, after, delta, evidence in studies["highlights"]:
        precision = 4 if unit == "FID" else 2
        lines.append(f"| {method} | {unit} | {before:.{precision}f} | {after:.{precision}f} | {delta} | {evidence} |")
    lines += [
        "",
        "## Timing controls on H20",
        "",
        "Median milliseconds for one decoded image at 20 steps. Compare across each row. "
        "The first two rows share seven rounds. Each later row uses its own reference measurement.",
        "",
        "| Experiment | Reference | Before (ms) | Change | After (ms) |",
        "| :--- | :--- | ---: | :--- | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['experiment']} | {r['reference']} | {r['before_ms']:.2f} | {r['change']} | {r['after_ms']:.2f} |"
        )
    limits = [r["replay_share"] for r in studies["execution"]["stages"]]
    if all(x is not None for x in limits):
        lines += [
            "",
            f"After preparation, replay accounted for {min(limits):.0%}–{max(limits):.0%} of the total time "
            "saved across the six campaigns. All three stages used standard PyTorch attention.",
        ]
    lines += [
        "",
        "## When does setup pay off?",
        "",
        "Each H20 request returns one image. The A100 estimates average requests of 1, 16, 24 and "
        "64 images with equal weight. The two search rows count the same experiment on different clocks.",
        "",
        "| Method | Reference | Setup (s) | Saved per request (ms) | Break-even requests |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for row in studies["payback"]:
        qualifier = "≈" if row["approximate"] else ""
        lines.append(
            f"| {row['method']} | {row['baseline']} | {row['cost_s']:.3f} | {row['saving_ms']:.2f} | "
            f"{qualifier}{row['requests']:,} |"
        )
    lines += [
        "",
        "## Paired comparisons",
        "",
        "| Comparison | Workload | Baseline | Candidate | Change |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for key, title in (
        ("cache", "Cache writes"),
        ("readers", "Attention readers"),
        ("search", "Whole-program search"),
        ("transfer", "Other GPUs, batch 24"),
    ):
        for row in groups[key]:
            change = 100 * row["reduction"]
            delta = f"{change:.1f}% less" if change >= 0 else f"{-change:.1f}% more"
            unit = row["unit"]
            lines.append(
                f"| **{title}** · {row['question']} | {row['workload']} | {row['baseline_value']:.2f} {unit} "
                f"| {row['candidate_value']:.2f} {unit} | {delta} |"
            )
    q = groups["quality"]
    same = "matched" if q["all_feature_rows_identical"] else "differed on one or more pairs"
    lines += [
        "",
        "### Cache writes and image quality",
        "",
        f"Fréchet Inception Distance over {q['images']:,} images was {q['fid']['baseline']:.4f} for released LPD "
        f"and {q['fid']['contiguous']:.4f} for the combined range write. The {q['feature_dimensions']:,} numbers "
        f"that describe each image for this comparison {same}. This test changed the cache writer at batch 16.",
    ]
    return "\n".join(lines) + "\n\n"


def write(out: Path):
    groups = json.loads((out / "results.json").read_text(encoding="utf8"))
    studies = json.loads((out / "studies.json").read_text(encoding="utf8"))
    rows = controls(groups, studies)
    with (out / "controls.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    body = summary(groups, studies, rows) + (out / "studies.md").read_text(encoding="utf8")
    (out / "results.md").write_text(body, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    write(parser.parse_args().out)
