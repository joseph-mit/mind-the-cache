"""Recompute the published comparisons from the packaged measurements.

A latency reduction is ``100 * (baseline - candidate) / baseline`` with unrounded values.
Medians are over matched timing blocks. Intervals resample whole blocks with replacement
and enumerate every one of the ``n**n`` ordered draws (through multiset weights), so they
are exact rather than Monte Carlo. Seven blocks describe variation within one session.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from itertools import combinations_with_replacement
import math
from statistics import median

from mind_the_cache.cache.schedule import matched_schedules, schedule_summary, steps
from mind_the_cache.results.data import load_json, rows


@dataclass
class Comparison:
    question: str
    baseline: str
    candidate: str
    baseline_value: float
    candidate_value: float
    unit: str
    workload: str
    sources: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    @property
    def reduction(self) -> float:
        return 1 - self.candidate_value / self.baseline_value

    def as_dict(self):
        return dict(asdict(self), reduction=self.reduction)


def reduction(baseline: float, candidate: float) -> float:
    return 1 - candidate / baseline


def block_interval(baseline: list, candidate: list, level: float = 0.95) -> tuple:
    """Exact paired block-bootstrap interval for the reduction in median time.

    Every ordered draw of ``n`` block indices with replacement is weighted by its
    multiplicity; the statistic is ``1 - median(candidate) / median(baseline)``.
    """
    n = len(baseline)
    if n != len(candidate) or n < 2:
        raise ValueError("Paired intervals need two series of equal length, at least two blocks")
    draws = []
    for combo in combinations_with_replacement(range(n), n):
        weight = math.factorial(n)
        for count in Counter(combo).values():
            weight //= math.factorial(count)
        value = 1 - median(candidate[i] for i in combo) / median(baseline[i] for i in combo)
        draws.append((value, weight))
    draws.sort()
    total = sum(weight for _, weight in draws)

    def percentile(p):
        cumulative = 0
        for value, weight in draws:
            cumulative += weight
            if cumulative >= p * total:
                return value
        return draws[-1][0]

    tail = (1 - level) / 2
    return percentile(tail), percentile(1 - tail)


def _series(table, run, cell, column="request_ms"):
    picked = sorted((int(r["block"]), float(r[column])) for r in table if r["run"] == run and r["cell"] == cell)
    return [value for _, value in picked]


def cache_comparisons() -> list[Comparison]:
    table = rows("cache_requests.csv")
    source = ["cache_requests.csv"]
    released, indexed, ranged = (_series(table, "source20", c) for c in ("released", "HH-indexed", "HH-masked"))
    low, high = block_interval(indexed, ranged)
    wins = sum(r < i for r, i in zip(ranged, indexed))
    out = [
        Comparison("Complete image: released LPD vs reusable range writes", "released", "HH-masked",
                   median(released), median(ranged), "ms", "H20, batch 1, 20 steps, 7 blocks", source, dict(run="source20")),
        Comparison("Only change index lists to ranges", "HH-indexed", "HH-masked", median(indexed), median(ranged),
                   "ms", "H20, batch 1, 20 steps, 7 blocks", source,
                   dict(run="source20", blocks_won=f"{wins}/{len(ranged)}", interval_95=[low, high])),
    ]
    released32, ranged32 = (_series(table, "confirm32", c) for c in ("released", "HH-masked"))
    out.append(Comparison("Longer schedule on the same grid (confirmation run, seed 1041)", "released",
                          "HH-masked", median(released32), median(ranged32), "ms",
                          "H20, batch 1, 32 steps, 7 blocks", source, dict(run="confirm32")))
    return out


def fresh_process_comparison() -> Comparison:
    table = rows("fresh_processes.csv")
    by_process = defaultdict(dict)
    for r in table:
        by_process[r["process"]][r["implementation"]] = float(r["ms_per_image"])
    savings = [reduction(p["indexed_control"], p["contiguous"]) for p in by_process.values()]
    indexed = median(p["indexed_control"] for p in by_process.values())
    ranged = median(p["contiguous"] for p in by_process.values())
    comparison = Comparison("Index lists to ranges, five fresh processes", "indexed_control", "contiguous",
                            indexed, ranged, "ms/image", "H20, batch 1, 20 steps, unprofiled requests",
                            ["fresh_processes.csv"],
                            dict(median_within_process_reduction=median(savings),
                                 per_process=[round(s, 4) for s in savings]))
    return comparison


def reuse_counts() -> dict:
    result = {}
    for name, groups in matched_schedules().items():
        summary = schedule_summary(groups)
        plan = steps(groups)
        result[name] = dict(earlier_row_visits=summary["later_context_visits"],
                            allowed_pairs=sum(s.added * s.live + s.queries * s.end for s in plan),
                            dense_entries=sum((s.added + s.queries) * s.end for s in plan))
    small, large = result["small_first"]["earlier_row_visits"], result["large_first"]["earlier_row_visits"]
    result["increase"] = large / small - 1
    return result


def reader_comparisons() -> tuple[list[Comparison], dict]:
    table = rows("reader_sweep.csv")
    data = defaultdict(dict)
    for r in table:
        data[(int(r["batch"]), int(r["block"]))][r["implementation"]] = float(r["ms_per_image"])
    batch1 = [data[k] for k in sorted(data) if k[0] == 1]
    library = [b["contiguous"] for b in batch1]
    fused = [b["fused_query"] for b in batch1]
    low, high = block_interval(library, fused)
    fastest = {k: min(v, key=v.get) for k, v in data.items()}
    fused_wins = sum(1 for (b, _), name in fastest.items() if b == 1 and name == "fused_query")
    library_large = sum(1 for (b, _), name in fastest.items() if b >= 16 and name == "contiguous")
    large_blocks = sum(1 for (b, _) in fastest if b >= 16)
    readers = [Comparison("Read the same range-written cache: PyTorch vs fused kernel", "contiguous", "fused_query",
                          median(library), median(fused), "ms/image", "H20, batch 1, 20 steps, 7 blocks",
                          ["reader_sweep.csv"],
                          dict(fused_fastest=f"{fused_wins}/{len(batch1)}", interval_95=[low, high],
                               library_fastest_batches_16_to_64=f"{library_large}/{large_blocks}"))]
    pair = rows("projection_pair.csv")
    at24 = {name: median(float(r["ms_per_image"]) for r in pair if r["batch"] == "24" and r["implementation"] == name)
            for name in ("projection_separate", "projection_fused")}
    readers.append(Comparison("Move the query projection inside attention", "projection_separate", "projection_fused",
                              at24["projection_separate"], at24["projection_fused"], "ms/image",
                              "H20, batch 24, 20 steps, 7 blocks", ["projection_pair.csv"]))
    return readers, dict(blocks=len(data))


def search_comparisons() -> tuple[list[Comparison], dict]:
    runs = rows("search_runs.csv")

    def middle(policy, column):
        return median(float(r[column]) for r in runs if r["policy"] == policy)

    manual, whole = middle("manual", "best_correct_ms"), middle("whole", "best_correct_ms")
    out = [Comparison("Search the whole sampler (median of three replicates)", "manual", "whole", manual, whole, "ms",
                      "H20, batch 1, 20 steps; best of eight handwritten choices vs search, 180 GPU s each",
                      ["search_runs.csv"])]
    held = rows("search_heldout.csv")
    for workload, label in (("heldout20", "20 steps"), ("heldout32", "32 steps")):
        values = {p: median(float(r["ms_per_image"]) for r in held if r["workload"] == workload and r["policy"] == p)
                  for p in ("manual", "whole")}
        out.append(Comparison(f"Search winners on held-out inputs, {label}", "manual", "whole", values["manual"],
                              values["whole"], "ms/image", f"H20, batch 4, {label}", ["search_heldout.csv"]))
    saving_s = (manual - whole) / 1000
    payback = {column: math.ceil((middle("whole", column) - middle("manual", column)) / saving_s)
               for column in ("search_wall_s", "spent_gpu_s")}
    ranks = defaultdict(list)
    for r in held:
        ranks[(r["replicate"], r["workload"])].append(r)
    first = sum(min(group, key=lambda r: float(r["ms_per_image"]))["policy"] == "whole" for group in ranks.values())
    detail = dict(break_even_images_elapsed=payback["search_wall_s"], break_even_images_gpu_only=payback["spent_gpu_s"],
                  heldout_records_passed=f"{sum(r['outcome'] == 'passed' for r in held)}/{len(held)}",
                  whole_ranked_first=f"{first}/{len(ranks)}")
    return out, detail


def transfer() -> list[Comparison]:
    result = []
    for r in rows("reader_transfer_batch24.csv"):
        if r["generator"] == "LPD":
            result.append(Comparison(f"Direct vs fused reading on {r['gpu']}", "direct", "fused",
                                     float(r["direct_ms"]), float(r["fused_ms"]), f"ms/{r['timing_unit']}",
                                     f"{r['gpu']}, batch {r['batch']}", ["reader_transfer_batch24.csv"]))
    return result


def analyze() -> dict:
    readers, reader_detail = reader_comparisons()
    search, search_detail = search_comparisons()
    environments = load_json("environments.json")
    return dict(
        cache=cache_comparisons(), fresh_processes=fresh_process_comparison(), reuse=reuse_counts(),
        readers=readers, reader_detail=reader_detail, search=search, search_detail=search_detail,
        transfer=transfer(), quality=environments["quality"])


def _line(c: Comparison) -> str:
    change = 100 * c.reduction
    word = "less" if change >= 0 else "more"
    return (f"  {c.baseline_value:9.2f} -> {c.candidate_value:9.2f} {c.unit:<9} {abs(change):5.1f}% {word}  "
            f"{c.baseline} -> {c.candidate}")


def report(result: dict) -> str:
    lines = []

    def section(title, comparisons):
        lines.append(title)
        for c in comparisons:
            lines.append(f"  {c.question}  [{c.workload}]")
            lines.append(_line(c))
            for key, value in c.detail.items():
                if key == "interval_95":
                    value = f"{100 * value[0]:.1f}% to {100 * value[1]:.1f}% less"
                elif key == "per_process":
                    value = ", ".join(f"{100 * v:.1f}%" for v in value)
                elif isinstance(value, float):
                    value = f"{100 * value:.1f}%"
                lines.append(f"      {key.replace('_', ' ')}: {value}")
        lines.append("")

    section("Cache writes", [*result["cache"], result["fresh_processes"]])
    reuse = result["reuse"]
    lines += ["Matched schedules (analytic, per head, layer and guidance branch)",
              f"  earlier-row visits {reuse['small_first']['earlier_row_visits']:,} (smaller groups first) vs "
              f"{reuse['large_first']['earlier_row_visits']:,} (larger first), {100 * reuse['increase']:.1f}% more",
              f"  allowed pairs {reuse['small_first']['allowed_pairs']:,} and dense entries "
              f"{reuse['small_first']['dense_entries']:,} in both", ""]
    section("Readers", result["readers"])
    section("Whole-program search (proposals from GPT-6.1 Sol)", result["search"])
    for key, value in result["search_detail"].items():
        lines.append(f"  {key.replace('_', ' ')}: {value:,}" if isinstance(value, int) else
                     f"  {key.replace('_', ' ')}: {value}")
    lines.append("")
    section("Other GPUs (batch 24; a negative reduction means fused is slower)", result["transfer"])
    q = result["quality"]
    lines += ["Image quality (H20, batch 16, seed 101, 20 steps)",
              f"  FID-50K {q['fid']['baseline']:.4f} released vs {q['fid']['contiguous']:.4f} range writes; "
              f"{q['images']:,} images, every {q['feature_dimensions']}-dimensional Inception feature row identical: "
              f"{q['all_feature_rows_identical']}", ""]
    files = sorted({s for group in ("cache", "readers", "search", "transfer") for c in result[group] for s in c.sources}
                   | set(result["fresh_processes"].sources) | {"environments.json"})
    lines.append("Files read: " + ", ".join(files))
    return "\n".join(lines)
