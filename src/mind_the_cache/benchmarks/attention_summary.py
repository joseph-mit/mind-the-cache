"""Median attention-module speedups from repeated ``attention`` benchmark runs.

  mind-the-cache attention-summary runs/attention/<run>
  mind-the-cache attention-summary runs/attention/<run> --pairs timed

Reads <run>/rep*/cuda_attention_comparison.txt. In each repeat every kernel profiles the same
number of images, so the ratio of their "Attn (ms)" totals is the attention speedup.
"""
import json
import statistics
from pathlib import Path

PAIRS = {  # comparison: (reference, candidate, row labels)
    "writes": ("indexed_control", "contiguous", ("Indexed writes", "Contiguous writes")),
    "reader": ("baseline", "fused_query", ("Baseline (SDPA)", "Fused reader")),
}
TIMED_PAIRS = {  # attention-only timings next to full-image ones, from unprofiled requests
    "row 1": ("baseline", "split_cq_qq_unified_fixed", ("Masked attention", "Fixed tiles")),
    "row 2": ("indexed_control", "contiguous", ("Index list", "Range, same reader")),
    "row 3": ("baseline", "fused_query", ("Indexed library reader", "Fusion")),
}


def parse(path):
    lines = Path(path).read_text().splitlines()
    head = next(i for i, l in enumerate(lines) if l.startswith("attn_impl"))
    cols = lines[head].split()
    # Header tokens: attn_impl ms/img img/s E2E Speedup Attn (ms) Attn Speedup ...
    # Row tokens:    name      ms     img/s E2Ex    attn_ms  ...
    rows = {}
    for line in lines[head + 2:]:
        if not line.strip() or line.startswith("="):
            break
        t = line.split()
        rows[t[0]] = {"ms_per_img": float(t[1]), "attn_ms": float(t[4]), "peak_mib": float(t[7])}
    if "Attn" not in cols or not rows:
        raise SystemExit(f"Unexpected format in {path}")
    return rows


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--pairs", choices=["profiled", "timed"], default="profiled")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.pairs == "timed":
        return timed(root)
    pairs = PAIRS
    reps = sorted(root.glob("rep*/cuda_attention_comparison.txt"))
    if not reps:
        raise SystemExit(f"No rep*/cuda_attention_comparison.txt under {root}")
    data = [parse(p) for p in reps]
    out = {"repeats": len(data), "pairs": a.pairs}
    for panel, (ref, cand, labels) in pairs.items():
        ratios = [d[ref]["attn_ms"] / d[cand]["attn_ms"] for d in data if ref in d and cand in d]
        if not ratios:
            print(f"% {panel}: {ref} or {cand} missing in every repeat")
            continue
        med = statistics.median(ratios)
        out[panel] = {"reference": ref, "candidate": cand, "speedup_median": med,
                      "speedup_min": min(ratios), "speedup_max": max(ratios),
                      "per_repeat": [round(x, 4) for x in ratios]}
        print(f"% {panel}: {cand} vs {ref}, attention-module speedup over {len(ratios)} repeats: "
              f"median {med:.2f}x (range {min(ratios):.2f}-{max(ratios):.2f}x)")
        print(f"%   {labels[0]:<18} -> Attn. speedup cell: 1.00$\\times$")
        print(f"%   {labels[1]:<18} -> Attn. speedup cell: {med:.2f}$\\times$")
    peaks = {k: [d[k]["peak_mib"] for d in data if k in d] for k in data[0]}
    spread = {k: max(v) - min(v) for k, v in peaks.items() if v}
    print("% peak MiB per kernel across repeats (should not depend on order): "
          + ", ".join(f"{k} {min(v):.1f}-{max(v):.1f}" for k, v in peaks.items()))
    if any(s > 50 for s in spread.values()):
        print("% WARNING: a kernel's peak memory changes with its position; check the hook-cleanup fix.")
    (root / "summary.json").write_text(json.dumps(out, indent=2))


def timed(root):
    """Paired rows from rep*/timed_metrics.json (requests timed without the profiler).
    Ratios are paired within each repeat (same process), then the median is taken."""
    reps = sorted(root.glob("rep*/timed_metrics.json"))
    if not reps:
        raise SystemExit(f"No rep*/timed_metrics.json under {root} (run the attention benchmark with --timed_batches)")
    raw = [json.loads(p.read_text()) for p in reps]
    mixed = {(r.get("skip_profile"), r.get("timed_batches")) for r in raw}
    if len(mixed) > 1 or not all(r.get("skip_profile") for r in raw):
        print(f"% WARNING: repeats differ in or lack skip_profile/timed_batches {sorted(map(str, mixed))}; "
              "repeats timed after a profiled phase show an order effect")
    data = [r["kernels"] for r in raw]
    print("% full-image ms/img by repeat, in run order (position:kernel=ms); "
          "a kernel that changes with its position points to an order effect")
    for p, r in zip(reps, raw):
        cells = [f"{i}:{k}={r['kernels'][k]['ms_per_image']:.1f}" for i, k in enumerate(r["order"])
                 if k in r["kernels"]]
        print(f"%   {p.parent.name}: " + "  ".join(cells))
    out = {"repeats": len(data), "pairs": "timed", "source": "timed_metrics.json"}
    print(f"% Timed pairs, batch {data[0][next(iter(data[0]))]['eval_bsz']}, {len(data)} repeats, "
          "medians of per-repeat values; requests timed without the profiler")
    for row, (ref, cand, labels) in TIMED_PAIRS.items():
        both = [d for d in data if ref in d and cand in d]
        if not both:
            print(f"% {row}: {ref} or {cand} missing in every repeat")
            continue
        med = lambda xs: statistics.median(list(xs))
        img = {k: med(d[k]["ms_per_image"] for d in both) for k in (ref, cand)}
        att = {k: med(d[k]["attn_ms_per_image"] for d in both) for k in (ref, cand)}
        img_red = [1 - d[cand]["ms_per_image"] / d[ref]["ms_per_image"] for d in both]
        att_sp = [d[ref]["attn_ms_per_image"] / d[cand]["attn_ms_per_image"] for d in both]
        out[row] = {"reference": ref, "candidate": cand,
                    "ref_ms_per_img": img[ref], "cand_ms_per_img": img[cand],
                    "full_image_reduction_median": med(img_red),
                    "full_image_reduction_per_repeat": [round(x, 4) for x in img_red],
                    "ref_attn_ms_per_img": att[ref], "cand_attn_ms_per_img": att[cand],
                    "attn_speedup_median": med(att_sp),
                    "attn_speedup_per_repeat": [round(x, 4) for x in att_sp]}
        print(f"% {row}: {labels[0]} -> {labels[1]} ({ref} -> {cand})")
        r = med(img_red)
        print(f"%   full image      {img[ref]:8.2f} -> {img[cand]:8.2f} ms/img, "
              f"{100 * abs(r):.1f}% {'lower' if r >= 0 else 'higher'} "
              f"(per-repeat reduction {100 * min(img_red):.1f} to {100 * max(img_red):.1f}%)")
        print(f"%   attention module {att[ref]:7.2f} -> {att[cand]:8.2f} ms/img, "
              f"{med(att_sp):.2f}x (range {min(att_sp):.2f}-{max(att_sp):.2f}x)")
    (root / "summary.json").write_text(json.dumps(out, indent=2))
