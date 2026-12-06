#!/usr/bin/env bash
# Reproduce Mind the Cache with one command.
#
#   ./reproduce.sh               any computer: verify the packaged measurements, recompute
#                                every published number and draw the charts
#   ./reproduce.sh --gpu         also download LPD-L and time released LPD, index-list writes,
#                                range writes and the three searched programs on this GPU
#   ./reproduce.sh --gpu --fid   also run the matched FID-50K comparison (100,000 images)
#
# Options:
#   --no-install   use the current Python environment instead of creating .venv
#   --out DIR      where to write everything (default: reproduction/<date-time>)
#   --help         show this message
#
# Nothing is overwritten: each run writes to a new folder.

set -euo pipefail
cd "$(dirname "$0")"

gpu=0 fid=0 install=1 out=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) gpu=1 ;;
        --fid) fid=1 ;;
        --no-install) install=0 ;;
        --out) out="${2:?--out needs a folder}"; shift ;;
        -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done
if [[ $fid -eq 1 && $gpu -eq 0 ]]; then
    echo "--fid needs --gpu" >&2
    exit 2
fi

out="${out:-reproduction/$(date +%Y%m%d-%H%M%S)}"
if [[ -e "$out" ]]; then
    echo "$out already exists; choose a new --out folder" >&2
    exit 2
fi

step() { printf '\n==> %s\n' "$*"; }

# 1. Python environment
python="${PYTHON:-python3}"
"$python" - <<'EOF' || { echo "Python 3.10 or later is required" >&2; exit 2; }
import sys
sys.exit(0 if sys.version_info >= (3, 10) else 1)
EOF
extras="plots"
[[ $gpu -eq 1 ]] && extras="plots,assets"
[[ $fid -eq 1 ]] && extras="plots,assets,quality"
if [[ $install -eq 1 ]]; then
    step "Installing mind-the-cache[$extras] into .venv"
    [[ -d .venv ]] || "$python" -m venv .venv
    python=".venv/bin/python"
    "$python" -m pip install --quiet --upgrade pip
    "$python" -m pip install --quiet ".[$extras]"
fi
mtc() { "$python" -m mind_the_cache "$@"; }
mkdir -p "$out"

# 2. Published results from the packaged measurements (no GPU needed)
step "Checking the packaged measurements"
mtc verify-results | tee "$out/verify.txt"

step "Recomputing every published comparison"
mtc results | tee "$out/results.txt"
mtc results --json > "$out/results.json"
"$python" - "$out" <<'EOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
groups = json.loads((out / "results.json").read_text())
titles = {"cache": "Cache writes", "readers": "Attention readers", "search": "Whole-program search",
          "transfer": "Other GPUs, batch 24"}
lines = ["| Comparison | Workload | Baseline | Candidate | Change |", "| :--- | :--- | ---: | ---: | ---: |"]
for key, title in titles.items():
    for row in groups.get(key, []):
        change = 100 * row["reduction"]
        change = f"{change:.1f}% less" if change >= 0 else f"{-change:.1f}% more"
        unit = row["unit"]
        lines.append(f"| **{title}:** {row['question']} | {row['workload']} | {row['baseline_value']:.2f} {unit} "
                     f"| {row['candidate_value']:.2f} {unit} | {change} |")
q = groups["quality"]
lines += ["", f"FID-50K: {q['fid']['baseline']:.4f} for released LPD and {q['fid']['contiguous']:.4f} for range "
              f"writes. All {q['feature_dimensions']:,} Inception features identical for all {q['images']:,} image "
              f"pairs: {'yes' if q['all_feature_rows_identical'] else 'no'}."]
(out / "results.md").write_text("\n".join(lines) + "\n")
EOF

step "Drawing the charts"
mtc plots --out "$out/figures"

if [[ $gpu -eq 0 ]]; then
    step "Done. Results are in $out"
    echo "Run ./reproduce.sh --gpu on a machine with an NVIDIA GPU to measure them again."
    exit 0
fi

# 3. New measurements on this GPU
step "Checking for a CUDA GPU"
"$python" - <<'EOF'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit("No CUDA GPU is visible to PyTorch; run without --gpu or fix the driver")
print(torch.cuda.get_device_name(0))
EOF

step "Downloading and verifying the checkpoint, tokenizer and decoding orders"
if [[ $fid -eq 1 ]]; then mtc prepare --with-fid-stats; else mtc prepare; fi

runs="$out/runs"
mkdir -p "$runs"
step "Timing released LPD, index-list writes and range writes, 20 steps"
mtc request --preset three-way --steps 20 --out "$runs/three-way-20.json"
step "The same comparison at 32 steps"
mtc request --preset three-way --steps 32 --out "$runs/three-way-32.json"
step "Timing the three searched programs against range writes"
mtc request --preset search --out "$runs/search.json"
if [[ $fid -eq 1 ]]; then
    step "Matched FID-50K for released LPD and range writes"
    mtc fid-pair --output "$runs/fid50k-pair"
fi

step "Summary of this machine's measurements"
"$python" - "$runs" <<'EOF' | tee "$out/gpu-summary.txt"
import json
import sys
from pathlib import Path

runs = Path(sys.argv[1])
names = {"released": "Released LPD", "HH-indexed": "Index-list writes", "HH-masked": "Range writes",
         "whole-41": "Searched program, seed 41", "whole-42": "Searched program, seed 42",
         "whole-43": "Searched program, seed 43"}
published = {("three-way-20", "released"): 242.49, ("three-way-20", "HH-indexed"): 194.31,
             ("three-way-20", "HH-masked"): 162.27, ("three-way-32", "released"): 372.13,
             ("three-way-32", "HH-masked"): 247.97}
for name in ("three-way-20", "three-way-32", "search"):
    record = json.loads((runs / f"{name}.json").read_text())
    medians = record.get("median_full_ms", {})
    base = medians.get("released")
    print(f"\n{name}  (median ms per image over all blocks; change is against released LPD)")
    for cell, ms in medians.items():
        change = f"{100 * (1 - ms / base):6.1f}% less" if base and cell != "released" else ""
        ref = published.get((name, cell))
        ref = f"published {ref:.2f}" if ref else ""
        print(f"  {names.get(cell, cell):<28} {ms:9.2f}  {change:<14} {ref}")
    for cell, reason in record.get("failures", {}).items():
        print(f"  {names.get(cell, cell):<28} failed: {reason}")
print("\nThese are new measurements on this GPU. Compare them with the published numbers;"
      "\ndo not pool the two sessions.")
EOF

step "Done. Results are in $out"
