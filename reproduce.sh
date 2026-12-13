#!/usr/bin/env bash
# Reproduce Mind the Cache
#
#   ./reproduce.sh                  verify records and regenerate tables and figures
#   ./reproduce.sh --gpu            time cache writes and the three search winners
#   ./reproduce.sh --gpu --fid      add the paired 50,000-image quality comparison
#   ./reproduce.sh --graphs         time six sampler execution modes in fresh processes
#   ./reproduce.sh --profile        add Nsight Systems traces to --graphs
#   ./reproduce.sh --readers        check and time three readers at seven batch sizes
#   ./reproduce.sh --regroup        compare the two schedules with equal attention counts
#   ./reproduce.sh --steps          measure 16, 20, 24 and 32 steps
#
# GPU experiments can be combined. --fid adds quality tests to --gpu, --regroup
# and --steps. Each requested study uses its own output directory.
#   --no-install   use the current Python environment
#   --out DIR      write to a new directory (default: reproduction/<date-time>)
#   --help         show this message

set -euo pipefail
cd "$(dirname "$0")"
gpu=0 fid=0 graphs=0 profile=0 readers=0 regroup=0 steps=0 install=1 out=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) gpu=1 ;;
        --graphs) graphs=1 ;;
        --profile) graphs=1; profile=1 ;;
        --readers) readers=1 ;;
        --regroup) regroup=1 ;;
        --steps) steps=1 ;;
        --fid) fid=1 ;;
        --no-install) install=0 ;;
        --out) out="${2:?--out needs a folder}"; shift ;;
        -h|--help) sed -n '2,17p' "$0" | sed -e 's/^# //;s/^#$//'; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done
measure=$((gpu + graphs + readers + regroup + steps))
if (( fid && ! (gpu || regroup || steps) )); then
    echo "--fid needs --gpu, --regroup or --steps" >&2
    exit 2
fi
if (( profile )) && ! command -v nsys >/dev/null; then
    echo "Install Nsight Systems for --profile, or use --graphs to collect timings." >&2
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
[[ $measure -gt 0 ]] && extras="plots,assets"
if (( regroup || steps )); then extras="plots,assets,schedules"; fi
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

"$python" -m mind_the_cache.results.studies --out "$out" | tee -a "$out/verify.txt"

step "Recomputing the paired timing comparisons"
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

printf '\n' >> "$out/results.md"
cat "$out/studies.md" >> "$out/results.md"
step "Drawing the charts"
mtc plots --out "$out/figures"

"$python" -m mind_the_cache.results.figures --out "$out/figures"
cat "$out/studies.md"

if [[ $measure -eq 0 ]]; then
    step "Done. Results are in $out"
    echo "Open $out/results.md for the tables and $out/figures for the plots."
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
launch() { "$python" -m mind_the_cache.benchmarks.extended.launch "$@"; }
if (( graphs )); then
    step "Timing the sampler in 36 processes"
    extra=()
    if (( profile )); then extra+=(--profile); fi
    launch graphs --out "$runs/graphs" "${extra[@]}"
fi
if (( readers )); then
    step "Checking and timing attention readers"
    launch readers --out "$runs/readers"
fi
extra=()
if (( fid )); then extra+=(--fid); fi
if (( regroup )); then
    step "Exchanging groups at fixed pair counts"
    launch regroup --out "$runs/regroup" "${extra[@]}"
fi
if (( steps )); then
    step "Timing the four step counts"
    launch steps --out "$runs/steps" "${extra[@]}"
fi
if (( ! gpu )); then
    step "Done. Results are in $out"
    exit 0
fi
step "Timing released LPD, index-list writes and range writes, 20 steps"
mtc request --preset three-way --steps 20 --cfg 4.8 --seed 41 --out "$runs/three-way-20.json"
step "The same comparison at 32 steps"
mtc request --preset three-way --steps 32 --cfg 4.8 --seed 1041 --out "$runs/three-way-32.json"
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
      "\neach session has its own controls.")
EOF

step "Done. Results are in $out"
