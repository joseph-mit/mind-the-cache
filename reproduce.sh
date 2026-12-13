#!/usr/bin/env bash
# Reproduce Mind the Cache
#
#   ./reproduce.sh                  verify records and regenerate tables and figures
#   ./reproduce.sh --gpu            time cache writes and the three search winners
#   ./reproduce.sh --gpu --fid      add the paired 50,000-image quality comparison
#   ./reproduce.sh --graphs         time six sampler execution modes in fresh processes
#   ./reproduce.sh --check-replay N   compare eager and replay tokens and pixels for N images
#   ./reproduce.sh --profile        add Nsight Systems traces to --graphs
#   ./reproduce.sh --readers        check and time three readers at seven batch sizes
#   ./reproduce.sh --regroup        compare the two schedules with equal attention counts
#   ./reproduce.sh --tiles          measure one layer at 31, 32, 33 and 40 active rows
#   ./reproduce.sh --grid           compare the 16 paired token grids and decoded images
#   ./reproduce.sh --steps          measure 16, 20, 24 and 32 steps
#
# GPU experiments can be combined. --fid adds quality tests to --gpu, --regroup
# and --steps. Each requested study uses its own output directory.
#   --no-install   use the current Python environment
#   --out DIR      write to a new directory (default: reproduction/<date-time>)
#   --help         show this message

set -euo pipefail
cd "$(dirname "$0")"
pairs=0 gpu=0 fid=0 graphs=0 profile=0 tiles=0 grid=0 readers=0 regroup=0 steps=0 install=1 out=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) gpu=1 ;;
        --graphs) graphs=1 ;;
        --check-replay)
            if ! [[ ${2:-} =~ ^[1-9][0-9]{0,4}$ ]] || (( $2 > 50000 )); then
                echo "--check-replay needs an integer from 1 to 50000" >&2
                exit 2
            fi
            pairs="$2"; shift ;;
        --profile) graphs=1; profile=1 ;;
        --tiles) tiles=1 ;;
        --grid) grid=1 ;;
        --readers) readers=1 ;;
        --regroup) regroup=1 ;;
        --steps) steps=1 ;;
        --fid) fid=1 ;;
        --no-install) install=0 ;;
        --out) out="${2:?--out needs a folder}"; shift ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed -e 's/^# //;s/^#$//'; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done
measure=$((gpu + graphs + readers + regroup + steps + pairs + tiles + grid))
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
    step "Preparing the Python environment in .venv"
    [[ -d .venv ]] || "$python" -m venv .venv
    python=".venv/bin/python"
    "$python" -m pip install --quiet --upgrade pip
    if (( measure )); then
        "$python" -m pip install --quiet ".[$extras]"
    else
        # The analysis runs directly from src. Avoid downloading PyTorch or CUDA on a CPU.
        "$python" -m pip install --quiet "numpy>=1.24" "matplotlib>=3.7" "pillow>=9"
    fi
fi
# Always analyze this checkout, including with an existing environment.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mtc() { "$python" -m mind_the_cache "$@"; }
mkdir -p "$out"

# 2. Published results from the packaged measurements (no GPU needed)
step "Checking the packaged measurements"
mtc verify-results | tee "$out/verify.txt"

"$python" -m mind_the_cache.results.studies --out "$out" | tee -a "$out/verify.txt"

step "Recomputing the paired timing comparisons"
mtc results | tee "$out/results.txt"
mtc results --json > "$out/results.json"
"$python" -m mind_the_cache.results.report --out "$out"

step "Drawing the charts"
mtc plots --out "$out/figures"

"$python" -m mind_the_cache.results.figures --out "$out/figures"
"$python" -m mind_the_cache.results.web --data "$out/studies.json" --out "$out/figures/web"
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
    sys.exit("No CUDA GPU is visible to PyTorch. Run ./reproduce.sh without GPU options to rebuild the saved results.")
if torch.cuda.device_count() != 1 or torch.version.hip is not None or not torch.cuda.is_bf16_supported():
    sys.exit("Expose one NVIDIA GPU with bfloat16 support, for example with CUDA_VISIBLE_DEVICES=0.")
print(torch.cuda.get_device_name(0))
EOF

runs="$out/runs"
mkdir -p "$runs"
if (( tiles )); then
    step "Timing the marker projection on both sides of the 32-row boundary"
    "$python" -m mind_the_cache.benchmarks.extended.tiles --out "$runs/tiles"
    if (( measure == 1 )); then
        step "Done. Results are in $out"
        exit 0
    fi
fi
step "Downloading and verifying the checkpoint, tokenizer and decoding orders"
if [[ $fid -eq 1 ]]; then mtc prepare --with-fid-stats; else mtc prepare; fi
if (( grid )); then
    step "Matching the tokens and pixels in the 16-image grid"
    "$python" -m mind_the_cache.benchmarks.extended.grid --out "$runs/grid"
fi
launch() { "$python" -m mind_the_cache.benchmarks.extended.launch "$@"; }
if (( pairs )); then
    step "Checking tokens and decoded pixels for $pairs paired images"
    launch check-replay --pairs "$pairs" --out "$runs/check-replay"
fi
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
mtc request --require-all --preset three-way --steps 20 --cfg 4.8 --seed 41 --out "$runs/three-way-20.json"
step "The same comparison at 32 steps"
mtc request --require-all --preset three-way --steps 32 --cfg 4.8 --seed 1041 --out "$runs/three-way-32.json"
step "Timing the three searched programs against range writes"
mtc request --require-all --preset search --out "$runs/search.json"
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
    control = "HH-masked" if name == "search" else "released"
    base = medians[control]
    print(f"\n{name}  (median ms per image over all blocks; change is against {names[control]})")
    for cell, ms in medians.items():
        saving = 100 * (1 - ms / base)
        change = f"{abs(saving):6.1f}% {'less' if saving >= 0 else 'more'}" if cell != control else ""
        ref = published.get((name, cell))
        ref = f"published {ref:.2f}" if ref else ""
        print(f"  {names.get(cell, cell):<28} {ms:9.2f}  {change:<14} {ref}")
    for cell, reason in record.get("failures", {}).items():
        print(f"  {names.get(cell, cell):<28} failed: {reason}")
print("\nThese are new measurements on this GPU. Compare them with the published numbers;"
      "\neach session has its own controls.")
EOF

step "Done. Results are in $out"
