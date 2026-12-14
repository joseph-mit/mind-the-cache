[Mind the Cache](../README.md) · [Tutorial](tutorial.md) · [Data guide](reproduce.md)

# Experiments

A GPU can spend time computing attention, moving data, or waiting for the next instruction.
Each experiment changes one of these costs. The timings include the decoder that turns tokens
into pixels unless the experiment times the sampling loop, one layer or one operation separately.

| Question | Paper | From the repository root |
| :--- | :--- | :--- |
| How much does addressing cost? | Section 4, Appendix B | `./reproduce.sh --gpu` |
| What does replay save after preparation? | Section 9, Appendix C | `./reproduce.sh --graphs` |
| Does replay return the same tokens and pixels? | Additional check | [`./reproduce.sh --check-replay 8`](#compare-eager-and-replayed-images) |
| What fills the gaps between kernels? | Figure 11 | `./reproduce.sh --profile` |
| Can equal attention counts give different images? | Section 6, Appendix A | `./reproduce.sh --regroup --fid` |
| Do extra steps buy better images? | Figure 7, Appendix C | `./reproduce.sh --steps --fid` |
| Which schedules fit a tighter deadline? | Table 14 | [Repeat the 512-pixel search](#schedule-search-at-512-pixels) |
| When does fusion help? | Sections 5 and 7, Appendices D–E | `./reproduce.sh --readers` |
| Does packing help across the 32-row boundary? | Section 5, Appendix D | [`./reproduce.sh --tiles`](#measure-one-layer) |
| Do the two writers return identical images? | Figure 16 | [`./reproduce.sh --grid`](#check-the-image-grid) |
| Which edits transfer to new inputs? | Section 8, Appendix G | [Run selected programs](search.md#run-them) |
| Does a kernel transfer to another generator? | Section 10, Appendix F | [Native LPD and RandAR](#other-models) |

Collect the five timing studies, tile sweep and image check together on a suitable GPU.

```bash
./reproduce.sh --gpu --graphs --readers --regroup --steps --tiles --grid
```

The script sets up one environment, verifies the assets and writes the new measurements
to separate subdirectories of `runs/` inside the output folder. The individual options above
run the studies separately. Profiling and full image-quality tests have their own switches.

## Before starting

To analyze the recorded measurements, run `./reproduce.sh`. It writes `controls.csv`, `results.md`, `results.json`,
`studies.md`, `studies.json`, the verification log and figures under `reproduction/`.
The [data guide](reproduce.md) lists the records used for each result.

To collect new observations, use a Linux host with Bash, Python 3.10 or later, a CUDA-enabled
PyTorch installation and a bfloat16-capable NVIDIA GPU. Triton runs the custom kernels.
The wrapper installs the required extras into `.venv`. To use a provisioned environment,
activate it, install the extras below and add `--no-install` to the wrapper commands.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m pip install ".[plots,assets,schedules,quality]"
mind-the-cache prepare
```

`prepare` verifies the model weights, tokenizer and two released order files. The default cache
is `~/.cache/mind-the-cache`. Set `MIND_THE_CACHE_HOME` before preparation to choose another disk.
The wrapper accepts `--out DIR` for a new results directory. Each invocation first reconstructs
the reference tables, then writes new measurements under `DIR/runs/`. For a fresh GPU run,
compare alternatives within the new session.

## Cache writes

```bash
./reproduce.sh --gpu --out reproduction/cache
```

Read `gpu-summary.txt` alongside `runs/three-way-20.json`. All three implementations draw the
same image class in the same spatial order. The two reusable caches use identical masks, buffers
and attention. The indexed writer specifies every destination separately. The range writer gives
the start and stop addresses of each slice.

![Cache diagrams showing the two ways to address rows 8 through 11](figures/tile-cache.svg)

Each timing round uses a shuffled order. The 32-step confirmation uses the same guidance of
4.8 as the 20-step run. The last request set times the three selected programs.
[Protocols](protocols.md#time-complete-requests) gives the numerical tolerances and the exact
timing boundary.

Add `--fid` to generate 50,000 images with each of two writers. This experiment uses batch 16
and joins the context and temporary rows in one contiguous write. The isolated timing control
uses batch one and separate writes for the two groups. The quality comparison checks the
result of image generation for those two paths.

## Sampler replay

The prediction schedule fixes every step size. We can precompute offsets and masks, allocate
the buffers once, and record the sequence of GPU operations in CUDA Graphs. Each request still
provides its own class, spatial order and random draws.

![Profiled GPU activity and process medians from separate unprofiled runs](figures/replay.svg)

The [break-even chart](figures/payback.svg) estimates total time from setup and the median
latency after warmup. At four images, step replay took less estimated time than eager PyTorch
in four of six campaigns. At six images it did so in all six.

For a short check with six processes, run the following after preparation.

```bash
python -m mind_the_cache.benchmarks.extended.launch graphs --pilot --out runs/graph-pilot
```

For the full study, choose either command below. The second includes the first and requires
the `nsys` command from NVIDIA Nsight Systems.

```bash
./reproduce.sh --graphs
./reproduce.sh --profile
```

- **Execution.** Each of six campaigns launches one fresh process per mode. A rotation places
  every mode in each launch position once. Every process warms up five times and times 30
  requests, alternating two class and spatial-order pairs. Each process gets its own compiler cache.
- **Controls.** Eager PyTorch runs with the weight cache on and off. Preparation uses fixed
  buffers. Step replay records initialization, the 20 sampling steps and the return to spatial
  order separately. A single graph records the whole sampler. The last mode uses TorchInductor.
  All modes run the same decoder inside the timed request.
- **Checks.** A free draw tests token agreement. Replaying fixed token histories lets us compare
  a score or cache entry before a different draw affects later steps. The compiled sampler
  met the bfloat16 error limit but differed from the reference under stricter tolerances.
- **Uncertainty.** The 30 requests share process state. We take their median, then resample
  the six campaigns together across modes. The script enumerates all 46,656 ordered resamples.
  Ratios divide the two medians. Time saved is the median of the within-campaign differences.
- **Setup.** At six requests the estimated total time for step replay was lower than preparation
  alone in four campaigns. At eight it was lower in all six. These estimates add setup to
  the number of requests multiplied by warm latency.

Look under `runs/graphs/` for `launch_protocol.json`, `timing_summary.csv`, `amortization.csv`,
`summary.json` and per-process logs. Profiling traces are collected separately because tracing
affects dispatch. The active fraction counts the union of kernel, copy and memory-set intervals.

### Compare eager and replayed images

The timing experiment checks one free draw per process and replays fixed token histories.
To compare more draws on your GPU, run a separate test.

```bash
./reproduce.sh --check-replay 8 --out reproduction/replay-check
```

The command starts two fresh processes. One uses eager PyTorch with weight caching, the
other replays the 20 prepared steps. Both run their usual checks, two warmups and two short
timing requests. They then generate one image at a time, using identical classes, spatial
orders and random seeds. The extra draws are outside the timers.

Choose 1 to 50,000 pairs. Each pair uses its own order from the released file. A full cycle
of 1,000 pairs visits every ImageNet class once. Eight pairs generate 16 images in addition
to the startup checks. Larger runs scale with the number of pairs.

Look in `reproduction/replay-check/runs/check-replay/`.

| File | Contents |
| :--- | :--- |
| `ordinary_normal.json`, `step_graph.json` | Software, device, input and code digests, checks, and a record for each sample |
| `comparison.json` | Counts of matching token sequences and matching 8-bit images, with order IDs for every difference |
| `ordinary_normal.log`, `step_graph.log` | Per-process diagnostics |

The [comparison](../src/mind_the_cache/benchmarks/extended/replay_check.py) verifies the inputs
and compares SHA-256 digests of the 256 tokens in spatial order and the decoded RGB bytes.
If either differs, the command saves the comparison and exits with an error. A token difference
can arise from a small change in a sampling probability. The separate pixel check shows whether
the decoded image changed. For distributional quality, see the [paired FID experiments](#cache-writes).

## Group boundaries

Consider the fifth position in a fixed prediction order. If the first two groups contain
two and three positions, that fifth prediction can use the first two sampled tokens.
With group sizes three and two, it can use the first three. Moving a boundary changes the
available information even when the spatial order is identical.

![The highlighted patch can see 162 or 179 earlier patches. Across the whole image, 109 positions see more, 104 see fewer and 43 see the same context.](figures/regroup.svg)

The main experiment exchanges two runs of eight groups with identical neighboring sizes.
Both schedules allow 64,969 attention pairs out of 68,426. They also have the same 30,738 links
from predictions to previous image tokens. Of these links, 645 change. The affected predictions
include 109 with more earlier tokens and 104 with fewer.

```bash
./reproduce.sh --regroup          # 30 paired timing rounds
./reproduce.sh --regroup --fid    # also compare image quality
```

The second command pairs outputs by class, spatial order and sampling seed. Fréchet Inception
Distance (FID) compares generated and reference images using features from a classifier. Lower
is better. The timing interval spans zero. The quality interval lies above zero when the
larger groups come first. This contrast compares two constructed orders.

A separate 512-pixel test fixes the first 32 groups, then distributes the remaining 512
positions over 16 groups. For the full comparison supply the native checkpoint, the 48-step
order file, the tokenizer and the matching image statistics.

```bash
python -m mind_the_cache.benchmarks.extended.schedules \
  --only resolution512 --checkpoint-512 "$LPD_L_512" --orders-512 "$ORDERS_512" \
  --tokenizer "$VQ" --stats-512 "$STATS_512" --out runs/tail
```

Use `--timing-only` in place of `--stats-512 "$STATS_512"` for latency. Use `--plan-only` to inspect the configurations and counts on a CPU before launching a run.

## Step budget

The revised cache took **154.45 ms** for 20 steps. Released LPD took **173.80 ms** for 16.
The extra four steps lowered Fréchet Inception Distance (FID) from 2.5606 to 2.3613.
At the original 20-step budget of 216.98 ms, even 24 steps fit. The estimated FID at
24 steps was slightly higher than at 20. We disabled graph replay for every timing run.

![Our cache allows 20 steps in less time than released LPD takes for 16. The markers show 30 timing rounds per setting and 50,000 images per FID.](figures/step_budget.svg)

```bash
./reproduce.sh --steps
./reproduce.sh --steps --fid
```

Both commands use guidance 4.8 for 16, 20, 24 and 32 steps and repeat 32-step timing at
5.4. The wrapper checks the released spatial orders at 20 and 32 steps and generates the
other two sets. Quality runs at 4.8 retain feature and token files for paired analysis.
Budget disk space for eight sets of 50,000 feature vectors with 2,048 entries each.

**Check the fixed schedules first.** For each step count, released LPD and our cache
used the same classes, patch orders and sampling seeds. Across the four schedules every
token grid matched, as did every image feature vector. The CPU analysis checks the
paired hashes for all 2,000 chunks of 100 images and reports the 28 comparisons
between the eight implementations and step counts in `step_pairs.csv`.

**Compare different schedules next.** The 20-step result improves on 16 by 0.1993 FID
points (paired 95% interval 0.1407–0.2572). The change from 20 to 24 was +0.0121
[−0.0431, +0.0670]. The intervals use 1,000 paired resamples of image IDs. The
[records](reproduce.md#which-records-support-each-comparison) include the resulting intervals.
Fitting a new interval requires the feature vectors from a quality run.

## Schedule search at 512 pixels

The [tail comparison](#group-boundaries) fixes the first 32 groups. This experiment
also permits changes to earlier groups. It holds the direct reader fixed and asks
which of 48 schedules can meet a given limit on time per image. With the experiment
dependencies installed, inspect the plan on a CPU or run it on an H20 with the native
512-pixel LPD-L checkpoint, tokenizer and matching reference statistics.

```bash
python -m mind_the_cache.benchmarks.extended.schedules --only search --plan-only --out runs/plan512

python -m mind_the_cache.benchmarks.extended.schedules \
  --only search --checkpoint-512 "$LPD_L_512" --tokenizer "$VQ" \
  --stats-512 "$STATS_512" --out runs/search512
```

The search measures the time for each group shape and adds those times to estimate
each schedule's cost. It screens ten candidates on 1,000 images each, fixes the
selection for each budget and tests the three distinct selections on 50,000 fresh
images each. Screening took 1.99 hours on the original H20, and the full experiment
took 25.63 hours. Use `--timing-only` to skip quality evaluation.

For a CPU reconstruction, `./reproduce.sh` applies the same selection logic to
[the saved measurements](../src/mind_the_cache/results/studies/search512.json).
Inspect `schedule_search.csv` for all four policies at each budget. Deadlines use the
reference's **screening** time of 559.92 ms. The 40-step schedule met the tightest
deadline (503.93 ms) in confirmation, at 471.69 ms. Its FID rose to 4.2417 from
2.5885 for the 48-step reference. The timing model ranked 43 of the 45 pairs of
screened candidates correctly.

## Attention readers

```bash
./reproduce.sh --readers
```

The wrapper replays fixed tokens at batch sizes 1, 16, 24, 32, 40, 48 and 64 before timing
each reader. The largest batch includes two guidance branches per image. To run a smaller
subset or isolate the projection, see the [reader protocol](protocols.md#reader-sweep).

[How the kernels work](masks-and-fusion.md) · [Reader benchmark](../src/mind_the_cache/benchmarks/readers.py)

## Measure one layer

```bash
./reproduce.sh --tiles
```

This run needs a CUDA GPU and Triton. It uses synthetic inputs, so it skips the
checkpoint download when run alone. The [driver](../src/mind_the_cache/benchmarks/extended/tiles.py)
times one attention layer on 12 shapes. The batch sizes are 16, 24 and 32 images.
For each size, 20 position markers share the step with 11, 12, 13 or 20 context rows.
Classifier-free guidance evaluates two streams per image.

Before timing, the driver requires identical committed keys and values and a relative
output error of at most 0.005 in the Euclidean norm. Each implementation gets 12 warmups.
Each of 11 blocks shuffles the two versions and times 32 calls per version. The files in
`runs/tiles/` give the block times in microseconds, the resources used by each kernel and the median
percentage saved by packing. A negative saving means the packed version took longer.

To profile a single variant, use the GPU environment from the wrapper and select the
`measure` range in NVIDIA Nsight Compute. Repeat with `--profile current` and a fresh
output directory for the original kernel.

```bash
.venv/bin/python -m mind_the_cache.benchmarks.extended.tiles \
  --batch 24 --rows 33 --profile compact --out runs/packed-33
```

[Interpret the counters](masks-and-fusion.md#the-32-row-boundary) · [Projection kernel](../src/mind_the_cache/benchmarks/extended/tile_kernel.py)

## Check the image grid

```bash
./reproduce.sh --grid
```

This compares indexed and consecutive writes on the [16 selected classes](../src/mind_the_cache/results/studies/paired_grid.json),
beginning with a golden retriever. Each writer uses the first 16 position orders, in two
batches of eight, with 20 steps and guidance 4.8. Independent random streams give each
image the same draws under both implementations.

The [driver](../src/mind_the_cache/benchmarks/extended/grid.py) checks all 4,096 token
IDs and every decoded RGB value. A disagreement stops the run and identifies the images
that differ. On success, `runs/grid/` contains `tokens.npy`, `grid.png` and `verification.json`.
The original run reported a SHA-256 prefix of `383f073cbe2d` for the uncompressed pixel
arrays in image order. The script reports agreement between writers and agreement with
that archived prefix separately. The PNG file has its own encoding and checksum.

## Other models

These experiments require additional model files. The timing records and quality summaries
are included in the default CPU analysis.

**Native LPD checkpoints.** Set `LPD_L_256`, `LPD_XL_256`, `LPD_L_512` and `LPD_XL_512` to
the four [LPD checkpoint](https://github.com/mit-han-lab/lpd) paths, and `VQ` to the LlamaGen
tokenizer checkpoint. Each run checks the positional embedding size against its native grid.

```bash
python -m pip install ".[transfer]"
python -m mind_the_cache.benchmarks.extended.transfer --tasks lpd_scale \
  --lpd_l_256_ckpt "$LPD_L_256" --lpd_xl_256_ckpt "$LPD_XL_256" \
  --lpd_l_512_ckpt "$LPD_L_512" --lpd_xl_512_ckpt "$LPD_XL_512" \
  --vqgan_path "$VQ" --output_dir runs/native
```

The six implementations run at batches 1 and 16, using 20 steps at 256 pixels and 48 at
512 pixels. These short comparisons use random permutations. Use the reader sweep above
for the seven-round test on LPD orders.

**RandAR.** This generator uses position instructions to draw patches in arbitrary orders.
Some instructions survive across steps. Selective fusion keeps the original calculation
for rows that will be read again. Full fusion computes those rows inside the kernel too.

Use the [upstream checkout](https://github.com/ziqipang/RandAR) below with its model
dependencies. Set `RANDAR_L` to the RandAR-L 0.3B LlamaGen weights, `VQ` to the corresponding
tokenizer weights and `STATS_256` to `adm_in256_stats.npz`.

```bash
git clone https://github.com/ziqipang/RandAR.git ../RandAR
git -C ../RandAR checkout d374a721cfac8a42d8e11ee9a0c7ed967621aebf
export RANDAR_ROOT="$(cd ../RandAR && pwd)"
python -m pip install ".[transfer]"
python -m mind_the_cache.benchmarks.extended.transfer \
  --tasks randar_fid_and_selective --batch 24 --randar_ckpt "$RANDAR_L" \
  --randar_vq_ckpt "$VQ" --fid_stats_file "$STATS_256" \
  --output_dir runs/randar24
```

This launches the full H20 protocol with 88 steps, guidance from 1.0 to 4.0 and 50,000
images per implementation. To check the integration first, add `--pilot` and use a separate
output directory. For the other reported batch, specify `--batch 16`. The published H20
timings use 72 rounds per batch. Each of the 24 possible reader orders occurs three times.
The A100 diagnostic used a different guidance endpoint and is reported separately in Appendix F.

**GPU memory.** In the [quality records](../src/mind_the_cache/results/studies/randar_quality.json),
`stream_timing` reports the peak allocation during sampling, decoding and feature extraction.
The logger divides the byte count by 1,048,576, so the unit is MiB. The throughput field times
sampling alone. The separate [72-round timing records](../src/mind_the_cache/results/studies/randar.csv)
include both sampler and decoded times.

| Images per batch | Released RandAR | Direct | Full fusion | Selective fusion | Peak reduction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 6,868 MiB | 5,309 MiB | 5,309 MiB | 5,309 MiB | 22.7% |
| 24 | 9,714 MiB | 7,374 MiB | 7,374 MiB | 7,374 MiB | 24.1% |

The three custom readers reached the same peak at each size. Their speeds differed.
At batch 24, full fusion took 49.81 ms per decoded image and selective fusion took 84.56 ms.

[Data and checksums](reproduce.md) · [Technical protocols](protocols.md) · [Project home](../README.md)
