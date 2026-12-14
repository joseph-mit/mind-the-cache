[Mind the Cache](../README.md) · [Experiments](experiments.md)

# From measurements to figures

Run `./reproduce.sh` from the repository root. The first check validates the
[cache, reader and search records](../src/mind_the_cache/results/data/).
The second verifies the [study files](../src/mind_the_cache/results/studies/) against
their SHA-256 digests. The script combines the tables in `results.md`. Keep
`results.json` and `studies.json` for further analysis.

## Why do the starting times differ?

The first two rows of `controls.csv` use the same seven timing rounds. In the first row we
change the whole cache. In the second we hold the buffers, masks and attention routine fixed
and change only the addresses sent to the writer. Both end at 162.27 ms.

| Experiment | Reference | Before (ms) | Change | After (ms) |
| :--- | :--- | ---: | :--- | ---: |
| Cache | Released LPD | 242.49 | Full redesign | 162.27 |
| Addressing | Reusable cache, list | 194.31 | Range only | 162.27 |
| Execution | Eager PyTorch | 223.37 | Prepare and replay | 58.66 |
| Step count | Released LPD | 216.98 | Revised cache | 154.45 |
| Attention | PyTorch, range writes | 199.10 | Fused kernel | 189.56 |

All entries measure one decoded image on H20 with 20 steps. The sweep over step counts used
30 rounds per schedule. The execution study paired separate processes. The attention study
kept the range writer and varied the reader. Use the reference from the same row when
computing a speedup. [Table source](../src/mind_the_cache/results/report.py)

## Which records support each comparison?

`table1.csv` collects nine results across the cache, replay, image quality, RandAR and
search experiments. `table4.csv` divides each extra setup cost by the measured saving
per request. Four H20 rows count single images. The two A100 estimates use a mix of
four batch sizes and round to the nearest hundred requests. `latency.csv` contains
the eight timing contrasts with their paired intervals.
File names below are relative to the two linked directories. Every timing comparison
uses records from the same experiment on both sides.

| Paper | Record | Calculation |
| :--- | :--- | :--- |
| Figure 1, Section 4 | `cache_requests.csv`, `cache_parity.csv`, `cache_runs.json` | Group by run and timing round, compare medians and resample paired rounds |
| Section 4, Appendix B | `fresh_processes.csv`, `layout_pairs.csv`, `h20_reuse_pairs.csv` | Within-process savings and the change in the layout gap across eight pairs |
| Figure 11 | `execution.csv`, `requests.csv` | Process medians, campaign intervals, sensitivity to dropping one campaign and setup costs |
| Figure 11 | `activity.npz`, `traces.csv` | Merge overlapping device events, count gaps and compute active fractions |
| Figure 6 | `schedules.json`, `schedule_blocks.csv`, `schedule_draws.csv` | Rebuild the attention counts, compare 30 paired timings and take quantiles of saved paired FID differences |
| Figure 4, Table 27 | `h20_layout.csv`, `cache_requests.csv`, `writer_matrix.csv` | Pair matching and mismatched orders in each round, then compare addressing at a fixed reader in 12 settings |
| Figure 7, Table 13 | `step_blocks.csv`, `step_quality.csv`, `step_pairs.json`, `step_digests.csv` | Recompute timing intervals, check matched outputs within each schedule and join the supplied FID contrasts |
| Table 14 | `search512.json` | Rank the screened schedules, apply each budget and look up independent confirmation |
| Table 15 | `variants.json` | Divide the indexed baseline mean by each implementation's mean for the same batch |
| Figure 5 | `reader_sweep.csv`, `projection_pair.csv` | Compare readers at each batch size, then hold the context projection fixed |
| Section 5, Appendix D | `tile_blocks.json` | Recompute the median paired saving across 11 blocks per shape and check the projection and attention heights |
| Figure 16 | `paired_grid.json` | Read the recorded token and pixel checks. Use [a GPU](experiments.md#check-the-image-grid) for a new comparison |
| Section 7 | `environments.json`, `paired_sample_agreement.csv`, `paired_outputs.npz` | Report the paired feature check and sample agreement |
| Section 8 | `search_runs.csv`, `search_heldout.csv`, `h20_search_frontier.csv`, `equal_budget.csv` | Check the selected programs, compare held-out medians and truncate each search at the enumeration deadline |
| Figure 10, Appendix G | `refinement_runs.csv`, `candidates.json`, `source_changes.json`, `confirmation.csv` | Reconstruct each program, verify the winner, pair fresh timings and count later proposals that passed |
| Appendix G | `feedback_runs.csv`, `matched_trials.csv`, `matched_timing.csv`, `transfer_checks.json` | Compare timing feedback at equal numbers of valid choices and inspect fallback rules |
| Section 10 | `reader_transfer_batch16.csv`, `reader_transfer_batch24.csv`, `scaling.csv` | Compare the two custom readers across devices and tabulate native model timings |
| Section 10, Appendix F.1.1 | `a100_reader_selection.csv`, `a100_tuning.json` | Average four per-request savings, compare with the reported PyTorch contrast and divide tuning time by each saving |
| Section 10, Appendix F | `randar.csv`, `randar_quality.json`, `randar_saved_key.csv` | Recompute latencies from 72 rounds per batch, read quality and memory summaries and measure the effect of restoring earlier keys |

The remaining CSVs preserve narrower measurements, including layer counters, layout
probes, fresh runs, the effect of individual program edits and the L40S decoding clock.
`illustration.json` contains the group sizes and spatial permutation behind the overview.
The [comparison code](../src/mind_the_cache/results/comparisons.py) writes four additional tables.

| File | What a row represents |
| :--- | :--- |
| `sampling.csv` | One of nine implementations at batch 1 or 64. The timer covers the 32-step sampling loop at guidance 5.4. |
| `writers.csv` | One reader at a fixed batch size and step count. Source times are rounded to hundredths of a millisecond. |
| `step_pairs.csv` | One of 28 comparisons between the eight combinations of step count and implementation at guidance 4.8. |
| `schedule_search.csv` | The choice of one policy under one deadline at 512 pixels, including decisions where no schedule qualified. |

The [final study records](../src/mind_the_cache/results/studies/step_pairs.json)
include the hashes of the source reports. For a fixed schedule, the two implementations
used identical image IDs and orders. Each entry in [the hash table](../src/mind_the_cache/results/studies/step_digests.csv)
compares 100 token grids and 100 sets of classifier features. The CPU run checks that the
two digests for each quantity agree and that the chunks cover every image once.

## Independent observations

**Timing rounds.** All implementations within a round use common inputs. For an interval,
resample the whole round. Independent resampling of the columns would discard the pairing.

**Processes.** Thirty requests in a process share setup and runtime state. The replay
analysis reduces each process to one median and pairs the six modes within a campaign.
There are six campaigns. Resampling all six together gives 6⁶ possible ordered draws.
The analysis checks that each mode occupies each launch position once and that the same
input and random seed reach every mode in a given block. The six rows in
`studies.json` under `execution.stages` separate the time saved by preparation from
the time saved by replay.

**Images.** Fréchet Inception Distance (FID) uses the mean and covariance of features
from an image classifier. The archive includes paired resampling differences for the
two schedule comparisons and summary statistics for the other quality tests, including the 28 paired intervals in `step_pairs.csv`.
Individual image feature matrices are required to fit new quality intervals.
The [GPU commands](experiments.md) regenerate features for the supported workloads.

## Rebuild individual outputs

After the default run, activate the environment in the same checkout.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
python -m mind_the_cache verify-results
python -m mind_the_cache results
python -m mind_the_cache.results.studies --out runs/analysis
python -m mind_the_cache.results.figures --out runs/figures --formats pdf svg
python -m mind_the_cache.results.web --data runs/analysis/studies.json --out runs/figures/web
```

Open a figure by selecting its filename below. The PDF and SVG versions share a filename stem.

| Figure file | Comparison | Source |
| :--- | :--- | :--- |
| [`cache_write`](figures/cache_write.svg) | 1 · From scattered positions to one range | Photo sequence, released order and seven matched rounds |
| [`overview`](figures/overview.svg) | 2 · One patch across two steps | Spatial permutation, group sizes, process medians |
| [`paths`](figures/paths.svg) | 3 · Attention visibility and temporary rows | Schematic for the [mask example](masks-and-fusion.md) |
| [`matched_schedules`](figures/matched_schedules.svg) | 4 · Reading and writing in the same order | Three-round medians and seven paired rounds at each step count |
| [`reader_batch`](figures/reader_batch.svg) | 5 · Reader performance by batch | 49 timing rounds, shared batch sizes and per-image medians |
| [`panels/tile_boundary`](figures/panels/tile_boundary.svg) | 5 · Packing across the tile boundary | Twelve layer shapes, 11 paired blocks each |
| [`regroup`](figures/regroup.svg) | 6 · Change in context | Prefix lengths of both partitions |
| [`step_budget`](figures/step_budget.svg) | 7 · Steps, latency and FID | 30 paired timing rounds per schedule and paired FID intervals |
| [`figure6_golden_retriever`](figures/figure6_golden_retriever.svg) | 8 · When token sequences diverge | All four saved outputs and nine comparisons over three inputs |
| [`randar_saved_key`](figures/randar_saved_key.svg) | 9 · Full and selective fusion | H20 prediction errors and 72 timing rounds per batch |
| [`program_edits`](figures/program_edits.svg) | 10 · Time saved by each edit | H20 search events, H20 ranges and L40S ablations of the same programs |
| [`panels/feedback`](figures/panels/feedback.svg) | 10 · Later proposals passing validation | Three feedback conditions for two proposal models |
| [`replay`](figures/replay.svg) | 11 · Device activity and unprofiled latency | 18 profiled requests and 36 process medians |
| [`reader_transfer`](figures/reader_transfer.svg) | 12 · Changing the GPU or model | Per-reader timings from H20 and two A100 variants |
| [`panels/cache_visits`](figures/panels/cache_visits.svg) | Appendix A · Reuse across steps | Group sizes and the number of rows already stored at the start of each step |

The numbered figures are written as PDF and SVG. The tiger is a photograph used to
illustrate the prediction order. The dog images are actual generations. The maps in
Figure 8 preserve the recorded spatial disagreements. Rebuilding that figure uses the
saved maps and images. The [source records](../src/mind_the_cache/results/studies/) include the step of first divergence and final token agreement for three inputs.

The tile and feedback panels accompany Figures 5 and 10. The cache reuse example appears in Appendix A.
The [web graphics](figures/web/) use the same measurements with larger type and
direct labels for GitHub. The wrapper also draws `request_times.svg`, `readers_by_batch.svg`, [`payback.svg`](figures/payback.svg)
and [`request_costs.svg`](figures/request_costs.svg).
The [setup calculation](../src/mind_the_cache/results/README.md#when-does-replay-pay-for-itself)
uses the six campaign medians and shows how many runs favor replay after setup.

[Integrity checks](../src/mind_the_cache/results/integrity.py) · [Study analysis](../src/mind_the_cache/results/studies.py) · [Figure source](../src/mind_the_cache/results/figures.py) · [Tests](../tests/test_studies.py)
