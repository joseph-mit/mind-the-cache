# Reproduction map

`./reproduce.sh` at the top of the repository runs the offline column below in one go.
`./reproduce.sh --gpu` adds the three-way and search timings, and `--fid` adds the FID-50K pair.

Each published result has stored observations in `src/mind_the_cache/results/data/`, an
offline command that recomputes it, and a GPU command that measures it again.

| Result | Data | Offline | GPU command | Published hardware |
| --- | --- | --- | --- | --- |
| Released LPD vs range writes, 33.1% | `cache_requests.csv` | `mind-the-cache results` | `mind-the-cache request` | one H20 |
| Index lists vs ranges, 16.5%, interval 10.7% to 21.4% | `cache_requests.csv` | `mind-the-cache results` | `mind-the-cache request` | one H20 |
| Same change in fresh processes, 8.6% | `fresh_processes.csv` | `mind-the-cache results` | `mind-the-cache attention ... --timed_batches 10 --skip_profile`, five times | one H20 |
| 32-step confirmation, 33.4% | `cache_requests.csv` | `mind-the-cache results` | `mind-the-cache cache-study` | one H20 |
| Matched schedules, 1,659 vs 2,352 visits | analytic | `mind-the-cache results` | `mind-the-cache cache-study` (timed pairs) | one H20 |
| Layout pairs | `layout_pairs.csv` | read directly | `mind-the-cache cache-study` | one H20 |
| Readers at batch 1 and 16 to 64 | `reader_sweep.csv` | `mind-the-cache results` | `mind-the-cache readers full` | one H20 |
| Projection inside attention, 9.3% slower | `projection_pair.csv` | `mind-the-cache results` | `mind-the-cache readers full --readers projection_separate projection_fused --batches 16 24 32` | one H20 |
| Transfer at batch 24 | `reader_transfer_batch24.csv` | `mind-the-cache results` | `mind-the-cache readers full` on the target GPU | H20, A100 PCIe |
| Whole-program search, 9.5% | `search_runs.csv` | `mind-the-cache results` | `mind-the-cache request --preset search` (winners only) | one H20 |
| Held-out search results | `search_heldout.csv` | `mind-the-cache results` | `mind-the-cache request --preset search --batch 4 --steps 20` and `--steps 32` | one H20 |
| FID-50K, 2.3664 for both | `environments.json` | `mind-the-cache results` | `mind-the-cache fid-pair` | one H20 |

`mind-the-cache verify-results` checks that every data file matches its recorded digest and
row count, that each run has all seven blocks for every cell, that every timed cell passed
its parity gate, that times are positive and the stage intervals fit inside the request time,
that the search has six policies with three replicates inside the 180-second budget, and that
the winners match the frozen programs.

The GPU commands time the code in this package. Those times are new measurements and should
be compared with the published ones as a separate session, never pooled with them.

## What a CPU can show

Without a GPU you can recompute every published comparison from the stored observations,
check the data and the frozen programs, and run the CPU tests. The tests compare the masks
and readers with an FP64 dense reference, check each cache cell and each search program
against released LPD on a small model with the same tokens, and exercise request binding,
error recovery, the demo server and the command line.

A CPU cannot show that the GPU paths of this package reproduce the published times, or that
the Triton kernels are numerically correct. Reproducing saved measurements does not validate
newly integrated GPU code.

## Still to run on a GPU

The integrated package has been tested on the CPU only. Before relying on new GPU numbers,
run on an NVIDIA GPU with BF16 support and the prepared assets:

1. `pytest -m cuda`, which covers the query kernel, partial fusion, the stage ablations and
   the fused-reader evaluation.
2. `mind-the-cache request --out runs/three-way.json`, checking that every cell passes its
   gate and that the medians are in line with the published ones on the same GPU.
3. `mind-the-cache request --preset search --out runs/search.json` for the reconstructed
   winners.
4. `mind-the-cache readers gate` and `mind-the-cache readers full` for the readers and the
   projection pair.
5. `mind-the-cache generate` and `mind-the-cache demo-record` for images and traces.

The full A100 and RandAR runs behind the transfer results are not included, and the raw
Inception feature matrices behind the FID comparison are external.
