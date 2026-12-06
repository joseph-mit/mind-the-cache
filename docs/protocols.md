# Experiment protocols

Every GPU command below needs an NVIDIA GPU with BF16 support and the assets from
`mind-the-cache prepare`. Commands write new files and refuse to overwrite earlier records.

## Generate an image

```sh
mind-the-cache generate --class Samoyed 207 --seed 0 --implementation HH-masked \
    --out samples.png
```

`--class` takes ImageNet class IDs or exact class names, one image each. `--implementation`
takes a cache cell (`released`, `HH-indexed`, `HH-masked` and the other layout cells), a
frozen search program (`whole-41`, `whole-42`, `whole-43`) or a reader from the registry such
as `fused_query`. A cache cell or program must first match released LPD on the same request.
The 20-step schedule uses guidance 4.8 and the 32-step schedule 5.4, both linear. The output is
one PNG with the images side by side.

## Time complete requests

```sh
mind-the-cache request --out runs/three-way.json
```

The default `three-way` preset times released LPD, the head-major index-list writer
(`HH-indexed`) and the head-major range writer (`HH-masked`). Other presets: `search` (the
range writer and the three search winners), `layouts` (all four writer and reader layout
pairs plus the index-list control) and `all`.

1. **Parity gate.** Released LPD runs once and its sampled tokens are recorded. Every
   candidate then replays those tokens, and its logits at every step, in both guidance
   branches, and its cache rows at the old and new boundaries of all 24 layers are compared
   with the reference. The tolerances are 0.15 absolute for logits, 0.08 absolute for cache
   rows and 0.02 relative. A candidate outside them is recorded as failed and not timed.
2. **Timing.** Seven blocks. Within each block the passing cells run in shuffled order, each
   after two warmups. The timed interval is synchronized around the complete sampler and the
   VQ decoder. Loading weights and writing files are outside it. CUDA events give the token
   and decode stages separately.
3. **Defaults.** Seed 41, output batch 1 (internal batch 2 with guidance), the first released
   order, labels from the order offset.

The command writes the record given by `--out` after every cell and a `.manifest.json` beside
it with input digests, settings, package source digests and the software environment.
`--dry-run` writes the manifest and stops.

## The cache study

```sh
mind-the-cache cache-study --plan
mind-the-cache cache-study --out runs/cache-study
```

The study runs layout probes and a 20-step source run with all layouts and the index-list
control, freezes its search orders, then measures a held-out 32-step target. A confirmation
run repeats the target with sampling seed 1041 (seed 41 plus 1000) and new timing blocks.
Eight matched pairs compare the 20-step groups sorted small first against large first. Both
schedules use guidance 4.8 so that the target differs only in its schedule. The published
study used one H20; `--allow-other-gpu` runs it elsewhere.

## Reader sweep

```sh
mind-the-cache readers full --out runs/readers/full.json
mind-the-cache readers-summary runs/readers
```

`full` times the PyTorch reader (`contiguous`), the direct kernel (`query_buffer_triton`) and
the fused kernel (`fused_query`) on one range-written cache at batches 1 to 64, seven blocks
each with shuffled order. `--readers projection_separate projection_fused --batches 16 24 32`
runs the controlled projection pair. `replay` and `gate` check readers against the accepted
baselines on fixed tokens before timing.

## Fresh processes

```sh
mind-the-cache attention --vqgan_path TOKENIZER --pretrained_ckpt CHECKPOINT --bf16 \
    --generation_steps 20 --order lpd --lpd_order_file ORDERS --cfg 4.8 --eval_bsz 1 \
    --compare_attn_impls baseline split_cq_qq_unified_fixed indexed_control \
        contiguous fused_query \
    --timed_batches 10 --skip_profile \
    --output_dir runs/attention/rep0
mind-the-cache attention-summary runs/attention --pairs timed
```

Each repetition is a separate process. `--timed_batches` times requests without the
profiler. The published check used five processes, each writing `rep<k>/timed_metrics.json`.

## Quality

```sh
mind-the-cache prepare --with-fid-stats
mind-the-cache fid-pair --output runs/fid50k-pair
```

Generates 50,000 images with released LPD and with range writes at batch 16, seed 101, and
compares FID and the per-image Inception features of the matched pairs.

## Environments of the published runs

| Experiment | GPU | Software |
| --- | --- | --- |
| Cache study, request timings | NVIDIA H20 | PyTorch 2.10.0+cu129, CUDA 12.9 |
| Reader sweep, projection pair | NVIDIA H20 | PyTorch 2.10.0+cu129, CUDA 12.9, Triton 3.6.0 |
| Fresh processes | NVIDIA H20 | PyTorch 2.10.0+cu129, Triton 3.6.0 |

## Published numbers

All on one H20 with BF16 autocast. A reduction is 100 times (baseline minus candidate)
divided by baseline, from unrounded values.

| Result | Value | Denominator | Data |
| --- | --- | --- | --- |
| Released LPD vs range writes | 242.49 to 162.27 ms, 33.1% less | 20 steps, batch 1, 7 blocks | `cache_requests.csv` |
| Index lists vs ranges | 194.31 to 162.27 ms, 16.5% less, 7 of 7 blocks | same run | `cache_requests.csv` |
| Interval for that saving | 10.7% to 21.4% | exact block bootstrap over 7 blocks | `cache_requests.csv` |
| Same change, fresh processes | 8.6% median within-process saving | 5 processes, batch 1 | `fresh_processes.csv` |
| 32-step confirmation | 372.13 to 247.97 ms, 33.4% less | seed 1041, 7 blocks | `cache_requests.csv` |
| Earlier-row visits | 1,659 vs 2,352, 41.8% more | per head, layer and branch | analytic |
| Allowed pairs, dense entries | 64,969 and 68,426 in both schedules | per head, layer and branch | analytic |
| Readers at batch 1 | 199.10 vs 189.56 ms per image; fused fastest 6 of 7, interval includes zero | 7 blocks | `reader_sweep.csv` |
| Readers at batches 16 to 64 | PyTorch fastest in 42 of 42 blocks | 6 batches, 7 blocks | `reader_sweep.csv` |
| Projection inside attention | 16.37 to 17.90 ms per image, 9.3% slower | batch 24, 7 blocks | `projection_pair.csv` |
| Transfer at batch 24 | fused 7.2% slower on H20, 18.0% faster on A100 PCIe | direct reading | `reader_transfer_batch24.csv` |
| FID-50K | 2.3664 for both writers; all features identical | 50,000 pairs, seed 101 | `environments.json` |
| Search | see [the search winners](search.md) | | `search_runs.csv`, `search_heldout.csv` |

The data files are in `src/mind_the_cache/results/data/`; `mind-the-cache results`
recomputes every row except the analytic counts, which come from the schedule itself.
