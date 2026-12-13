[Mind the Cache](../README.md) · [Guides](README.md)

# Which changes save time on new inputs?

The search found the same two changes in three independent runs. Combine adjacent writes
to a single cache array. Keep the group sizes on the CPU so the next operation can start
without waiting for the GPU to return a number.

![Median latency falls by 9.2% by the time enumeration ends. Combining two writes saves more than moving group sizes to the CPU on both GPUs.](figures/program_edits.svg)

The curve tracks the fastest valid program found so far in each of three runs. At each
elapsed time, we compare the median of those three latencies with the median from the
eight handwritten choices. The first point is the first time all three searches have
a valid program. The red mark uses each run’s own enumeration deadline.

## How much of the program could the search change?

Five searches used GPT-6.1 Sol to propose edits, ranging from a single operation to the
entire sampling loop. The broadest search could change `rollout`, the cache writer
`write` and the return to spatial order in `restore_order`. The reference search timed
eight handwritten combinations of layout and attention.

Each strategy ran three times with a budget of 180 GPU seconds per run. We charged
compilation, rejected proposals and numerical checks to that budget. The elapsed-time
comparison also counts the time spent waiting for the proposal model.

## Results

| Result | Value |
| --- | --- |
| Best handwritten choice vs whole-program search | 158.98 to 143.83 ms, 9.5% less (median of three replicates, H20, batch 1, 20 steps) |
| Same comparison when enumeration finished | 9.2% less |
| Held-out, 20 steps | 42.95 to 39.51 ms per image (batch 4) |
| Held-out, 32 steps | 65.89 to 59.22 ms per image (batch 4) |
| Held-out validation | All 36 checks passed. Full-program search was fastest in all six comparisons |
| Break-even | 7,471 images counting elapsed search time, 1,408 counting GPU time only |

Break-even divides the extra median search time by the saving per image at the batch-1 rate
and rounds up. Both figures assume that rate stays stable in deployment.

## Does another round of search help?

We took an optimized sampler from the first experiment and compared strategies for
refining it. At selection time, GPT-6.1 Sol had the lowest median. On fresh inputs,
conventional tuning took the least time. Only 1.55 ms separated the three medians on
those inputs.

| Strategy | During selection | Fresh inputs |
| :--- | ---: | ---: |
| Conventional tuning | 142.17 ms | **142.97 ms** |
| GPT-6 Astra with timing feedback | 141.71 ms | 144.52 ms |
| GPT-6.1 Sol with timing feedback | **140.51 ms** | 143.70 ms |

The [reported medians](../src/mind_the_cache/results/studies/refinement.csv) summarize
five runs per method at batch one, 20 steps, on H20. The original comparison above has
[trial histories](../src/mind_the_cache/results/studies/h20_search_frontier.csv)
and [held-out measurements](../src/mind_the_cache/results/data/search_heldout.csv).
In a separate pilot, Astra ranked a fixed menu of proposals.

## What each winner changed

| Edit | 41 | 42 | 43 |
| --- | --- | --- | --- |
| Host offsets instead of reading group sizes back from the GPU | yes | yes | yes |
| One spanning cache write when reader and writer share storage | yes | yes | yes |
| Positional embedding gathered from a view instead of a copy | yes | yes | |
| Mask tokens expanded as a view | yes | yes | |
| One shared mask-token view sliced per step | | | yes |
| Final norm applied after slicing to the query rows | | yes | |
| Scatter into an uninitialized tensor | yes | | |

The uninitialized scatter is correct only when every order is a complete permutation, which
the harness checks for each request.

### Why keep group sizes on the CPU?

Each step needs the size of the next group before it can issue a write. Reading that number
from GPU memory can make the CPU wait for earlier GPU work to finish. LPD fixes every group
size in advance. Computing the offsets once on the CPU removed 258 of the 259 waits for an
individual GPU value per image in the L40S profile.

In separate unprofiled [L40S timings](../src/mind_the_cache/results/studies/l40s_ablation.csv),
the scheduling edit saved 4.20–4.91 ms per image across the three programs. Combining writes
alone saved 9.65–10.90 ms. Applying both edits saved 12.70–14.02 ms.

## Frozen programs

Each replicate's winning program is kept byte for byte in
`src/mind_the_cache/search/frozen/whole-seed-<seed>.txt`, and the original functions in
`search-base.txt`. These files are data. Nothing executes them.

| Program | SHA-256 |
| --- | --- |
| original functions | `cb1acc7b4ba295bed504258535a7ec4785c3fd53bae98cc886dabc6e767963d2` |
| seed 41 | `ebc0867184c66e9cdc11ed97c932aba4bb4c303b57d0eb221bb82abeefbe3103` |
| seed 42 | `4e97433981098d26f7d75e79f28b5e808829bad97731ef0a45a583954f843e5f` |
| seed 43 | `0b9c7d36c53134b0cadd494222965631de46c3ff891cc4b4319a75af02cd3a10` |

`mind-the-cache verify-results` checks these digests and that they match the winners recorded
in `search_runs.csv`.

`src/mind_the_cache/search/winners.py` restates each program's edits as ordinary code that can
be run and tested. The reconstruction uses the device of the position-order tensor, so the same code runs on a CPU or GPU.
`write-only` and `rollout-only-41` keep the rest of the original program, which separates the
write edit from the scheduling edits.

## Run them

```sh
mind-the-cache request --preset search --out runs/search.json
```

This times the range writer and the three winners, each after the parity gate. Single
programs are available as cells, for example `--cells whole-41 write-only`, and
`mind-the-cache generate --implementation whole-42` makes images with one of them.

## Check them without a GPU

```sh
pytest tests/search/test_winners.py
```

The tests verify the archived bytes, check that each program contains its documented edits,
and replay every program, including the ablations, against released LPD on a small CPU model
with the same tokens. They also check the spanning write against the two-slice write in all
four layout pairs and with an uneven last group.

The live code-generation service that produced the proposals is not part of this package.
Scoring the recorded search and running the frozen winners need no access to a model API.
