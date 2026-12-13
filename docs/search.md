[Mind the Cache](../README.md) · [Guides](README.md)

# Which changes save time on new inputs?

The search found the same two changes in three independent runs. Combine adjacent writes
to a single cache array. Keep the group sizes on the CPU so the next operation can start
without waiting for the GPU to return a number.

![Median latency falls by 9.2% by the time enumeration ends. Combining two writes saves more than moving group sizes to the CPU on both GPUs.](figures/panels/search_history.svg)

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

The first search saved 15.15 ms at batch one. How much room remained? We started
every strategy from the [same winning program](../src/mind_the_cache/search/frozen/whole-seed-43.txt).
Its original 143.70 ms was measured during selection. We retimed it in every repeat
alongside the new proposals, obtaining 145.06 ms on the fresh seeds.

### Five repeats on H20

Each time is the median number of milliseconds per decoded image over five repeats.
The first two time columns use one image and 20 steps. **Gain** pairs each new-seed
time with the starting time in its own repeat, then takes the median saving.
For the final two columns we ran the chosen code directly on four new classes and
orders, with fallback disabled.

| Strategy | Search | New seed | Gain | Four images, 20 steps | Four images, 32 steps |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fixed handwritten code | 158.74 | 156.34 | −12.73 | 43.42 | 65.02 |
| Starting program | — | 145.06 | — | 39.44 | 59.14 |
| Conventional tuning | 142.17 | 142.97 | **1.63** | 39.08 | 58.82 |
| Random search | 144.77 | 145.06 | 0.00 | 39.44 | 59.14 |
| GPT-6 Astra, no feedback | 141.90 | 144.18 | 0.06 | 39.15 | 59.14 |
| GPT-6 Astra, checks and times | 141.71 | 144.52 | 1.02 | 39.32 | 59.24 |
| GPT-6.1 Sol, no feedback | 141.67 | **142.40** | 1.50 | **39.06** | 59.57 |
| GPT-6.1 Sol, checks and times | **140.51** | 143.70 | 1.31 | 39.10 | **58.71** |

Sol without feedback had the lowest median on a new seed. In a direct comparison,
conventional tuning was faster in three repeats and tied in one. Taking the median
of the five differences preserves those pairings. Subtracting the column medians
can compare times from different repeats.

We kept the fastest valid program within the budget, including the starting program.
After selection, we changed the sampling seed while keeping the class and position
order fixed. Each confirmation used the median of three synchronized requests after
warmup. Identical choices in a repeat shared a measurement. The 120 entries in
[confirmation.csv](../src/mind_the_cache/results/studies/confirmation.csv) represent
96 distinct measurements, including the starting program.

### What did validation teach the search?

Each model proposed two edits per round for three rounds. Feedback could first
affect round two. Without feedback the models repeated a split into two attention calls
that failed 22 numerical checks. Two more proposals failed before execution.

![Later proposals passing validation rose from 16 of 40 with no feedback to 38 with checks and 40 with checks and timings.](figures/web/feedback.svg)

Ten additional searches received diagnostics alone. One missed call left 18 proposals
in their first round. To isolate the value of timing feedback, we held the number of
choices fixed and took the fastest of the first three distinct valid changes in each run.
Adding timings changed that result by **+1.02 ms for Astra** and **−0.97 ms for Sol**.
After division by each run's starting time, the changes were +0.84 and +0.25 percentage
points. Validation reliably improved the fraction of usable proposals. The extra timing
information gave no consistent advantage.

### Which changes survived?

Of the 30 searches free to change the code, eight kept the original program.
Of the 22 that changed it, **21 replayed the image decoder**. The search could
capture the decoder only. [Step replay](experiments.md#sampler-replay) also captures
the work that generates the tokens.

The deployment rules chose the original program for the four-image workloads.
The [transfer checks](../src/mind_the_cache/results/studies/transfer_checks.json)
record both forced execution and the route chosen for each tested configuration.
For example, the rules had no entry for L20X, so that GPU always used the fallback.

### What did the search cost?

The 180-second GPU budget included startup, compilation, validation, warmup, graph
capture and failed trials. The 35 main runs took 3,116 GPU-side seconds and 4,180
seconds of elapsed time summed over parallel runs. The 60 model calls used 137,926
input and 41,176 output tokens. The ten validation-only controls have separate accounts.

Run `./reproduce.sh` to rebuild `refinement.csv` and `winners.csv`. The verifier
reconstructs each submitted version from its [edits](../src/mind_the_cache/results/studies/source_changes.json)
and checks its digest without executing it. The [trial records](../src/mind_the_cache/results/studies/candidates.json)
include failures, selection times and routing rules. No model API calls are required.

## What each winner changed

These three programs came from the original whole-program search. Columns identify
the three independent runs by their search seed.

![Time saved by combining writes and keeping offsets on the CPU, separately and together on H20 and L40S.](figures/program_edits.svg)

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
