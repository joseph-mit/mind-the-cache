# The search winners

## Method

The search asked a proposal model, GPT-6.1 Sol, to edit the sampler evaluator: the sampling
loop (`rollout`), the cache writer (`write`) and the final scatter back to raster order
(`restore_order`). Six policies competed, from the best of eight handwritten choices
(`manual`) to editing the whole program (`whole`). Each policy ran three replicates with
seeds 41, 42 and 43 under a cap of 180 GPU seconds per policy and replicate. Every proposal
had to pass the same parity gate as the cache cells before it was timed, and failed
candidates count toward the cost.

An earlier study with GPT-6 Astra only ordered six existing proposals against smaller menus.
It is a separate experiment and none of its numbers appear here.

## Results

| Result | Value |
| --- | --- |
| Best handwritten choice vs whole-program search | 158.98 to 143.83 ms, 9.5% less (median of three replicates, H20, batch 1, 20 steps) |
| Same comparison when enumeration finished | 9.2% less |
| Held-out, 20 steps | 42.95 to 39.51 ms per image (batch 4) |
| Held-out, 32 steps | 65.89 to 59.22 ms per image (batch 4) |
| Held-out validation | 36 of 36 records passed; whole ranked first in 6 of 6 replicate and workload groups |
| Break-even | 7,471 images counting elapsed search time, 1,408 counting GPU time only |

Break-even divides the extra median search time by the saving per image at the batch-1 rate
and rounds up. Both figures assume that rate stays stable in deployment.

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
be run and tested. It is a reconstruction with one deliberate difference: the device follows
the orders tensor instead of being fixed to CUDA, so the programs also run on the CPU.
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
