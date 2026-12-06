# The cache example

LPD decodes a 16 by 16 token grid in a fixed number of steps. Each step does two jobs at
once. It reads the tokens sampled at the previous step as context, and it predicts a new
group of tokens through position queries. Both kinds of rows pass through every layer, so
both kinds produce keys and values.

## One step, row by row

`Step` in `src/mind_the_cache/cache/schedule.py` describes a step with three numbers:

```python
@dataclass(frozen=True)
class Step:
    past: int     # rows already committed to the cache
    added: int    # context rows written at this step (the class row, or last step's tokens)
    queries: int  # position queries, discarded after the step

    live = past + added
    end = live + queries
```

Take a step with three committed rows, two arriving context rows and two position queries:
`Step(past=3, added=2, queries=2)`, so `live = 5` and `end = 7`.

| Query row | Kind | Keys it may read |
| --- | --- | --- |
| 3 | context | 0 to 4 |
| 4 | context | 0 to 4 |
| 5 | position query | 0 to 6 |
| 6 | position query | 0 to 6 |

The context rows can read five keys each, and the queries can read all seven. That is 24
allowed query-key pairs out of a dense 4 by 7 block of 28. Only rows 3 and 4 remain valid
after the step. Rows 5 and 6 are overwritten when the next step starts at `past = 5`.

`steps(groups)` builds the whole plan from the released group sizes. The first step writes
only the class row (`past = 0, added = 1`), and each later step adds the group sampled one
step earlier.

## Three ways to write the same rows

All three write identical values to identical rows. They differ only in how the GPU finds the
destination.

**Index list (released LPD).** The model sends the destinations as a tensor of positions,
`k_cache[:, :, input_pos] = k`, and reads the bounds back from that tensor.

**Two ranges.** The writer copies the context rows into `[past, live)` and the queries into
`[live, end)`. Both bounds are host integers from the schedule, so no index tensor is built
and nothing is read back from the GPU. This is `Cache.append` in
`src/mind_the_cache/cache/layouts.py`.

**One spanning range.** When the reader and writer share storage, the two slices are adjacent
and can be one copy into `[past, end)`. The whole-program search found this edit; see
`spanning_write` in `src/mind_the_cache/search/winners.py`. When the layouts differ, the
writer commits the context rows, converts them to the reader layout, then writes the queries
in reader order.

The `HH-indexed` cell keeps the two writes and the reusable head-major buffers, but addresses
them with index tensors. Comparing it with `HH-masked` isolates the addressing change.

## Layouts

`H` is head-major storage `[batch, heads, rows, dim]` and `N` is token-major
`[batch, rows, heads, dim]`. Both are exposed as `[batch, heads, rows, dim]` views. A cell
name such as `HN-masked` gives the writer layout, the reader layout and the reader.

## Where the time goes

On one H20 at batch 1 with 20 steps, a complete image took 242.49 ms with released LPD,
194.31 ms with index-list writes into reusable buffers and 162.27 ms with range writes. The
first change includes buffer reuse, mask preparation and the attention path. The second
changes only the addressing and saves 16.5%.

`src/mind_the_cache/cache/harness.py` installs a cell into a model for one request at a
time. It checks every step's row counts and host offset against the plan, and restores the
model's own methods when the request ends, including after an error.

## Check it

```sh
pytest tests/cache/test_masks_and_merge.py
```

The tests count the 24 of 28 pairs, compare the masks with the visibility rule for the
released schedule and two uneven ones, and check both layout conversions.
