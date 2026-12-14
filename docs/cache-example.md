[Mind the Cache](../README.md) · [Guides](README.md) · [Experiments](experiments.md)

# Which rows survive a decoding step?

Locality-aware Parallel Decoding (LPD) predicts patches in groups. At each step the
model receives two kinds of input. The tokens sampled a moment ago carry image
content. The markers for the next group tell the model where to draw. Every layer
computes a key and a value for each row. The tokens can inform every later prediction.
The markers last one step.

![Keys and values from earlier positions stay in memory. Temporary markers last one step.](figures/tile-cache.svg)

## One step, row by row

Suppose three rows are already in the cache. Two new tokens arrive, and the model needs
to predict two positions. The [schedule](../src/mind_the_cache/cache/schedule.py)
gives the two boundaries directly.

```python
from mind_the_cache.cache.schedule import Step

step = Step(past=3, added=2, queries=2)
assert (step.live, step.end) == (5, 7)
```

Rows are numbered from zero. The bounds are exclusive. Five rows remain useful after
this step, and the two temporary markers bring the total to seven.

| Query row | Kind | Keys it may read |
| --- | --- | --- |
| 3 | context | 0 to 4 |
| 4 | context | 0 to 4 |
| 5 | position query | 0 to 6 |
| 6 | position query | 0 to 6 |

The context rows can read five keys each, and the queries can read all seven. That is 24
allowed query-key pairs out of a dense 4 by 7 block of 28. Rows 0 through 4 remain valid.
The next step starts at `past = 5` and overwrites rows 5 and 6.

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
and can be one copy into `[past, end)`. The [selected programs](../src/mind_the_cache/search/winners.py) use `spanning_write`. When the layouts differ, the
writer commits the context rows, converts them to the reader layout, then writes the queries
in reader order.

The `HH-indexed` cell keeps the two writes and the reusable head-major buffers, but addresses
them with index tensors. Comparing it with `HH-masked` isolates the addressing change.

## Layouts

`H` is head-major storage `[batch, heads, rows, dim]` and `N` is token-major
`[batch, rows, heads, dim]`. Both are exposed as `[batch, heads, rows, dim]` views. A cell
name such as `HN-masked` gives the writer layout, the reader layout and the reader.

![Reading in a different layout adds a copy. Shared layouts saved 7.03 ms at 20 steps and 11.62 ms at 32 steps.](figures/matched_schedules.svg)

Panel **a** follows two successive keys for one head. Matching the layout at both ends
avoids a copy. Panel **b** pairs all four orders within each timing round. To measure
the cost of a mismatch, average the times for `HN` and `NH` and subtract the average
for `HH` and `NN`. Both shared layouts perform similarly.

## How often is a slot read?

![Two schedules use the same groups in different orders. An earlier write serves more future queries.](figures/panels/cache_visits.svg)

Moving a group earlier lets later
steps reuse its entries more often. The [matched schedules](experiments.md#group-boundaries)
test that effect with the same number of attention scores.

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
