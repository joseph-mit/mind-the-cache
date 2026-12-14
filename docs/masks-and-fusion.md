[Mind the Cache](../README.md) · [Guides](README.md) · [Experiments](experiments.md)

# Which keys can a prediction use?

A row carrying image content can read earlier content. A marker can also read the
positions of the other patches about to be drawn. Keys and values from these markers
are temporary. Keeping them in a separate buffer saves a copy. Computing them inside
attention avoids the buffer as well.

![A four-row mask admits 24 of 28 pairs. The three implementations supply temporary rows by copying, reading the projection buffer directly or computing them inside attention.](figures/paths.svg)

## The visibility rule

The [cache example](cache-example.md) defines `live` and `end`. Context rows can use
keys in `[0, live)`. Position queries can use keys in `[0, end)`. In the full mask, the class
row comes first, followed by one block per group. Each row sees all keys up to and
including the last key in its block.

`block_causal_mask(groups)` in `src/mind_the_cache/model/mask.py` builds that additive mask,
and `step_masks(plan, mask)` slices one view per step, rows `[past, end)` and keys `[:end]`.

## Two readers of one cache

The [cache implementation](../src/mind_the_cache/cache/layouts.py) compares two ways to call scaled dot-product attention (SDPA).

- `masked` uses one call with the step mask.
- `two` makes an unmasked call for the context rows over the first `live` keys, and another for
  the queries over all `end` keys, then a concatenation.

### Combining two partial results

A position query can process the context keys and the temporary keys separately.
The two partial averages generally carry different weights. Suppose the exponentiated
scores sum to three on context and one on the markers. The answer is three quarters
of the context average plus one quarter of the marker average.

More generally, let $L_c$ and $L_m$ be the log-sum-exp of the scores in each group.
For partial outputs $o_c$ and $o_m$, the full result is

$$
o = \frac{e^{L_c} o_c + e^{L_m} o_m}{e^{L_c}+e^{L_m}}.
$$

The [reference implementation](../src/mind_the_cache/attention/registry.py) uses
`split_cq_qq`. The tests include a case where taking an ordinary mean gives the wrong answer.

## The reader registry

`get_attn_fn(name)` returns a reader by name. `available_impls()` lists the choices.

| Name | What it does |
| --- | --- |
| `baseline` | joint masked SDPA, as in released LPD |
| `sdpa_math` | the same, restricted to PyTorch's math backend |
| `split_cq_qq` | context and query rows split, merged by log-sum-exp |
| `split_cq_qq_fast`, `split_cq_qq_triton` | the split with a compiled or Triton query path |
| `split_cq_qq_unified`, `split_cq_qq_unified_fixed` | one Triton kernel, autotuned or with fixed tiles |
| `contiguous`, `indexed_control` | range or index-list writes followed by the library reader |
| `query_buffer`, `query_buffer_triton`, `cached_triton` | queries read from a buffer instead of the cache |
| `fused_query` | projection, cache write and attention in one Triton kernel |

The Triton readers fall back to PyTorch when Triton, CUDA or the step counts are missing.
Every fallback runs under its own profiler range, `LPD::Fallback_<name>`, and increments
`FALLBACK_CALLS[name]`. The request benchmark records any fallback that occurs during a timed
request, so a fallback is never reported under a kernel's name.

The [query kernel](../src/mind_the_cache/attention/query_kernel.py) requires an NVIDIA GPU, 16-bit inputs (FP16 or BF16), head dimension 64, one to 64 current rows, inference mode, contiguous features and a two-dimensional step mask.

## Fusion experiments

**The controlled projection pair.** `projection_separate` and `projection_fused` both project
the context rows with the same library matrix multiplication, write them to the cache and use one attention
kernel. Only the query-row projection moves into the kernel. At batch 24 on the H20 the fused
version took 17.90 ms per image against 16.37 ms, 9.3% slower.

**Partial fusion.** `split_rows_triton`, `split_projection_control` and `query_only_fused`
run one kernel for context rows and another for queries.

**Stage ablations.** The `abc_` implementations change one stage at a time. They vary how queries, keys and values
are projected and written (`abc_projection_control`, `abc_projection_scatter`,
`abc_projection_scatter_mask`), how the mask is applied (`abc_query_mask`) or how attention
is split into exact visibility groups (`abc_split_sdpa`). `abc_hybrid` dispatches each step
shape to a policy chosen offline. Run them with `mind-the-cache fusion-stages`.

## How does batch size affect the choice?

A batch contains independent images. Its size sets the amount of parallel work available
to the GPU. Within each image, the schedule sets how many patches the model predicts in
the same step. These are separate quantities. For example, 24 images can each have 20
positions waiting for predictions.

On the same range-written cache at batch 1, the PyTorch reader took 199.10 ms per image and
the fused kernel 189.56 ms. The fused kernel was faster in 6 of 7 blocks, but the 95% block
interval includes no change. At batches 16, 24, 32, 40, 48 and 64 the PyTorch reader was
fastest in all 42 blocks. At batch 64 the median time for the whole batch was 790 ms.

![At 16 images per batch fusion saves 5.8% over direct reading. At 24 it costs 7.2% more. The second panel compares the throughput of all three readers.](figures/reader_batch.svg)

## The 32-row boundary

The direct reader first led the fused reader at 24 images in the H20 sweep.
We used that batch to test one proposed explanation of fusion's cost. In the last
step, 20 of the 40 rows already have keys and values. Can projecting just the 20
markers in a smaller tile save time?

The original kernel puts the marker results in their final rows. The packed version
projects into rows 0 through 19 and gathers the results back into place. The attention
operation keeps its original shape in both versions. With 20 markers fixed, adding
one context row changes the required attention tile from 32 to 64 rows.

![Packing the marker rows saves time at 31 and 32 rows and costs time at 33 and 40.](figures/panels/tile_boundary.svg)

| Active rows | Projection rows, original → packed | Original (µs) | Packed (µs) | Paired saving | Blocks faster with packing |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 31 | 32 → 32 | 418.55 | 353.29 | 15.6% | 11 / 11 |
| 32 | 32 → 32 | 416.35 | 354.82 | 14.8% | 11 / 11 |
| 33 | 64 → 32 | 439.85 | 505.85 | −14.9% | 0 / 11 |
| 40 | 64 → 32 | 482.14 | 558.80 | −15.9% | 0 / 11 |

The two time columns are medians. We compute the percentage within each shuffled block
before taking its median. At 31 and 32 rows, packing changes the row mapping even though
both projections have the same height. At 33 rows the smaller projection used **218
registers per thread** versus **173**, and **36 KiB** of shared memory per block versus
**24 KiB**. Tensor instructions more than tripled. A smaller projection can make the
complete layer slower once its outputs have to move into a larger attention tile.

These times cover one layer. The 31–33 row inputs isolate the tile boundary with a
192-row prefix. The 40-row input reproduces the last step's shape with a 217-row prefix.
Across batches 16, 24 and 32, packing took longer in 65 of 66 blocks above 32 rows.
[Run the experiment](experiments.md#measure-one-layer) · [Inspect the measurements](../src/mind_the_cache/results/studies/tile_blocks.json)

## What changes on another GPU or generator?

At batch 24, fusion took 7.2% longer than direct reading for LPD on H20 and 18.0%
less time on A100 PCIe. On both GPUs the same comparison favored fusion for RandAR.
The [transfer protocol](experiments.md#other-models) specifies the workloads.
The [tuning calculation](../src/mind_the_cache/results/README.md#when-does-a100-tuning-pay-for-itself)
compares the cost of measuring all four readers on A100 with the saving on later requests.

![The effect of fusion across models and hardware, relative to direct reading on each workload](figures/reader_transfer.svg)

RandAR retains some marker keys. In a fixed-history check on A100, a key computed
at step 8 still influenced the output at step 12. Replacing the 22 earlier keys with
the reference keys reduced the difference between the attention outputs by a factor of 108.

Selective fusion leaves the original computation in place for rows that later steps
can still see. On H20 this halved the mean absolute error in prediction scores and
took 70–74% longer per image than full fusion.

![How a key retained from step 8 affects step 12 on A100 and the cost of preserving keys at batch 24 on H20](figures/randar_saved_key.svg)

## Check it

```sh
pytest tests/cache/test_masks_and_merge.py tests/attention
```

The CPU tests compare `masked`, `two`, `split_cq_qq` and the buffer reader with an FP64 dense
reference. Tests marked `cuda` cover the Triton kernels and run only on an NVIDIA GPU.
