# Masks and fusion

## The visibility rule

At each step a context row may read keys up to `live`, and a position query may read keys
up to `end` (see [the cache example](cache-example.md)). Over the whole schedule this is a
block-causal mask over `1 + 256` rows: each block of rows, the class row first and then each
group, sees every key up to the end of its own block.

`block_causal_mask(groups)` in `src/mind_the_cache/model/mask.py` builds that additive mask,
and `step_masks(plan, mask)` slices one view per step, rows `[past, end)` and keys `[:end]`.

## Two readers of one cache

The cache study compares two ways to read the same rows, both in
`src/mind_the_cache/cache/layouts.py`:

- `masked`: one scaled dot-product attention call with the step mask.
- `two`: an unmasked call for the context rows over the first `live` keys, and another for
  the queries over all `end` keys, then a concatenation.

Splitting the keys instead of the queries needs a merge. Each partial result must be
weighted by its normalizer, the log-sum-exp of its scores. An unweighted mean of two halves
gives the wrong answer, and a test checks that it does. `split_cq_qq` in
`src/mind_the_cache/attention/registry.py` is the reference implementation of the weighted
merge.

## The reader registry

`get_attn_fn(name)` returns a reader by name. `available_impls()` lists them:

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

The query kernel (`src/mind_the_cache/attention/query_kernel.py`) refuses inputs it does not
support instead of falling back: it needs an NVIDIA GPU, FP16 or BF16 inputs, a head
dimension of 64, between 1 and 64 current rows, inference mode, contiguous features and a
two-dimensional step mask.

## Fusion experiments

**The controlled projection pair.** `projection_separate` and `projection_fused` both project
the context rows with the library GEMM, write them to the cache and use one attention
kernel. Only the query-row projection moves into the kernel. At batch 24 on the H20 the fused
version took 17.90 ms per image against 16.37 ms, 9.3% slower.

**Partial fusion.** `split_rows_triton`, `split_projection_control` and `query_only_fused`
run one kernel for context rows and another for queries.

**Stage ablations.** The `abc_` implementations change one stage at a time: how Q, K and V
are projected and written (`abc_projection_control`, `abc_projection_scatter`,
`abc_projection_scatter_mask`), how the mask is applied (`abc_query_mask`) or how attention
is split into exact visibility groups (`abc_split_sdpa`). `abc_hybrid` dispatches each step
shape to a policy chosen offline. Run them with `mind-the-cache fusion-stages`.

## One image against a batch

On the same range-written cache at batch 1, the PyTorch reader took 199.10 ms per image and
the fused kernel 189.56 ms. The fused kernel was faster in 6 of 7 blocks, but the 95% block
interval includes no change. At batches 16, 24, 32, 40, 48 and 64 the PyTorch reader was
fastest in all 42 blocks. A kernel that helps one image can lose on a batch.

The ranking also depends on the GPU. At batch 24, relative to direct reading, LPD fusion took
7.2% longer on one H20 and 18.0% less time on an A100 PCIe. For RandAR on an A100 SXM4 the
report gives about 1.506 s per batch fused against about 2.425 s direct and 2.502 s released;
those runs are not in the packaged data.

An older batch-one comparison of 284.69 and 224.76 ms changed the write and added fusion
together, so it says nothing about fusion alone.

## Check it

```sh
pytest tests/cache/test_masks_and_merge.py tests/attention
```

The CPU tests compare `masked`, `two`, `split_cq_qq` and the buffer reader with an FP64 dense
reference. Tests marked `cuda` cover the Triton kernels and run only on an NVIDIA GPU.
