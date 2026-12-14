# Mind the Cache

[Repository](../README.md) · [Notebook](../notebooks/reproduce.ipynb) · [All twelve figures](reproduce.md#rebuild-individual-outputs) · [Experiments](experiments.md)

In Locality-aware Parallel Decoding (LPD), a position marker lasts one step. The patch that replaces it can influence every step
that follows. This difference explains why we can discard some rows, why we keep others
and why moving a group boundary changes the image.

![The same prediction in two schedules. Blue outlines mark the 17 extra patches available when larger groups come first.](figures/regroup.svg)

## Which part of the cache matters?

The [tutorial](tutorial.md) reconstructs the time saved by an address range.
The [worked example](cache-example.md#layouts) follows a key from the writer to the
reader and shows when a second layout forces a copy. [Split attention](masks-and-fusion.md)
uses the different lifetimes of content and position markers to skip unnecessary work.

[Compare all nine methods](../README.md#nine-implementations-one-benchmark) · [Watch the video](https://joseph-mit.github.io/mind-the-cache/video.html) · [Open live interactive demo](https://mib.media.mit.edu/lpd-demo-tiBQ2IgQ_YzlxEQf/)

## How soon does replay save time?

![The first image bears the cost of recording the sampler. Replay recovers that cost at the fourth image in the estimate using median timings.](figures/payback.svg)

For one image, eager PyTorch avoids a setup cost. For eight successive images, the estimate
including setup falls from 1.79 to 1.10 seconds with replay. [Trace the calculation](../src/mind_the_cache/results/README.md#when-does-replay-pay-for-itself).

A third option is to prepare the buffers and run the steps directly. At four requests, it has
the lowest estimated total in every run. The [three-way comparison](../src/mind_the_cache/results/README.md#choosing-between-three-samplers)
includes the cost of preparing those buffers.

## Where to begin

| Goal | Start here | What you will learn |
| :--- | :--- | :--- |
| Watch an image take shape | [Interactive demo](https://joseph-mit.github.io/mind-the-cache/) | How the same drawing can finish sooner, and where two samples first diverge |
| Understand one prediction | [Follow a patch](tutorial.md) | How 18 scattered patches fit into one range of addresses |
| Check an experimental result | [From measurements to figures](reproduce.md) | Which records, calculations and uncertainty estimates support the result |
| Check whether replay changes a sample | [Compare paired images](experiments.md#compare-eager-and-replayed-images) | How to compare both the model’s tokens and the decoder’s pixels |
| Collect new measurements | [Experiment guide](experiments.md) | Hardware, checkpoints, commands and outputs for each study |
| Estimate how many requests repay tuning | [A100 comparison](../src/mind_the_cache/results/README.md#when-does-a100-tuning-pay-for-itself) | How the request mix and starting policy affect the answer |
| Check all 16 images | [Image grid](experiments.md#check-the-image-grid) | How to compare the cache writers before and after image decoding |
| Explain the reversal at 33 rows | [One-layer sweep](masks-and-fusion.md#the-32-row-boundary) | Why the smaller projection can cost more |
| Evaluate feedback | [Five repeated searches](search.md#five-repeats-on-h20) | How to distinguish valid edits from faster programs |
| Inspect a kernel | [Masks and fusion](masks-and-fusion.md) | How three readers implement the same visibility rule |
| Test a modification | [Measurement protocols](protocols.md) | Which numerical checks run before the timer starts |
| Compare search strategies | [Program search](search.md) | Which edits transferred to new inputs and a second GPU |

## What changes between two steps?

The [worked example](cache-example.md) counts visible keys in a seven-row cache. In the full
model, step 15 writes temporary markers to slots 141 through 158, then step 16 fills those
slots with the tokens just sampled. Layers share the same schedule.

![In slot 149 a temporary marker at step 15 becomes context at step 16.](figures/web/overview.svg)

## Rebuild the results

Run `./reproduce.sh` from the repository root with Python 3.10 or later. Open
`results.md` in the new directory under `reproduction/`. The figures are available in
both PDF and SVG. The statistical analysis and rendering run on a CPU.

The [experiment drivers](../src/mind_the_cache/benchmarks/extended/README.md) collect
new GPU observations. The [analysis package](../src/mind_the_cache/results/README.md)
reconstructs each comparison from the saved observations.
