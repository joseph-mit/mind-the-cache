# Mind the Cache

[Repository](../README.md) · [Paper](../paper/mind-the-cache.pdf) · [Notebook](../notebooks/reproduce.ipynb) · [All twelve figures](reproduce.md#rebuild-individual-outputs) · [Experiments](experiments.md)

In Locality-aware Parallel Decoding (LPD), a position marker lasts one step. The patch that replaces it can influence every step
that follows. This difference explains why we can discard some rows, why we keep others
and why moving a group boundary changes the image.

![The same prediction in two schedules. Blue outlines mark the 17 extra patches available when larger groups come first.](figures/regroup.svg)

## Where to begin

| Goal | Start here | What you will learn |
| :--- | :--- | :--- |
| Understand one prediction | [Follow a patch](tutorial.md) | How 18 scattered patches fit into one range of addresses |
| Check a claim in the paper | [From measurements to figures](reproduce.md) | Which records, calculations and uncertainty estimates support the result |
| Collect new measurements | [Experiment guide](experiments.md) | Hardware, checkpoints, commands and outputs for each study |
| Estimate how many requests repay tuning | [A100 comparison](../src/mind_the_cache/results/README.md#when-does-a100-tuning-pay-for-itself) | How the request mix and starting policy affect the answer |
| Inspect a kernel | [Masks and fusion](masks-and-fusion.md) | How three readers implement the same visibility rule |
| Test a modification | [Measurement protocols](protocols.md) | Which numerical checks run before the timer starts |
| Compare search strategies | [Program search](search.md) | Which edits transferred to new inputs and a second GPU |

## What changes between two steps?

The [worked example](cache-example.md) counts visible keys in a seven-row cache. In the full
model, step 15 writes temporary markers to slots 141 through 158, then step 16 fills those
slots with the tokens just sampled. Layers share the same schedule.

![One patch through two steps, three kernel changes and a timing comparison through image decoding](figures/overview.svg)

## Rebuild the results

Run `./reproduce.sh` from the repository root with Python 3.10 or later. Open
`results.md` in the new directory under `reproduction/`. The figures are available in
both PDF and SVG. The statistical analysis and rendering run on a CPU.

The [experiment drivers](../src/mind_the_cache/benchmarks/extended/README.md) collect
new GPU observations. The [analysis package](../src/mind_the_cache/results/README.md)
reconstructs the paper's comparisons from the saved observations.
