<p align="center">
  <img src="docs/figures/hero.svg" width="100%" alt="Mind the Cache: GPU Attention Kernels for Parallel Autoregressive Image Generation. Photographs of a macaw, tiger and Samoyed appear in the order in which LPD predicts patches. The bars below show the corresponding cache writes.">
</p>

<p align="center">
  <a href="#reproduce"><img src="docs/figures/web/cpu.svg" width="48%" alt="Rebuild results on a CPU"></a>&nbsp;
  <a href="#collect-new-measurements"><img src="docs/figures/web/gpu.svg" width="48%" alt="Run experiments on a GPU"></a>
</p>

<p align="center">
  <a href="https://mib.media.mit.edu/lpd-demo-tiBQ2IgQ_YzlxEQf/"><img src="docs/figures/web/live-interactive-demo.svg" width="97%" alt="Open the live interactive demo on MIT’s GPU. Choose a subject and run nine versions of LPD."></a>
</p>

<p align="center">
  <a href="https://mib.media.mit.edu/lpd-demo-tiBQ2IgQ_YzlxEQf/"><strong>Open live interactive demo</strong></a>&emsp;·&emsp;<a href="https://joseph-mit.github.io/mind-the-cache/video.html"><strong>Watch the video (1:48)</strong></a>&emsp;·&emsp;<a href="https://joseph-mit.github.io/mind-the-cache/">Replay saved runs</a>
</p>

<p align="center">
  <a href="https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml"><img src="https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml/badge.svg" alt="Reproduce results"></a>
  <a href="https://github.com/joseph-mit/mind-the-cache/actions/workflows/tests.yml"><img src="https://github.com/joseph-mit/mind-the-cache/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://colab.research.google.com/github/joseph-mit/mind-the-cache/blob/main/notebooks/reproduce.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the notebook in Colab"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-215B92" alt="Python 3.10 or later">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-173F67" alt="MIT License"></a>
</p>

<p align="center">
  Choose <strong>Samoyed → Race nine live</strong> to time nine implementations on the same GPU.<br>
  The photo illustrates prediction order. <a href="docs/demo.md">Compare → Close-up</a> shows where the generated tokens differ.
</p>

## Results

**Can an image generator take more steps and still finish sooner?** With our cache,
20 steps took **154.45 ms** on an NVIDIA H20. Released LPD needed **173.80 ms** for 16.
The extra steps improved image quality, lowering Fréchet Inception Distance (FID)
from **2.5606 to 2.3613**. [Compare the four schedules](#how-many-steps-fit).

[Locality-aware Parallel Decoding (LPD)](https://arxiv.org/abs/2507.01957) predicts distant
patches together. At the next step, attention reads what the model has drawn so far.
In a profile of one image, the GPU spent **29.21 ms writing the cache** and **25.02 ms
computing attention**. That made the writer our first target.

The patches are scattered across the image, but their cache slots are consecutive.
The writer can specify a range once, and the reader can use the same layout without
copying the data. In a controlled 20-step experiment, **range writes alone saved 16.5%**.
The full redesign, including buffer reuse and mask preparation, **saved 33.1%** relative to
[released LPD](https://github.com/mit-han-lab/lpd). With each schedule held fixed, every
one of the **51.2 million predicted tokens** matched across 200,000 image pairs.

<p align="center">
  <img src="docs/figures/tile-speed.svg" width="100%" alt="The revised cache cut median time per decoded image by 33.1% on H20. Released LPD-L took 242.49 ms. Reusing buffers with indexed writes took 194.31 ms. Range writes took 162.27 ms. The last two results isolate the 16.5% saving from addressing.">
</p>

<p align="center"><a href="#from-a-patch-to-a-cache-slot">Compare the writers&nbsp;›</a>&emsp;&emsp;<a href="docs/tutorial.md">Reproduce one result&nbsp;›</a></p>

Two properties of LPD guide our kernels. Some patch pairs can never interact, so
[split attention](#when-does-a-specialized-kernel-help) skips their scores. That saved
**10.1%** per decoded image at batch 64. Some keys last only one step, so we also tried
computing them inside attention. [One extra row](#why-one-row-matters) turned a **14.8%
saving into a 14.9% penalty** in a single layer.

### Nine implementations, one benchmark

The fastest program at both batch sizes came from [searching the whole sampler](#what-does-program-search-find).
It combined two neighboring writes and kept the group sizes on the CPU. Among the eight
alternatives, a shared layout won for one image and split attention won for 64.

**The table times sampling for the entire batch** on H20 at 32 steps. Each speedup uses
the indexed baseline in the same column. Values below 1× indicate a slowdown.

| Implementation | Main change | 1 image | Speedup | 64 images | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Baseline | List each destination by index | 353.88 ms | 1.00× | 625.39 ms | 1.00× |
| [Range writes](#from-a-patch-to-a-cache-slot) | Specify consecutive slots together | 340.85 ms | 1.04× | 615.67 ms | 1.02× |
| [Matched layout](#why-share-a-layout) | Write and read by attention head | 306.23 ms | 1.16× | 622.09 ms | 1.01× |
| Layout conversion | Write by head, copy to read by token | 321.46 ms | 1.10× | 633.32 ms | 0.99× |
| Last layer | Compute outputs only for position markers | 349.19 ms | 1.01× | 629.05 ms | 0.99× |
| [Split attention](#when-does-a-specialized-kernel-help) | Skip masked pairs, use fixed tiles and range writes | 339.21 ms | 1.04× | 576.84 ms | 1.08× |
| Direct reader | Read temporary keys from the projection buffer | 389.10 ms | 0.91× | 887.61 ms | 0.70× |
| Fused reader | Compute temporary keys inside attention | 309.10 ms | 1.14× | 1,153.73 ms | 0.54× |
| **[Program search](#what-does-program-search-find)** | **Plan groups and combine writes** | **220.42 ms** | **1.61×** | **530.00 ms** | **1.18×** |

The [benchmark](src/mind_the_cache/results/studies/variants.json) averages 30 trials after
five warmups with LPD-L at 256 × 256 and guidance 5.4. Timing stops before spatial reordering
and pixel decoding. The [20-step cache experiment](#from-a-patch-to-a-cache-slot) includes both.
The [measurement guide](docs/reproduce.md#why-do-the-starting-times-differ) identifies the
reference for each experiment.

## Reproduce

```bash
git clone https://github.com/joseph-mit/mind-the-cache.git
cd mind-the-cache
./reproduce.sh
```

With Bash and Python 3.10 or later, the script creates a virtual environment, installs dependencies,
checks the saved measurements and recomputes the timing comparisons. A CPU is enough.
The first run downloads NumPy, Matplotlib and Pillow. You can rebuild the results without
PyTorch, model weights or an API key.

Each run creates a folder under `reproduction/`. Start with **`results.md`**.

| Output | What to check |
| :--- | :--- |
| `results.md` | Timing tables, uncertainty intervals and image-quality comparisons |
| `table1.csv` and `table4.csv` | Nine headline comparisons and the six estimates of when setup pays off |
| `latency.csv` | Eight paired timing comparisons with uncertainty intervals |
| `sampling.csv` and `writers.csv` | Nine implementations at two batch sizes and 12 comparisons with the reader held fixed |
| `step_pairs.csv` and `schedule_search.csv` | All 28 paired comparisons at 256 pixels and 12 schedule selections at 512 pixels |
| `refinement.csv` and `winners.csv` | Follow-up search results and the program selected in each run |
| `controls.csv` | [Five comparisons](docs/reproduce.md#why-do-the-starting-times-differ) with their reference times, alternatives and source files |
| `figures/` | [All 12 main figures](docs/reproduce.md#rebuild-individual-outputs) in PDF and SVG, three experiment panels, four charts and eleven README graphics |
| `results.json` and `studies.json` | Machine-readable results, including the six process medians behind each replay estimate |
| `verify.txt` | Integrity checks for the measurements and selected programs |

The [tutorial](docs/tutorial.md) reconstructs the 16.5% saving from one change to the cache writer.
The [notebook](notebooks/reproduce.ipynb) runs the analysis and displays the figures. To inspect a
completed run, open [Reproduce results](https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml)
and download the `reproduced-results` artifact.

| Question | Evidence |
| :--- | :--- |
| How does the cache save time? | [Range writes](#from-a-patch-to-a-cache-slot) and [the cost of copying between layouts](#why-share-a-layout) |
| Can two schedules do the same amount of work and draw different images? | [The same patch under two schedules](#which-patches-get-to-see-each-other) |
| When does fusion save time or memory? | [Paired trials](#when-does-a-specialized-kernel-help) and [transfer across GPUs and models](#does-the-choice-transfer) |
| Which edits still help on new inputs? | [Whole-program search](#what-does-program-search-find) |
| When is a 59 ms image worth the setup? | [GPU traces](#where-the-rest-of-the-time-goes) and [the cost of repeated requests](#how-many-images-will-you-request) |

## From a patch to a cache slot

Generating a 256 × 256 image takes 20 steps in our main experiment. Each step fills a group of positions
on a 16 × 16 grid. At first the model knows only **where** to draw. A position marker carries that
information. Once the model samples a token, it knows **what** it drew. The next step puts information
about that token in the marker's old slot.

<p align="center">
  <img src="docs/figures/web/overview.svg" width="100%" alt="At step 15 the red marker in slot 149 specifies where to draw. At step 16 the blue token in the same slot supplies context for later predictions.">
</p>

In a profile of the [released generator](https://github.com/mit-han-lab/lpd), updating the
cache took **29.21 ms** per image on H20. Attention itself took **25.02 ms**.


<p align="center">
  <img src="docs/figures/tile-step.svg" width="100%" alt="In released LPD, saving keys and values cost more than attention. On H20 the four operations took 19.67 ms for projection, 29.21 ms for writing the cache, 25.02 ms for attention and 3.69 ms for output projection, summed over the 24 layers and 20 steps of one image.">
</p>

The [worked example](docs/cache-example.md) shows why the index list `8, 9, 10, 11`
can become two slices. The first, `8:10`, holds sampled tokens. The second, `10:12`,
holds temporary markers. The [search](#what-does-program-search-find) later combined the two into `8:12`.

<p align="center">
  <img src="docs/figures/tile-cache.svg" width="100%" alt="LPD fixes the order in advance. Rows 0 through 7 are in the cache. Rows 8 and 9 hold new tokens and rows 10 and 11 hold temporary markers. Instead of four indices, the writer specifies two consecutive slices.">
</p>

<p align="center"><a href="docs/cache-example.md">Follow a cache write&nbsp;›</a></p>

| What changed? | Before | After | Reduction in time per image |
| :--- | ---: | ---: | ---: |
| Revise buffers, masks, attention and cache writes | 242.49 ms | 162.27 ms | **33.1%** |
| Specify the same destinations with ranges | 194.31 ms | 162.27 ms | **16.5%** |
| Repeat the full comparison at 32 steps | 372.13 ms | 247.97 ms | **33.4%** |

The first two comparisons share seven timing rounds on one H20. Range writes took less time than
indexed writes in every round. The paired 95% interval for that reduction was **10.7–21.4%**.

### Why share a layout?

Attention uses several **heads**, each of which compares patches in a different way.
The operation that creates the keys produces all the heads for one token together
(*token-major*). The operation that reads them often wants many tokens for one head
(*head-major*). Using a different order for each operation required a **44.44 MiB copy**
per image at 20 steps.

![How two ways of storing the same keys affect write and read times. Both matched layouts avoid the copy.](docs/figures/web/layouts.svg)

Sharing an order saved **7.03 ms** at 20 steps and **11.62 ms** at 32. The paired trials
gave no clear preference for either shared order. With each reader held fixed, range writes
also beat indexing in [all 12 combinations of reader, batch and step count](src/mind_the_cache/results/studies/writer_matrix.csv),
saving 7.7–11.4%. [Follow the addresses through both layouts](docs/cache-example.md#layouts).

## When does a specialized kernel help?

### Skip the attention scores that the model will discard

Earlier patches supply context for the next group. Their queries can read content keys.
Position markers can read those keys **and** one another's position keys. A standard mask
excludes forbidden pairs. Our **split attention kernel** skips those pairs and combines the
two partial averages in proportion to their attention weights.

<p align="center">
  <img src="docs/figures/tile-layer.svg" width="100%" alt="Each of 24 layers projects tokens and position markers into queries, keys and values. Tokens keep their cache slots. Only the position markers can use the temporary keys and values. Their outputs predict the next group of tokens.">
</p>

<p align="center"><a href="docs/masks-and-fusion.md">Masks and fusion&nbsp;›</a>&emsp;&emsp;<a href="#why-one-row-matters">Why one row matters&nbsp;›</a></p>

Holding indexed writes fixed, split attention reduced time per decoded image from
15.36 to **13.81 ms** at batch 64 on H20, a **10.1%** saving. Tuning the tile size for
each shape brought it to 13.47 ms. The gain at batch one was just 0.2%.
In a separate four-GPU evaluation, attention ran 1.15× as fast, yet the full job,
including file writes and waits, still took about 17 ms per image.

### Compute temporary keys where they are used

A batch is a set of images generated together. With PyTorch, increasing
the batch from 32 to 64 raised throughput from **71.8 to 81.0 images per second**. The wait
for the batch grew from **445 to 790 ms**.

We tested three ways to read the cache. PyTorch uses its standard attention routine.
Our direct reader takes temporary keys and values straight from a buffer. Our fused
kernel computes them inside the attention operation, saving a trip to that buffer.

**For one image**, fusion took **189.56 ms** versus **199.10 ms** with PyTorch on H20.
Fusion took less time in six of seven matched rounds. The paired 95% interval extends
from an 8.5% saving to a 1.4% increase. **For 16 to 64 images**, PyTorch was fastest
in all 42 rounds of this three-reader comparison.

The two custom kernels change places between 16 and 24 images. We chose **24** for
a closer look because it was the smallest batch we measured where direct reading
beat fusion. Each bar below gives the percentage of direct reading time saved by fusion.

![At batches 1 and 16, fusion saves 21.0% and 5.8% relative to direct reading. At 24 it takes 7.2% longer. Direct reading leads at all larger sizes tested.](docs/figures/web/batches.svg)

### Why one row matters

Batch size counts images. **Rows** count positions processed together within one image.
The kernel works on rectangular blocks called tiles. To isolate the cost of arranging
the rows, we timed one layer with 24 images and held the number of position markers at 20.

![With 12 context rows and 20 markers the attention tile fits in 32 rows. One more row doubles its height to 64. Packing the marker projection changes from a 14.8% saving to a 14.9% penalty.](docs/figures/web/boundary.svg)

Across 20 steps, packing reduced the total number of projection rows from **800 to 448**.
At 32 active rows, projection and attention fit in tiles of the same height. At 33,
attention needed a 64-row tile. Moving the packed results into that larger tile came
with higher register use and over three times as many tensor instructions in the fused kernel.
At 33 and 40 rows the packed version
took longer in **65 of 66** timing blocks across three batch sizes.
[Inspect the counters](docs/masks-and-fusion.md#the-32-row-boundary) · [Repeat the sweep](docs/experiments.md#measure-one-layer)

### Does the choice transfer?

For 24 LPD images, fusing the projection with attention took **7.2% longer** than reading
temporary keys directly on H20. The same change saved **18.0%** on A100 PCIe.
A second generator, [RandAR](https://arxiv.org/abs/2412.01827), retains some position keys for
later steps. Fusion beat direct reading in all four RandAR comparisons below.

<p align="center">
  <img src="docs/figures/web/transfer.svg" width="100%" alt="Relative to direct reading, fusion takes 7.2% longer for 24 LPD images on H20 and saves 18.0% on A100 PCIe. It saves time in all four RandAR comparisons.">
</p>

**Memory and speed on RandAR.** On H20, full fusion saved **36.2%** at batch 16
and **31.0%** at batch 24 (72.22 to 49.81 ms per decoded image) over released RandAR.
It was fastest in all 144 matched rounds. During the separate quality runs,
all three custom readers reduced peak GPU memory by **24.1%** at batch 24 (9,714 to 7,374 MiB)
and **22.7%** at batch 16 (6,868 to 5,309 MiB). [Measurement details →](docs/experiments.md#other-models)

**Choosing a reader for LPD.** Testing four readers on A100 took **519.91 seconds**.
How many requests recover that cost? Here each request returns one batch. Sizes 1, 16, 24
and 64 occur equally often.

| Starting policy | Time saved per request | Approximate requests to break even |
| :--- | ---: | ---: |
| Carry over the H20 choice | 36.51 ms | **14,200** |
| Use PyTorch with range writes | 8.96 ms | **58,000** |

The [analysis](src/mind_the_cache/results/README.md) shows why batch 24 accounts for
70% of the time saved over the H20 choice.

## Does the image change?

Range writes change how the GPU addresses a slot while preserving its contents. Reordering floating-point operations in a fused kernel can change a prediction. Later patches then use that prediction as context.

We compared indexed and combined range writes in batches of 16. An Inception-v3 classifier
describes each image with 2,048 numbers. All 2,048 matched in every one of the 50,000 image pairs
generated with the original and revised writes. [Quality checks →](docs/protocols.md#quality)

Do the pixels agree too? In a separate [16-image comparison](docs/experiments.md#check-the-image-grid)
beginning with a golden retriever, both writers produced the same **4,096 tokens** and
identical decoded pixels. The command `./reproduce.sh --grid` checks both arrays before
assembling the images.

<p align="center">
  <img src="docs/figures/tile-quality.svg" width="100%" alt="Changing the cache writes left every checked score and cache entry unchanged. In a separate test, all 50,000 image pairs matched on the 2,048 Inception-v3 features. Both Fréchet Inception Distance estimates were 2.3664.">
</p>

<p align="center"><a href="docs/protocols.md">Experiment protocols&nbsp;›</a></p>

**Do the specialized kernels preserve image quality?** We paired each method with its own
reference on 50,000 inputs. Lower FID means the generated images more closely match
the reference dataset in feature space.

| Change | Reference FID | New FID | Difference | Paired 95% interval |
| :--- | ---: | ---: | ---: | ---: |
| Combined range write | 2.3664 | 2.3664 | 0 | Identical features |
| Fixed-tile split | 2.3834 | 2.3803 | −0.0031 | [−0.0356, +0.0300] |
| Fused reader | 2.3907 | 2.3970 | +0.0063 | [−0.0259, +0.0418] |

Both kernel intervals include zero. Individual images can still change. In the
[recorded Samoyed run](docs/demo.md#follow-the-tour), the fused reader first changed
one token at step 15. By step 32, **70 of 256** tokens differed.

## Which patches get to see each other?

Moving a group earlier lets later patches use its predictions. We exchanged two runs of groups
while keeping the spatial order and the number of attention scores fixed. The swap replaced
**645 of 30,738** links to earlier tokens. Just **2.1%** of the links changed, yet **213 of 256** positions gained or lost context.

<p align="center">
  <img src="docs/figures/web/regroup.svg" width="100%" alt="The red target patch can see 162 earlier patches with small groups first and 179 with large groups first. Blue outlines mark the extra 17 patches.">
</p>

The red square marks the same patch in both illustrations. The 17 blue outlines mark
additional patches it can use when the larger groups come first.

Across 50,000 matched pairs, putting the larger groups first raised FID from **3.510 to 3.913**, a change of +0.403 [0.328, 0.476]. The difference in latency
was +0.54 ms [−0.51, 1.15]. Counting attention scores predicts neither which patches
supply context nor how well the generator will use them. [Derivation and measurements →](docs/experiments.md#group-boundaries)

## How many steps fit?

At 256 × 256 we varied the step count and the cache implementation independently.
For each of 16, 20, 24 and 32 steps, both implementations saw the same classes, random
seeds and patch orders. Their predictions and the image features used to compute FID
matched in all **50,000 pairs per schedule**. The faster cache won all **120 timing rounds**.

![Released LPD takes 173.80 ms at 16 steps. Our cache takes 154.45 ms at 20 steps and improves FID from 2.5606 to 2.3613.](docs/figures/web/deadline.svg)

**Four additional steps improved quality while saving 19.35 ms per image.** Going from
16 steps with released LPD to 20 with our cache reduced FID by **0.1993** (paired 95% interval
0.1407–0.2572). At 24 and 32 steps the differences from 20 were small and both intervals
included zero. [Compare all four schedules](docs/experiments.md#step-budget).

At **512 × 512**, a timing model ranked 43 of 45 pairs correctly among ten schedules
screened from 48 candidates. At a 504 ms limit, a 40-step schedule finished in 471.69 ms.
The 48-step reference took 557.46 ms. The faster schedule met the deadline, but FID rose
from 2.59 to 4.24 on fresh images. The choice of schedule matters even after the cache
is fast. [Inspect the search and confirmation runs](docs/experiments.md#schedule-search-at-512-pixels).

## What does program search find?

We gave GPT-6.1 Sol **180 GPU seconds per search**, including compilation, correctness
checks and failed proposals. We varied which parts of the sampler it could edit.
All three whole-program searches combined adjacent writes and kept group sizes on
the CPU. On L40S, that reduced waits for a GPU value from **259 to one** per image.

We froze each winning program and tested it on new classes and patch orders on H20.
Against the best of eight handwritten choices, time per decoded image fell from
**42.95 to 39.51 ms** at 20 steps (8.0%) and **65.89 to 59.22 ms** at 32 steps (10.1%).
Each batch contained four images. The whole-program winners led in all six comparisons.

<p align="center">
  <img src="docs/figures/tile-search.svg" width="100%" alt="A search over three functions cut the median from 158.98 to 143.83 ms relative to eight handwritten choices. The example combines adjacent writes and avoids reading group sizes back from the GPU. On new inputs the programs saved 8.0% at 20 steps and 10.1% at 32.">
</p>

<p align="center"><a href="docs/search.md">Program search&nbsp;›</a>&emsp;&emsp;<a href="#what-does-feedback-change">Which edits pass&nbsp;›</a></p>

### What does feedback change?

Starting from a program the first search had already optimized, we gave GPT-6 Astra and GPT-6.1 Sol
three rounds to propose edits. After each round we returned either no information,
the results of the correctness checks, or those checks and the measured times.

![Of 40 edits in rounds two and three, 16 passed without feedback, 38 with validation alone and 40 with validation and timing feedback.](docs/figures/web/feedback.svg)

Without feedback, **16 of 40** later proposals passed. Reporting failures raised that to
**38 of 40**. Adding timings brought it to **40 of 40**. Both models had repeatedly proposed
the same invalid attention edit without feedback. The effect on speed was less clear. On a fresh sampling seed, GPT-6.1 Sol without feedback had the
lowest median (**142.40 ms**). Conventional tuning saved the most time relative to
the starting program within each repeat (**1.63 ms** median saving). It beat Sol without feedback in three of
five repeats and tied in one.

Of 30 follow-up searches, eight kept the original program. Of the 22 that changed it,
**21 chose CUDA Graph replay for the image decoder**. The next experiment measures
a different use of replay, inside the sampler.

[Compare the search strategies](docs/search.md) · [Inspect the selected programs](src/mind_the_cache/search/winners.py)

## Where the rest of the time goes

How quickly can the CPU issue the remaining GPU work? In eager PyTorch, the CPU sends
one operation at a time. If the GPU finishes
before the next operation arrives, it waits. We first prepare the buffers, masks and offsets
for all 20 steps. That brings the median down from **223.37 to 151.31 ms** on H20. We then record the operations
for each step as a CUDA Graph. Replaying those graphs with fresh inputs brings it down to
**58.66 ms**, including the decoder that turns tokens into pixels.

<p align="center">
  <img src="docs/figures/web/replay.svg" width="100%" alt="Each strip follows one request. With step replay the median GPU active fraction rises from 26.4% to 86.4% and gaps longer than ten microseconds fall from 7,615 to three.">
</p>

| Comparison in the replay experiment | Speedup | Paired 95% interval |
| :--- | ---: | ---: |
| Eager PyTorch → prepared sampler with step replay | **3.81×** | 3.73–3.99× |
| Prepared sampler → replay of the same computation | **2.58×** | 2.55–2.69× |

Across the six runs, replay accounted for **54–58%** of the time saved from eager execution
to the final sampler. The GPU still ran about as many kernels per request, **13,230** after
preparation and **13,270** with replay. Gaps longer than ten microseconds fell from
**7,615 to three**.

We timed requests separately with profiling off. Each mode ran in six fresh processes, each
alternating two class and patch-order pairs for 30 requests after warmup. The slowest of the
180 timed requests with step replay took **58.83 ms**. The eager comparison uses cached weights.
For one sample per process, all 256 tokens matched the eager result. On 144 fixed token histories,
all the scores and cache entries we checked matched as well.
[Inspect the protocol](docs/experiments.md#sampler-replay) · [Compare new images](docs/experiments.md#compare-eager-and-replayed-images)

### How many images will you request?

<p align="center">
  <img src="docs/figures/payback.svg" width="100%" alt="Recording and preparing the sampler takes 0.63 seconds. With one image per request, the estimated total time falls below eager PyTorch at image four. Eight images take 1.10 seconds with replay versus 1.79 seconds in eager mode.">
</p>

Preparation and recording cost **0.63 seconds** up front. Once those costs are paid,
the median of 58.66 ms leaves about 41 ms of a 100 ms preview budget for the rest of an application.
For four successive images, preparing the sampler and
running it directly has the lowest estimated total in all six runs. For eight, replay has the
lowest total in all six. Each column below includes setup once.

![Estimated total time for one to eight single-image requests. Eager execution leads for one or two, preparation for three to five, and step replay for six to eight. Dots show how often each choice leads across six runs.](docs/figures/request_costs.svg)

At two requests, the estimates differ by just **1 ms** and the six runs split evenly between
eager execution and preparation. [Try another request count in the notebook](notebooks/reproduce.ipynb).

## Collect new measurements

Use Linux and one visible NVIDIA GPU with CUDA and bfloat16 support. The script downloads
and verifies the LPD-L weights, tokenizer and position orders for image generation.
To run the cache, replay, reader, schedule and step-count experiments together, use one command.

```bash
./reproduce.sh --gpu --graphs --readers --regroup --steps
```

For a single experiment, choose the corresponding option.

```bash
./reproduce.sh --gpu         # cache writes at 20 and 32 steps, then the selected programs
./reproduce.sh --graphs      # six modes, six processes per mode
./reproduce.sh --check-replay 8  # compare tokens and decoded pixels in eight new image pairs
./reproduce.sh --profile     # the graph study plus separate Nsight Systems traces
./reproduce.sh --readers     # compare PyTorch, direct reading and fusion at seven batch sizes
./reproduce.sh --tiles       # time one layer at 31, 32, 33 and 40 rows, without model weights
./reproduce.sh --grid        # compare the 16 token grids and every decoded pixel
./reproduce.sh --regroup     # swap groups at fixed attention counts
./reproduce.sh --steps       # 16, 20, 24 and 32 steps
```

Use [`--check-replay`](docs/experiments.md#compare-eager-and-replayed-images) to check
exact agreement on fresh samples. The two implementations run in separate processes.
The script records which inputs disagree and exits with an error on any mismatch.

Adding `--fid` to `--gpu`, `--regroup` or `--steps` starts a full image-quality evaluation.
The two-writer comparison alone generates 100,000 images. Read the
[experiment guide](docs/experiments.md) for requirements, expected outputs and smaller checks.
The [data guide](docs/reproduce.md) distinguishes timings, saved resamples and published quality summaries.

## Explore the implementation

The [guides](docs/README.md) pair each experiment with its data and source files.

| Question | Read | Inspect |
| :--- | :--- | :--- |
| How does the demo compare two runs? | [Interactive demo](docs/demo.md) | [Playback and recordings](src/mind_the_cache/demo/) |
| How does a step become a write? | [Cache example](docs/cache-example.md) | [Schedules and layouts](src/mind_the_cache/cache/) |
| How does the sampler run on the GPU? | [Experiments](docs/experiments.md) | [Replay, schedules and transfer](src/mind_the_cache/benchmarks/extended/) |
| Which keys can a prediction read? | [Masks and fusion](docs/masks-and-fusion.md) | [Attention kernels](src/mind_the_cache/attention/) |
| Which edits saved time on unseen inputs? | [Program search](docs/search.md) | [Frozen programs](src/mind_the_cache/search/frozen/) |
| How are the numbers checked? | [Measurement protocols](docs/protocols.md) | [Analysis](src/mind_the_cache/results/) · [Tests](tests/) |

### Detailed figures

[Cache and attention](docs/figures/overview.svg) · [GPU traces](docs/figures/replay.svg) · [Patch visibility](docs/figures/regroup.svg) · [Batch timings](docs/figures/reader_batch.svg) · [Transfer](docs/figures/reader_transfer.svg) · [All figures and data](docs/reproduce.md#rebuild-individual-outputs)

## Citation

Joseph Firmansyah, Rongjie Huang, Alexandra Ding, and Saisneha Ghatti.
**Mind the Cache: GPU Attention Kernels for Parallel Autoregressive Image Generation.**
Massachusetts Institute of Technology, 2026. Software, version 1.1.0.

```bibtex
@misc{firmansyah2026mindthecache,
  author       = {Firmansyah, Joseph and Huang, Rongjie and
                  Ding, Alexandra and Ghatti, Saisneha},
  title        = {Mind the Cache: {GPU} Attention Kernels for Parallel
                  Autoregressive Image Generation},
  year         = {2026},
  howpublished = {GitHub},
  note         = {Software, version 1.1.0},
  url          = {https://github.com/joseph-mit/mind-the-cache}
}
```

For the underlying model and prediction schedule, please also cite
[Locality-aware Parallel Decoding for Efficient Autoregressive Image Generation](https://arxiv.org/abs/2507.01957).

## Measurement notes

<p><sub>¹ Cache timings cover sampling through image decoding on one NVIDIA H20 at batch one, with 20 steps, bfloat16 arithmetic and guidance 4.8. Each median covers seven shuffled rounds after two warmups.</sub></p>

<p><sub>² The PyTorch profile averages two single-image requests. Each time sums the operation across 24 layers and 20 steps.</sub></p>

<p><sub>³ The two single-image timings are medians of three searches with a budget of 180 GPU seconds each. GPT-6.1 Sol proposed edits. We evaluated the selected programs on batches of four new inputs.</sub></p>

<p><sub>⁴ We checked token scores and selected cache rows at every step in one 20-step replay and two 32-step replays. The image-quality test compared indexed writes with a combined range write on 50,000 pairs at batch 16, using ImageNet 256 reference statistics.</sub></p>

## License

The code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md)
for upstream implementations. Checkpoints and datasets retain their publishers’ terms.
The opening illustration reveals three photographs in LPD prediction order.
