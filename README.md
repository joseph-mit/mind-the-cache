<p align="center">
  <img src="docs/figures/hero.svg" width="100%" alt="Mind the Cache: GPU Attention Kernels for Parallel Autoregressive Image Generation. Photographs of a macaw, tiger and Samoyed appear in the order in which LPD predicts patches. The bars below show the corresponding cache writes.">
</p>

<p align="center">
  <a href="#reproduce"><img src="docs/figures/web/cpu.svg" width="48%" alt="Rebuild results on a CPU"></a>&nbsp;
  <a href="#collect-new-measurements"><img src="docs/figures/web/gpu.svg" width="48%" alt="Run experiments on a GPU"></a>
</p>

<p align="center">
  <a href="https://mib.media.mit.edu/lpd-demo-tiBQ2IgQ_YzlxEQf/"><img src="docs/figures/web/demo.svg" width="97%" alt="Open the live GPU demo at MIT. Choose a subject and run nine versions of LPD."></a>
</p>

<p align="center">
  <a href="https://mib.media.mit.edu/lpd-demo-tiBQ2IgQ_YzlxEQf/"><strong>Run on MIT’s GPU</strong></a>&emsp;·&emsp;<a href="https://joseph-mit.github.io/mind-the-cache/video.html"><strong>Watch the video (1:24)</strong></a>&emsp;·&emsp;<a href="https://joseph-mit.github.io/mind-the-cache/">Replay saved runs</a>
</p>

<p align="center">
  <a href="https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml"><img src="https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml/badge.svg" alt="Reproduce results"></a>
  <a href="https://github.com/joseph-mit/mind-the-cache/actions/workflows/tests.yml"><img src="https://github.com/joseph-mit/mind-the-cache/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://colab.research.google.com/github/joseph-mit/mind-the-cache/blob/main/notebooks/reproduce.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the notebook in Colab"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-215B92" alt="Python 3.10 or later">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-173F67" alt="MIT License"></a>
</p>

## Results

Planning cache writes in advance and replaying each step on the GPU made image generation
**3.81× as fast** as eager PyTorch on one NVIDIA H20.

<p align="center">
  <img src="docs/figures/payback.svg" width="100%" alt="Recording and preparing the sampler takes 0.63 seconds. With one image per request, the estimated total time falls below eager PyTorch at image four. Eight images take 1.10 seconds with replay versus 1.79 seconds in eager mode.">
</p>

**What fits in 100 ms?** A preview that refreshes ten times a second has 100 ms per frame.
After warmup, the median time to generate a 256 × 256 image fell from **223.37 ms to 58.66 ms**,
leaving 41 ms for the rest of the application. Both samplers use the same weights, standard
PyTorch attention and 20 prediction steps. The timer runs until the pixels are ready.

**When does replay pay off?** Preparing the sampler and recording its GPU operations took
0.63 seconds. At the measured rates, replay recovers that cost by the fourth image.
By the sixth, the estimated total favored replay over eager execution in all six runs.

[How replay works](#where-the-rest-of-the-time-goes) · [Compare setup costs](#how-many-images-will-you-request) · [Rebuild the chart](src/mind_the_cache/results/README.md#when-does-replay-pay-for-itself)

**How much does the cache itself save?** An autoregressive generator draws a few patches
at a time, using earlier predictions as context. [Locality-aware Parallel Decoding](https://arxiv.org/abs/2507.01957)
(LPD) decides where to draw before it knows what each patch will contain. In the opening
animation, red outlines mark the patches drawn together. The strip below each photograph
shows their locations in the key–value (KV) cache. Distant patches occupy adjacent slots.

We use that order to write a whole group at once. To isolate the saving, we timed
[released LPD](https://github.com/mit-han-lab/lpd) and two revised cache writers with
replay switched off.

<p align="center">
  <img src="docs/figures/tile-speed.svg" width="100%" alt="The revised cache cut median time per decoded image by 33.1% on H20. Released LPD-L took 242.49 ms. Reusing buffers with indexed writes took 194.31 ms. Range writes took 162.27 ms. The last two results isolate the 16.5% saving from addressing.">
</p>

<p align="center"><a href="#from-a-patch-to-a-cache-slot">Compare the writers&nbsp;›</a>&emsp;&emsp;<a href="docs/tutorial.md">Reproduce one result&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-step.svg" width="100%" alt="In released LPD, saving keys and values cost more than attention. On H20 the four operations took 19.67 ms for projection, 29.21 ms for writing the cache, 25.02 ms for attention and 3.69 ms for output projection, summed over the 24 layers and 20 steps of one image.">
</p>

<br>

<p align="center">
  <img src="docs/figures/tile-layer.svg" width="100%" alt="Each of 24 layers projects tokens and position markers into queries, keys and values. Tokens keep their cache slots. Only the position markers can use the temporary keys and values. Their outputs predict the next group of tokens.">
</p>

<p align="center"><a href="docs/masks-and-fusion.md">Masks and fusion&nbsp;›</a>&emsp;&emsp;<a href="#why-one-row-matters">Why one row matters&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-cache.svg" width="100%" alt="LPD fixes the order in advance. Rows 0 through 7 are in the cache. Rows 8 and 9 hold new tokens and rows 10 and 11 hold temporary markers. Instead of four indices, the writer specifies two consecutive slices.">
</p>

<p align="center"><a href="docs/cache-example.md">Follow a cache write&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-search.svg" width="100%" alt="A search over three functions cut the median from 158.98 to 143.83 ms relative to eight handwritten choices. The example combines adjacent writes and avoids reading group sizes back from the GPU. On new inputs the programs saved 8.0% at 20 steps and 10.1% at 32.">
</p>

<p align="center"><a href="docs/search.md">Program search&nbsp;›</a>&emsp;&emsp;<a href="#what-does-feedback-change">Which edits pass&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-quality.svg" width="100%" alt="Changing the cache writes left every checked score and cache entry unchanged. In a separate test, all 50,000 image pairs matched on the 2,048 Inception-v3 features. Both Fréchet Inception Distance estimates were 2.3664.">
</p>

<p align="center"><a href="docs/protocols.md">Experiment protocols&nbsp;›</a></p>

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
| `refinement.csv` and `winners.csv` | Follow-up search results and the program selected in each run |
| `controls.csv` | [Five comparisons](docs/reproduce.md#why-do-the-starting-times-differ) with their reference times, alternatives and source files |
| `figures/` | [All 12 main figures](docs/reproduce.md#rebuild-individual-outputs) in PDF and SVG, two experiment panels, four charts and nine README graphics |
| `results.json` and `studies.json` | Machine-readable results, including the six process medians behind each replay estimate |
| `verify.txt` | Integrity checks for the measurements and selected programs |

The [tutorial](docs/tutorial.md) reconstructs the 16.5% saving from one change to the cache writer.
The [notebook](notebooks/reproduce.ipynb) runs the analysis and displays the figures. To inspect a
completed run, open [Reproduce results](https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml)
and download the `reproduced-results` artifact.

| Question | Evidence |
| :--- | :--- |
| How can an image take 59 ms? | [One cache write](#from-a-patch-to-a-cache-slot) and [a GPU trace](#where-the-rest-of-the-time-goes) |
| Can two schedules do the same amount of work and draw different images? | [The same patch under two schedules](#which-patches-get-to-see-each-other) |
| When does fusion save time or memory? | [Paired trials](#when-does-a-specialized-kernel-help) and [transfer across GPUs and models](#does-the-choice-transfer) |
| Which edits still help on new inputs? | [Whole-program search](#what-does-program-search-find) |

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
The [worked example](docs/cache-example.md) shows why the index list `8, 9, 10, 11`
can become two slices. The first, `8:10`, holds sampled tokens. The second, `10:12`,
holds temporary markers. The [search](#what-does-program-search-find) later combined the two into `8:12`.

| What changed? | Before | After | Reduction in time per image |
| :--- | ---: | ---: | ---: |
| Revise buffers, masks, attention and cache writes | 242.49 ms | 162.27 ms | **33.1%** |
| Specify the same destinations with ranges | 194.31 ms | 162.27 ms | **16.5%** |
| Repeat the full comparison at 32 steps | 372.13 ms | 247.97 ms | **33.4%** |

The first two comparisons share seven timing rounds on one H20. Range writes took less time than
indexed writes in every round. The paired 95% interval for that reduction was **10.7–21.4%**.
In the quality test we used a combined range write and batches of 16. An Inception-v3 classifier
describes each image with 2,048 numbers. All 2,048 matched in every one of the 50,000 image pairs
generated with the original and revised writes. [Quality checks →](docs/protocols.md#quality)

Do the pixels agree too? In a separate [16-image comparison](docs/experiments.md#check-the-image-grid)
beginning with a golden retriever, both writers produced the same **4,096 tokens** and
identical decoded pixels. The command `./reproduce.sh --grid` checks both arrays before
assembling the images.

## Where the rest of the time goes

In eager execution the CPU sends work to the GPU one operation at a time. If the GPU finishes
before the next operation arrives, it waits. We first prepare the buffers, masks and offsets
for all 20 steps. That brings the median down to **151.31 ms**. We then record the operations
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

Recording a graph costs time up front. For four successive images, preparing the sampler and
running it directly has the lowest estimated total in all six runs. For eight, replay has the
lowest total in all six. Each column below includes setup once.

![Estimated total time for one to eight single-image requests. Eager execution leads for one or two, preparation for three to five, and step replay for six to eight. Dots show how often each choice leads across six runs.](docs/figures/request_costs.svg)

At two requests, the estimates differ by just **1 ms** and the six runs split evenly between
eager execution and preparation. [Try another request count in the notebook](notebooks/reproduce.ipynb).

## Which patches get to see each other?

Moving a group earlier lets later patches use its predictions. We exchanged two runs of groups
while keeping the spatial order and the number of attention scores fixed. The swap replaced
**645 of 30,738** links to earlier tokens. Just **2.1%** of the links changed, yet they affected
**213 of 256** predictions.

<p align="center">
  <img src="docs/figures/web/regroup.svg" width="100%" alt="The red target patch can see 162 earlier patches with small groups first and 179 with large groups first. Blue outlines mark the extra 17 patches.">
</p>

The red square marks the same patch in both illustrations. The 17 blue outlines mark
additional patches it can use when the larger groups come first.

To measure image quality, we generated 50,000 matched pairs. A classifier describes each image
with a vector of numbers. Fréchet Inception Distance (FID) compares the means and covariances
of these vectors for generated and real images. Lower is better. Putting the larger groups
first raised FID from **3.510 to 3.913**, a change of +0.403 [0.328, 0.476]. The difference in latency
was +0.54 ms [−0.51, 1.15]. Counting attention scores predicts neither which patches
supply context nor how well the generator will use them. [Derivation and measurements →](docs/experiments.md#group-boundaries)

## When does a specialized kernel help?

A **batch** is the set of images the GPU generates together. Batch size governs how long a
caller waits and how many images the GPU can produce each second. With PyTorch, increasing
the batch from 32 to 64 raised throughput from **71.8 to 81.0 images per second**. The wait
for the batch grew from **445 to 790 ms**.

We tested three ways to read the cache. PyTorch uses its standard attention routine.
Our direct reader takes temporary keys and values straight from a buffer. Our fused
kernel computes them inside the attention operation, saving a trip to that buffer.

**For one image**, fusion took **189.56 ms** versus **199.10 ms** with PyTorch on H20.
Fusion took less time in six of seven matched rounds. The paired 95% interval extends
from an 8.5% saving to a 1.4% increase. **For 16 to 64 images**, PyTorch was fastest
in all 42 rounds.

The two custom kernels change places between 16 and 24 images. We chose **24** for
a closer look because it was the smallest batch we measured where direct reading
beat fusion. Each bar below gives the percentage of direct reading time saved by fusion.

![At batches 1 and 16, fusion saves 21.0% and 5.8% relative to direct reading. At 24 it takes 7.2% longer. Direct reading leads at all larger sizes tested.](docs/figures/web/batches.svg)

### Why one row matters

Batch size counts images. **Rows** count positions processed together within one image.
The kernel works on rectangular blocks called tiles. To isolate the cost of arranging
the rows, we timed one layer with 24 images and held the number of position markers at 20.

![With 12 context rows and 20 markers the attention tile fits in 32 rows. One more row doubles its height to 64. Packing the marker projection changes from a 14.8% saving to a 14.9% penalty.](docs/figures/web/boundary.svg)

Packing the markers together kept their projection in 32 rows. Once attention needed
64 rows, the GPU had to rearrange the results. At 33 and 40 rows the packed version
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

**Memory and speed on RandAR.** At batch 24 on H20, full fusion cut time per decoded image
from **72.22 to 49.81 ms** relative to released RandAR. During the separate quality runs,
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

## What does program search find?

Each search had a budget of 180 GPU seconds. A search over the full sampler found two changes
in every run. Each program combined adjacent writes and kept group sizes on the CPU.
On L40S, the CPU used to wait **259 times** for a value from the GPU while generating
one image. With the sizes available locally, it waited **once**. On new H20 inputs the programs took **8.0% less time at 20 steps** and **10.1% less at 32 steps** than
the best of eight handwritten choices.

### What does feedback change?

Starting from a program the first search had already optimized, we gave two models
three rounds to propose edits. After each round we returned either no information,
the results of the correctness checks, or those checks and the measured times.

![Of 40 edits in rounds two and three, 16 passed without feedback, 38 with validation alone and 40 with validation and timing feedback.](docs/figures/web/feedback.svg)

The checks helped both models propose valid programs. The timing data had a less
consistent effect. On a fresh sampling seed, GPT-6.1 Sol without feedback had the
lowest median (**142.40 ms**). Conventional tuning saved the most time relative to
the starting program within each repeat (**1.63 ms** median saving). It beat Sol without feedback in three of
five repeats and tied in one.

[Compare the search strategies](docs/search.md) · [Inspect the selected programs](src/mind_the_cache/search/winners.py)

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
