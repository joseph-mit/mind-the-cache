<p align="center">
  <img src="docs/figures/hero.svg" width="100%" alt="Mind the Cache: GPU Attention Kernels for Parallel Autoregressive Image Generation. Photographs of a macaw, tiger and Samoyed appear in the order in which LPD predicts patches. The bars below show the corresponding cache writes.">
</p>

<p align="center">
  <a href="#results">Results</a>&emsp;·&emsp;
  <a href="#reproduce">Reproduce</a>&emsp;·&emsp;
  <a href="docs/README.md">Guides</a>&emsp;·&emsp;
  <a href="docs/tutorial.md">Tutorial</a>&emsp;·&emsp;
  <a href="docs/experiments.md">Experiments</a>&emsp;·&emsp;
  <a href="docs/demo.md">Demo</a>&emsp;·&emsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml"><img src="https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml/badge.svg" alt="Reproduce results"></a>
  <a href="https://github.com/joseph-mit/mind-the-cache/actions/workflows/tests.yml"><img src="https://github.com/joseph-mit/mind-the-cache/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://colab.research.google.com/github/joseph-mit/mind-the-cache/blob/main/notebooks/reproduce.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the notebook in Colab"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-215B92" alt="Python 3.10 or later">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-173F67" alt="MIT License"></a>
</p>

<p align="center">
  To rebuild the figures and tables, run <code>./reproduce.sh</code>.
</p>

<br>

<p align="center">
  <img src="docs/figures/tile-speed.svg" width="100%" alt="The revised LPD-L cache reduced generation time by 33% and matched the original Fréchet Inception Distance (FID). Released LPD 242.49 ms, index-list writes 194.31 ms, range writes 162.27 ms.">
</p>

<p align="center"><a href="#results">Results&nbsp;›</a>&emsp;&emsp;<a href="#reproduce">Reproduce&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-step.svg" width="100%" alt="Inside one step. Saving keys and values cost more than attention itself. Each layer saves the keys and values of every sampled token so later steps can reuse them. This store is the key–value (KV) cache. In released LPD, GPU time per image summed over 24 layers and 20 steps was 19.67 ms for computing queries, keys and values, 29.21 ms for writing the KV cache, 25.02 ms for attention and 3.69 ms for projecting the output. Each layer turns its inputs into queries, keys and values. Attention uses the saved keys and values to predict tokens for the new positions. The new tokens feed the next step, 20 steps in all.">
</p>

<br>

<p align="center">
  <img src="docs/figures/tile-layer.svg" width="100%" alt="Where keys and values go inside a layer. Sampled tokens from the last step and the positions to fill in this step go into the layer, which computes a query, key and value for each. The sampled tokens' keys and values are written to the KV cache after those saved from earlier steps. The temporary keys and values for positions to fill are discarded after the step. Attention gives outputs for the sampled tokens and for the positions to fill. Only the positions read the keys used once. After the last of the 24 layers, tokens are picked for the positions, and they become sampled tokens for the next step.">
</p>

<p align="center"><a href="docs/masks-and-fusion.md">Masks and fusion&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-cache.svg" width="100%" alt="How it works. LPD picks the order before it starts, so before each step we know which cache rows it will fill. Rows 0 to 7 are already in the cache; a step adds rows 8 and 9, which are kept, and query rows 10 and 11, which are dropped after the step. With an index list, each row carries its own destination and the GPU runs a scatter. The GPU can instead copy two slices, [8, 10) and [10, 12).">
</p>

<p align="center"><a href="docs/cache-example.md">Follow a cache write&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-search.svg" width="100%" alt="GPT-6.1 Sol edited three functions in the sampler. Our best hand-tuned version takes 158.98 ms. The model's best program takes 143.83 ms, 9.5 percent less. The edits include one combined write and a Python integer for the group size.">
</p>

<p align="center"><a href="docs/search.md">Program search&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-quality.svg" width="100%" alt="Image quality. Range writes matched released LPD on all token scores and every cache row checked in the 20- and 32-step replays. In a separate test, all 2,048 Inception features matched for each of 50,000 image pairs. Both FID scores were 2.3664.">
</p>

<p align="center"><a href="docs/protocols.md">Experiment protocols&nbsp;›</a></p>

<br>

## Results

**One image in 59 ms.** On an NVIDIA H20, we cut the median time to a decoded image from
**223.37 ms to 58.66 ms**, a **3.81× speedup** over eager PyTorch. The model weights, patch
order and number of sampling steps stay the same. The 33% saving above measures the cache
redesign alone. The 3.81× result includes preparing and replaying the sampler in a separate experiment.

[Locality-aware Parallel Decoding](https://arxiv.org/abs/2507.01957) (LPD) predicts distant patches
together. They can lie on opposite sides of the image and still occupy consecutive slots in the
model’s cache. The prediction schedule tells us where every group will go before the first
patch is drawn. We use it to plan the writes and record the GPU operations for reuse.

| If you want to… | Start with… |
| :--- | :--- |
| Rebuild the results on a laptop | [One command](#reproduce) or the [notebook](notebooks/reproduce.ipynb) |
| Understand the 3.81× speedup | [One cache write](#from-a-patch-to-a-cache-slot) and [a GPU trace](#where-the-rest-of-the-time-goes) |
| See why a change in grouping affects image quality | [The same patch under two schedules](#which-patches-get-to-see-each-other) |
| Choose an attention kernel for a workload | [Paired timings and transfer across GPUs](#when-does-a-specialized-kernel-help) |
| Time a model on your own GPU | [Experiment commands](#collect-new-measurements) |

## Reproduce

```bash
git clone https://github.com/joseph-mit/mind-the-cache.git
cd mind-the-cache
./reproduce.sh
```

With Bash and Python 3.10 or later, this creates a virtual environment, checks the packaged measurements,
recomputes the timing comparisons and redraws **all twelve main figures** in PDF and SVG. The first run downloads the Python dependencies.
The analysis runs on a CPU without model weights.

Open `results.md` inside the new `reproduction/` subdirectory for the tables. The same directory contains
machine-readable results and a `figures/` folder. The [tutorial](docs/tutorial.md) walks through the first
comparison. You can also [run the notebook](notebooks/reproduce.ipynb) or download the output of
[GitHub Actions](https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml).

## From a patch to a cache slot

Generating a 256 × 256 image takes 20 steps in our main experiment. Each step fills a group of positions
on a 16 × 16 grid. At first the model knows only **where** to draw. A position marker carries that
information. Once the model samples a token, it knows **what** it drew. The next step puts information
about that token in the marker's old slot.

<p align="center">
  <img src="docs/figures/overview.svg" width="100%" alt="Follow one outlined patch across steps 15 and 16. Positions 141 through 158 in prediction order change from temporary markers to saved tokens. Two specialized attention kernels reduce copying or skip invisible pairs. Preparation takes the sampler from 223.37 to 151.31 ms, and step replay to 58.66 ms.">
</p>

In a profile of the [released generator](https://github.com/mit-han-lab/lpd), updating the
cache took **29.21 ms** per image on H20. Attention itself took **25.02 ms**.
The [worked example](docs/cache-example.md) explains the first improvement. Given the
destinations `8, 9, 10, 11`, the GPU can copy one slice, `8:12`.

| What changed? | Before | After | Reduction in time per image |
| :--- | ---: | ---: | ---: |
| Released LPD → reusable buffers, prepared masks and range writes | 242.49 ms | 162.27 ms | **33.1%** |
| Only the addresses changed, from a list to a range | 194.31 ms | 162.27 ms | **16.5%** |
| Released LPD → reusable cache at 32 steps | 372.13 ms | 247.97 ms | **33.4%** |

The first two comparisons share seven timing rounds on one H20. Range writes took less time than
indexed writes in every round. The paired 95% interval for that reduction was **10.7–21.4%**.
In a separate test at batch 16, all 50,000 pairs of generated images matched on every one of
the 2,048 features measured by an image classifier. [Quality checks →](docs/protocols.md#quality)

## Where the rest of the time goes

The processor that issues work can leave the GPU waiting between operations. We record each step
as a CUDA Graph, a sequence of GPU operations that can run again with new inputs. The same decoder
turns the final tokens into pixels inside every timed request.

<p align="center">
  <img src="docs/figures/replay.svg" width="100%" alt="The prepared sampler ran 13,230 kernels, with 7,615 gaps longer than ten microseconds. Replaying each step ran 13,270 kernels with just three such gaps. Separate unprofiled timings show all six execution modes and all process medians.">
</p>

| Comparison in the replay experiment | Speedup | Paired 95% interval |
| :--- | ---: | ---: |
| Eager PyTorch → prepared sampler with step replay | **3.81×** | 3.73–3.99× |
| Prepared sampler → replay of the same computation | **2.58×** | 2.55–2.69× |

We ran six fresh processes per mode. Each timed 30 requests after warmup. The faster eager control
kept low-precision weights cached. Replaying the steps recovered its setup cost in an estimated
four requests against that control and six against preparation alone. These comparisons have
their own baselines and measure overlapping changes. [Inspect the replay experiment →](docs/experiments.md#sampler-replay)

## Which patches get to see each other?

Moving a group earlier lets later patches use its predictions. We exchanged two runs of groups
while keeping the spatial order and the number of attention scores fixed. The swap replaced
**645 of 30,738** links to earlier tokens. Just **2.1%** of the links changed, yet they affected
**213 of 256** predictions.

<p align="center">
  <img src="docs/figures/regroup.svg" width="100%" alt="On the illustrated tiger, one patch can see 162 earlier patches with small groups first and 179 with large groups first. Of 256 predictions, 109 see more earlier tokens, 104 see fewer and 43 see the same tokens.">
</p>

The red square marks the same patch in both illustrations. The 17 blue outlines mark
additional patches it can use when the larger groups come first.

To measure image quality, we generated 50,000 matched pairs. A classifier describes each image
with a vector of numbers. Fréchet Inception Distance (FID) compares the means and covariances
of these vectors for generated and real images. Lower is better. Putting the larger groups
first raised FID from **3.510 to 3.913**, a change of +0.403 [0.328, 0.476]. The difference in latency
was +0.54 ms [−0.51, 1.15]. [Derivation and measurements →](docs/experiments.md#group-boundaries)

## When does a specialized kernel help?

Our fused attention kernel computes the temporary keys and values as it needs them. On H20, one
image took a median of **189.56 ms** with fusion and **199.10 ms** with PyTorch. The interval for
the difference includes a tie. At every tested batch size from 16 to 64, PyTorch took less time per
image in all seven rounds.

A storyboard artist can compare many compositions at once. An interactive editor needs one
preview before the next edit. The choice matters even with the same model and GPU. PyTorch
returns a batch of 32 images in **445 ms** and a batch of 64 in **790 ms**. Throughput
rises from **71.8 to 81.0 images per second**.

![At batch one, six of seven paired rounds favor fusion. At batches from 16 to 64, PyTorch leads in throughput.](docs/figures/reader_batch.svg)

### Does the choice transfer?

A second generator, [RandAR](https://arxiv.org/abs/2412.01827), retains some of those keys for later
steps. At batch 24 on H20, full fusion cut time per image from **72.22 to 49.81 ms** relative to
released RandAR. The [kernel guide](docs/masks-and-fusion.md) explains the operations and the
[transfer experiments](docs/experiments.md#other-models) test when the choice changes.

<p align="center">
  <img src="docs/figures/reader_transfer.svg" width="58%" alt="Time per image with fusion relative to direct reading. The LPD batch of 24 takes 7.2% longer on H20 and 18% less time on A100 PCIe. RandAR takes less time with fusion in every comparison.">
</p>

On A100, the time required to choose among four readers was **519.91 seconds**. How long
until that investment pays for itself? In the A100 experiment,
each request returns one batch. Sizes 1, 16, 24 and 64 occur equally often.

| Starting policy | Time saved per request | Approximate requests to break even |
| :--- | ---: | ---: |
| Carry over the H20 choice | 36.51 ms | **14,200** |
| Use PyTorch with range writes | 8.96 ms | **58,000** |

The [analysis](src/mind_the_cache/results/README.md) shows why batch 24 accounts for
70% of the time saved over the H20 choice.

## What does program search find?

Each search had a budget of 180 GPU seconds. A search over the full sampler found two changes
in every run. Each program combined adjacent writes and kept group sizes on the CPU. On new
inputs these programs took **8.0% less time at 20 steps** and **10.1% less at 32 steps** than
the best of eight handwritten choices.

[Compare the search strategies](docs/search.md) · [Inspect the selected programs](src/mind_the_cache/search/winners.py)

## Collect new measurements

Select one or more experiments on a CUDA GPU with bfloat16 support. Use one visible device.
The script downloads and verifies the LPD-L weights, tokenizer and position orders.

```bash
./reproduce.sh --gpu         # cache writes at 20 and 32 steps, then the selected programs
./reproduce.sh --graphs      # six modes, six processes per mode
./reproduce.sh --profile     # the graph study plus separate Nsight Systems traces
./reproduce.sh --readers     # compare PyTorch, direct reading and fusion at seven batch sizes
./reproduce.sh --regroup     # swap groups at fixed attention counts
./reproduce.sh --steps       # 16, 20, 24 and 32 steps
```

Adding `--fid` to `--gpu`, `--regroup` or `--steps` starts a full image-quality evaluation.
The two-writer comparison alone generates 100,000 images. Read the
[experiment guide](docs/experiments.md) for requirements, expected outputs and smaller checks.
The [data guide](docs/reproduce.md) distinguishes timings, saved resamples and published quality summaries.

## Explore the implementation

| Question | Read | Inspect |
| :--- | :--- | :--- |
| How does a step become a write? | [Cache example](docs/cache-example.md) | [Schedules and layouts](src/mind_the_cache/cache/) |
| How does the sampler run on the GPU? | [Experiments](docs/experiments.md) | [Replay, schedules and transfer](src/mind_the_cache/benchmarks/extended/) |
| Which keys can a prediction read? | [Masks and fusion](docs/masks-and-fusion.md) | [Attention kernels](src/mind_the_cache/attention/) |
| Which edits saved time on unseen inputs? | [Program search](docs/search.md) | [Frozen programs](src/mind_the_cache/search/frozen/) |
| How are the numbers checked? | [Measurement protocols](docs/protocols.md) | [Analysis](src/mind_the_cache/results/) · [Tests](tests/) |

## Citation

Use [CITATION.cff](CITATION.cff) or the **Cite this repository** link on GitHub to
export the software citation in BibTeX or APA format. Please also cite
[Locality-aware Parallel Decoding](https://arxiv.org/abs/2507.01957) when building on
the model or prediction schedule.

## Measurement notes

<p><sub>¹ Cache timings cover sampling through image decoding on one NVIDIA H20 at batch one, with 20 steps, bfloat16 arithmetic and guidance 4.8. Each median covers seven shuffled rounds after two warmups.</sub></p>

<p><sub>² The PyTorch profile of released LPD sums GPU time for each operation across all 24 layers and 20 steps of one image.</sub></p>

<p><sub>³ Search times are medians of three runs with a budget of 180 GPU seconds each. GPT-6.1 Sol proposed edits. We evaluated the selected programs on batches of four new inputs.</sub></p>

<p><sub>⁴ We checked token scores and selected cache rows at every step in one 20-step replay and two 32-step replays. The separate image-quality test used 50,000 pairs at batch 16 and the ImageNet 256 reference statistics.</sub></p>

## License

The code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md)
for upstream implementations. Checkpoints and datasets retain their publishers’ terms.
The opening illustration reveals three photographs in LPD prediction order.
