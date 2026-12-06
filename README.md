<p align="center">
  <img src="docs/figures/hero.svg" width="100%" alt="Mind the Cache: Rethinking GPU Attention Kernels for Autoregressive Image Generation. Joseph Firmansyah, Rongjie Huang, Alexandra Ding, Saisneha Ghatti. Department of Electrical Engineering and Computer Science, Massachusetts Institute of Technology. A scarlet macaw, a tiger and a Samoyed appear patch by patch in 20-step decoding orders.">
</p>

<p align="center">
  <a href="#reproduce">Reproduce&nbsp;›</a>&emsp;&emsp;
  <a href="docs/tutorial.md">Tutorial&nbsp;›</a>&emsp;&emsp;
  <a href="#results">Results&nbsp;›</a>&emsp;&emsp;
  <a href="#run-it-on-a-gpu">Run on a GPU&nbsp;›</a>&emsp;&emsp;
  <a href="#citation">Cite&nbsp;›</a>
</p>

<p align="center">
  <a href="https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml"><img src="https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml/badge.svg" alt="Reproduce results"></a>
  <a href="https://github.com/joseph-mit/mind-the-cache/actions/workflows/tests.yml"><img src="https://github.com/joseph-mit/mind-the-cache/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://colab.research.google.com/github/joseph-mit/mind-the-cache/blob/main/notebooks/reproduce.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-1d1d1f" alt="Python 3.10 or later">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1d1d1f" alt="MIT License"></a>
</p>

<p align="center">
  <b>Every number on this page reproduces in one step:</b> <code>./reproduce.sh</code>
</p>

<br>

<p align="center">
  <img src="docs/figures/tile-speed.svg" width="100%" alt="Results. 33 percent less time to make an image with LPD-L, and the same FID. Released LPD 242.49 ms, index-list writes 194.31 ms, range writes 162.27 ms.">
</p>

<p align="center"><a href="#results">The numbers&nbsp;›</a>&emsp;&emsp;<a href="#reproduce">Reproduce in one step&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-step.svg" width="100%" alt="Inside one step. Saving keys and values cost more than attention itself. Each layer saves the keys and values of every sampled token so later steps can reuse them; that store is the KV cache. In released LPD, GPU time per image summed over 24 layers and 20 steps was 19.67 ms for computing queries, keys and values, 29.21 ms for writing the KV cache, 25.02 ms for attention and 3.69 ms for projecting the output. One step: read the tokens sampled so far and the positions to fill; each of the 24 layers turns every input into a query, a key and a value; new keys and values are written to the KV cache; each position to fill reads every saved key and the model picks its token. The new tokens feed the next step, 20 steps in all.">
</p>

<br>

<p align="center">
  <img src="docs/figures/tile-layer.svg" width="100%" alt="Inside one layer: where the keys and values go. Sampled tokens from the last step and the positions to fill in this step go into the layer, which computes a query, key and value for each. The sampled tokens' keys and values are written to the KV cache after those saved from earlier steps. The positions' keys and values are used once and dropped after the step. Attention gives outputs for the sampled tokens and for the positions to fill; only the positions read the keys used once. After the last of the 24 layers, tokens are picked for the positions, and they become sampled tokens for the next step.">
</p>

<p align="center"><a href="docs/masks-and-fusion.md">Masks and kernels&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-cache.svg" width="100%" alt="How it works. LPD picks the order before it starts, so before each step we know which cache rows it will fill. Rows 0 to 7 are already in the cache; a step adds rows 8 and 9, which are kept, and query rows 10 and 11, which are dropped after the step. With an index list, each row carries its own destination and the GPU runs a scatter. With two ranges, 8 to 10 and 10 to 12, it runs a plain copy.">
</p>

<p align="center"><a href="docs/cache-example.md">The write, row by row&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-search.svg" width="100%" alt="Search. We let a model rewrite the sampler. GPT-6.1 Sol edited three functions. Our best hand-tuned version takes 158.98 ms; the model's best program takes 143.83 ms, 9.5 percent less. Its edits: empty_like instead of zeros_like, expand instead of clone and repeat, a Python integer instead of item(), and one cache write instead of two.">
</p>

<p align="center"><a href="docs/search.md">The winning edits&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-quality.svg" width="100%" alt="Image quality. Range writes matched released LPD on all token scores and every cache row checked in the 20- and 32-step replays. In a separate test, all 2,048 Inception features matched for each of 50,000 image pairs. Both FID scores were 2.3664.">
</p>

<p align="center"><a href="docs/protocols.md">How we checked&nbsp;›</a></p>

<br>

[Locality-aware Parallel Decoding](https://arxiv.org/abs/2507.01957) (LPD), from Song Han's
lab at MIT, generates an image a group of tokens at a time and decides the groups before it
starts. We use that to rewrite how the attention cache is written and read on the GPU. We
check each cache implementation against the released model before timing it.
LPD's authors are Zhuoyang Zhang, Luke J. Huang, Chengyue Wu, Shang Yang, Kelly Peng, Yao Lu
and Song Han ([code](https://github.com/mit-han-lab/lpd)).

<br>

## Reproduce

Pick whichever is easiest. The first three need no GPU and no model weights, and each one checks
the measurement files and recomputes every number on this page from the raw timings.

| Where | What to do | What you get |
| :--- | :--- | :--- |
| In your browser | [Open in Colab](https://colab.research.google.com/github/joseph-mit/mind-the-cache/blob/main/notebooks/reproduce.ipynb), then **Runtime → Run all** | The results table and charts, in the notebook |
| On GitHub | Open [Reproduce results](https://github.com/joseph-mit/mind-the-cache/actions/workflows/reproduce.yml) and choose the latest run | The recomputed table on the run's page, and the files to download |
| On your computer | `./reproduce.sh` (or `make reproduce`) | The same files in a new folder under `reproduction/` |
| On a GPU | `./reproduce.sh --gpu` | New timings of every comparison, next to the published ones |

GitHub reruns `./reproduce.sh` on every push to `main`. Collaborators can start a fresh run
with the **Run workflow** button on that page, and anyone else can fork the repository and press
the same button.

On your computer it takes three lines and Python 3.10 or later:

```sh
git clone https://github.com/joseph-mit/mind-the-cache
cd mind-the-cache
./reproduce.sh
```

The script installs the package into `.venv` and writes `verify.txt`, `results.txt`,
`results.md`, `results.json` and the charts. Two lines tell you it worked. The data check ends
with

```text
Packaged measurements are complete and unmodified:
  11 files, 112 cache rows, 214 reader rows, 54 search rows, 4 frozen programs
```

and the first result is the headline of this page:

```text
Complete image: released LPD vs reusable range writes  [H20, batch 1, 20 steps, 7 blocks]
   242.49 ->    162.27 ms         33.1% less  released -> HH-masked
```

[The tutorial](docs/tutorial.md) explains every line of the output. To run the steps yourself:

```sh
pip install .
mind-the-cache verify-results
mind-the-cache results
```

## Results

All timings are from one NVIDIA H20 with BF16, 20 steps and one image at a time, unless the row
says otherwise. Each number is the median time to a finished image. The first two rows use the same seven timing
blocks. The first measures the full change from released LPD. The second isolates the write
by keeping the buffers, attention masks and reader fixed.

| Comparison | Baseline (ms) | Candidate (ms) | Reduction |
| :--- | ---: | ---: | ---: |
| Released LPD → reusable cache with range writes | 242.49 | 162.27 | 33.1% |
| Index lists → ranges, nothing else changed | 194.31 | 162.27 | 16.5% |
| Released LPD → reusable cache with range writes, 32 steps | 372.13 | 247.97 | 33.4% |
| Our best hand-tuned version → the model's best program | 158.98 | 143.83 | 9.5% |
| PyTorch attention → fused kernel | 199.10 | 189.56 | 4.8% |
| Query projection outside → inside the kernel, 24 images | 16.37 | 17.90 | −9.3% |

Ranges beat index lists in all seven timing blocks. Resampling those blocks puts the saving
between 10.7% and 21.4%, and five separate fresh processes gave a median of 8.6%. The fused
kernel's lead at one image is within noise. The last row times a pair that differs only in where
the query projection runs. [How we measured](docs/protocols.md) has the settings behind each row.

### Image quality

In a separate H20 run at batch 16, we paired images by class, prediction order and random seed.
Inception-v3, an image classifier, represents each image with 2,048 numbers called features.
Fréchet Inception Distance (FID) compares the features of generated and real ImageNet images
across the collection. Lower scores indicate a closer match.

| Check | Result |
| :--- | ---: |
| FID on 50,000 images per implementation | 2.3664 for both |
| Pairs matching on all 2,048 features | 50,000 of 50,000 |
| Pixel matches in the first 16 saved images | 16 of 16 |

## Run it on a GPU

```sh
./reproduce.sh --gpu          # timing at 20 and 32 steps, plus the search winners
./reproduce.sh --gpu --fid    # adds the matched FID-50K pair (100,000 images)
```

The script downloads the checkpoint, tokenizer and generation orders (about 1.6 GB from Hugging
Face), checks them against the ones we used, times each comparison and prints the new medians
next to the published ones. To run the pieces by hand:

```sh
pip install ".[assets]"
mind-the-cache prepare
```

```sh
# Generate images
mind-the-cache generate --class Samoyed tiger --implementation HH-masked \
    --out samples.png

# Time released LPD, index-list writes and range writes
mind-the-cache request --out runs/three-way.json

# Time the model's programs
mind-the-cache request --preset search --out runs/search.json

# Record a demo, then play it back in the browser
mind-the-cache demo-record --class tiger --out traces/tiger.json
mind-the-cache demo traces/
```

Before timing a request, we replay the tokens sampled by released LPD. At each step we compare
the token scores (logits) and selected cache rows in all 24 layers. The benchmark times only
implementations that pass the [numerical checks](docs/protocols.md#time-complete-requests).

You'll need an NVIDIA GPU with BF16 support, plus Triton for the custom kernels. We measured
on an H20. Other GPUs may rank the kernels differently. Run `mind-the-cache --help` for the
full list of commands.

## Requirements

| | Without a GPU | On a GPU |
| :--- | :--- | :--- |
| Python | 3.10 or later | 3.10 or later |
| Hardware | Any computer | An NVIDIA GPU with BF16; we measured on an H20 |
| Software | Installed by `./reproduce.sh` | PyTorch with CUDA, and Triton for the custom kernels |
| Downloads | None | About 1.6 GB of model files, checked against recorded digests |

On Windows, run the script from WSL or Git Bash, or use the Colab notebook.

## Repository layout

```text
reproduce.sh              one command for everything on this page
notebooks/reproduce.ipynb the same, in Colab or Jupyter
src/mind_the_cache/
  model/                  LPD-L: transformer blocks, masks, decoding orders, sampling, VQGAN
  cache/                  the KV cache: step plan, layouts, writers and the parity check
  attention/              attention readers, including the Triton kernels
  benchmarks/             timed requests, the cache study, reader sweeps, profiles
  search/                 the program search and its three winners, frozen and checksummed
  quality/                matched FID and Inception features
  results/                the packaged measurements and the code that recomputes the tables
  demo/                   the browser view of a recorded decoding run
  cli.py                  the mind-the-cache command
tests/                    unit tests; those marked cuda run only with an NVIDIA GPU
docs/                     the tutorial, protocols and the pages below
```

## Documentation

| Page | What it covers |
| :--- | :--- |
| [Tutorial](docs/tutorial.md) | From a fresh clone to the 33% result: the idea, the output, the code, a GPU run |
| [The cache example](docs/cache-example.md) | One decoding step, row by row, and the cache layouts |
| [Masks and fusion](docs/masks-and-fusion.md) | The attention mask, the two readers and the fused kernels |
| [Experiment protocols](docs/protocols.md) | Every setting behind every published number |
| [The search winners](docs/search.md) | What the model changed in the sampler, and how each edit was checked |
| [The demo](docs/demo.md) | A browser view of a recorded decoding run |
| [Reproduction map](docs/reproduce.md) | Which file holds each result, and which command reproduces it |

## Citation

If this is useful to you, please cite it along with LPD ([CITATION.cff](CITATION.cff)).

```bibtex
@software{firmansyah2026mindthecache,
  title={Mind the Cache: Rethinking GPU Attention Kernels
         for Autoregressive Image Generation},
  author={Firmansyah, Joseph and Huang, Rongjie and
          Ding, Alexandra and Ghatti, Saisneha},
  institution={Department of Electrical Engineering and Computer Science,
               Massachusetts Institute of Technology},
  url={https://github.com/joseph-mit/mind-the-cache},
  year={2026}
}

@article{zhang2025locality,
  title={Locality-aware Parallel Decoding for Efficient
         Autoregressive Image Generation},
  author={Zhang, Zhuoyang and Huang, Luke J and Wu, Chengyue and
          Yang, Shang and Peng, Kelly and Lu, Yao and Han, Song},
  journal={arXiv preprint arXiv:2507.01957},
  year={2025}
}
```

<br>

<p><sub>¹ One NVIDIA H20, one image, 20 steps, BF16, guidance scale 4.8. Medians of seven timing blocks run in shuffled order, each after two warmups. The clock covers sampling and decoding, not loading.</sub></p>

<p><sub>² PyTorch profiler on released LPD: one H20, one image, BF16, 20 steps. Each bar is GPU time for that operation, summed over all layers and steps.</sub></p>

<p><sub>³ Median of three search runs (seeds 41 to 43), each capped at 180 GPU seconds, with edits proposed by GPT-6.1 Sol. The unseen inputs were batches of four. Measured separately from note 1.</sub></p>

<p><sub>⁴ We checked logits and selected cache rows at every step of one 20-step and two 32-step replays. In each layer we checked the first row, both sides of the boundary between old and new context, and the last new context row. FID uses the ADM ImageNet 256 reference statistics.</sub></p>

<p><sub>The macaw, tiger and Samoyed at the top are photographs, each shown in a 20-step decoding order. LPD did not generate them. Code under the MIT License (<a href="LICENSE">LICENSE</a>, <a href="THIRD_PARTY_NOTICES.md">notices</a>). Checkpoints and datasets keep their own terms.</sub></p>
