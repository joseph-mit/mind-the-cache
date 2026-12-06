<h1 align="center">Mind the Cache</h1>

<p align="center"><b>Faster Autoregressive Image Generation with a Known Decoding Schedule</b></p>

<p align="center">Joseph Firmansyah · Rongjie Huang · Alexandra Ding · Saisneha Ghatti</p>

<p align="center">
  <a href="#install-and-check-the-published-results">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#run-it-on-a-gpu">Run on a GPU</a> ·
  <a href="docs/reproduce.md">Reproduce</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="#credits-and-license">Cite</a>
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-2b5aa8">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.5%2B-2b5aa8">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-5b6b80">
  <img alt="Built on LPD" src="https://img.shields.io/badge/built%20on-LPD-c2412d">
</p>

[Locality-aware Parallel Decoding (LPD)](https://arxiv.org/abs/2507.01957) can predict two
distant parts of an image in the same step. The corresponding entries sit next to each other
in the attention cache. This package lets you change how the GPU writes and reads those
entries, then measure how long it takes to produce the image.

<p align="center">
  <img src="docs/figures/cache_step.svg" width="760" alt="Cache rows 0 to 7 are committed. One step writes two context rows to slots 8 and 9 and two position queries to slots 10 and 11. Released LPD addresses them with the index list 8, 9, 10, 11; range writes copy into rows 8 to 10 and 10 to 12.">
</p>

Released LPD sends the destinations of new cache rows as a tensor of positions. A range writer
copies into contiguous rows whose bounds the CPU already knows from the decoding schedule.
The model, its weights and the cache contents stay the same. [The cache example](docs/cache-example.md)
walks through a full step.

| On one NVIDIA H20, batch 1 | Time to a decoded image |
| :--- | :--- |
| Released LPD → range writes | 242.49 → 162.27 ms, 33.1% less |
| Index lists → ranges, nothing else changed | 194.31 → 162.27 ms, 16.5% less, faster in 7 of 7 blocks |
| Best handwritten choice → whole-program search | 158.98 → 143.83 ms, 9.5% less |
| Image quality (FID-50K) | 2.3664 for both; all 50,000 Inception features identical |

LPD is by Zhuoyang Zhang, Luke J. Huang, Chengyue Wu, Shang Yang, Kelly Peng, Yao Lu and
Song Han ([code](https://github.com/mit-han-lab/lpd), MIT HAN Lab). This project builds on it.

## Install and check the published results

```sh
git clone https://github.com/joseph-mit/mind-the-cache
cd mind-the-cache
pip install .
mind-the-cache verify-results
mind-the-cache results
```

No GPU, model weights or network access are needed. `verify-results` prints:

```text
Packaged measurements are complete and unmodified: 11 files, 112 cache rows, 214 reader rows, 54 search rows, 4 frozen programs
```

`results` recomputes every comparison below from the stored observations and names the
files it read. Its first lines are:

```text
Cache writes
  Complete image: released LPD vs reusable range writes  [H20, batch 1, 20 steps, 7 blocks]
     242.49 ->    162.27 ms         33.1% less  released -> HH-masked
  Only change index lists to ranges  [H20, batch 1, 20 steps, 7 blocks]
     194.31 ->    162.27 ms         16.5% less  HH-indexed -> HH-masked
      blocks won: 7/7
      interval 95: 10.7% to 21.4% less
```

Python 3.10 or newer is required. The package installs PyTorch and timm, but these two
commands never import them.

## Results

Times are medians of the time to a decoded image (sampler plus VQ decoder), measured on one
NVIDIA H20 with BF16 autocast and classifier-free guidance. Each comparison comes from one
session with seven matched, shuffled timing blocks. Measurements from different sessions are
kept in separate rows and are never combined.

| Comparison | Baseline | Candidate | Change |
| --- | --- | --- | --- |
| Released LPD vs range writes, 20 steps, batch 1 | 242.49 ms | 162.27 ms | 33.1% less |
| Index lists vs ranges only, same buffers and reader | 194.31 ms | 162.27 ms | 16.5% less, faster in 7 of 7 blocks |
| Released LPD vs range writes, 32 steps (confirmation run) | 372.13 ms | 247.97 ms | 33.4% less |
| Best of eight handwritten choices vs whole-program search | 158.98 ms | 143.83 ms | 9.5% less (median of 3 replicates) |

The 95% interval for the 16.5% saving, resampling the seven blocks, is 10.7% to 21.4%. In
five separate fresh processes the same change saved a median of 8.6% within each process.
Image quality is unchanged: FID-50K was 2.3664 for both writers, and all 50,000 Inception
feature vectors matched.

![Dot plot of request times. Released LPD has a median of 242.5 ms, index-list writes 194.3 ms and range writes 162.3 ms.](docs/figures/request_times.svg)

The cache can also be read by a fused Triton kernel. That helps one image at a time and
hurts batches: at batch 1 the medians were 199.10 ms for the PyTorch reader and 189.56 ms for
the fused kernel (the interval includes no change), while the PyTorch reader was fastest in
all 42 blocks at batches 16 to 64.

![Line chart of time per image relative to the PyTorch reader. The fused kernel is 5% faster at batch 1 and 12 to 17% slower from batch 24 to 64.](docs/figures/readers_by_batch.svg)

[Experiment protocols](docs/protocols.md) gives the settings, denominators and sources of
every number, including the reader and transfer results.

## Run it on a GPU

Download and verify the checkpoint, tokenizer and released orders first. This fetches about
1.6 GB from Hugging Face and writes `~/.cache/mind-the-cache/assets.json`
(set `MIND_THE_CACHE_HOME` to choose another folder):

```sh
pip install ".[assets]"
mind-the-cache prepare
```

| Task | Command | Output |
| --- | --- | --- |
| [Generate images](docs/protocols.md#generate-an-image) | `mind-the-cache generate --class Samoyed "golden retriever" --implementation HH-masked --out samples.png` | one PNG, one image per class |
| [Benchmark released, index-list and range writes](docs/protocols.md#time-complete-requests) | `mind-the-cache request --out runs/three-way.json` | a JSON record and a manifest |
| [Time the search winners](docs/search.md) | `mind-the-cache request --preset search --out runs/search.json` | a JSON record and a manifest |
| [View the demo](docs/demo.md) | `mind-the-cache demo` | a local page at http://127.0.0.1:8000 |
| [Reproduce every result](docs/reproduce.md) | see the reproduction map | |

Each candidate must first match released LPD on the same request, step by step, before it is
timed. A candidate that fails is recorded with its reason and left out of the timings. All
GPU commands need an NVIDIA GPU with BF16 support. The kernels need Triton. The published
numbers come from an H20, and other GPUs can rank the readers differently.

`mind-the-cache --help` lists every command, including the reader sweep, the fusion
experiments, the quality runs and the CPU studies.

## Documentation

- [The cache example](docs/cache-example.md): one decoding step, row by row, and where the time goes
- [Masks and fusion](docs/masks-and-fusion.md): what each row may read, the readers and the kernels
- [Experiment protocols](docs/protocols.md): settings, gates and the source of each published number
- [The search winners](docs/search.md): what the whole-program search changed, and how to check it
- [The demo](docs/demo.md): the viewer, recording traces and the trace format
- [Reproduction map](docs/reproduce.md): each result, its data, its command and the hardware it needs

## Layout

```text
src/mind_the_cache/
  model/        LPD, its blocks, masks, sampling and the VQ tokenizer
  attention/    reader registry, Triton kernels and fusion experiments
  cache/        schedules, cache layouts, the install harness and parity gates
  benchmarks/   request timing, reader sweeps, profiles and CPU studies
  search/       search scoring and the frozen whole-program winners
  quality/      FID runs and Inception features
  results/      the published measurements and their offline analysis
  demo/         the local viewer and trace recorder
tests/          CPU tests; tests marked cuda run only on an NVIDIA GPU
```

Run the tests with `pip install ".[dev]"` and `pytest`.

## Credits and license

The model, tokenizer interface and decoding orders come from LPD, and the VQ tokenizer and
sampling code from [LlamaGen](https://github.com/FoundationVision/LlamaGen). The code is
distributed under the MIT License in [LICENSE](LICENSE). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Checkpoints and datasets are not included
and keep their own terms.

If you use this package, please cite LPD and this project ([CITATION.cff](CITATION.cff)):

```bibtex
@article{zhang2025locality,
  title={Locality-aware Parallel Decoding for Efficient Autoregressive Image Generation},
  author={Zhang, Zhuoyang and Huang, Luke J and Wu, Chengyue and Yang, Shang and Peng, Kelly and Lu, Yao and Han, Song},
  journal={arXiv preprint arXiv:2507.01957},
  year={2025}
}
```
