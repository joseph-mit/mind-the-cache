<p align="center">
  <img src="docs/figures/hero.svg" width="100%" alt="Mind the Cache: Rethinking GPU Attention Kernels for Autoregressive Image Generation. Joseph Firmansyah, Rongjie Huang, Alexandra Ding, Saisneha Ghatti. Department of Electrical Engineering and Computer Science, Massachusetts Institute of Technology.">
</p>

<p align="center">
  <a href="#quickstart">Quickstart&nbsp;›</a>&emsp;&emsp;
  <a href="#results">Results&nbsp;›</a>&emsp;&emsp;
  <a href="#run-it-on-a-gpu">Run on a GPU&nbsp;›</a>&emsp;&emsp;
  <a href="docs/reproduce.md">Reproduce&nbsp;›</a>&emsp;&emsp;
  <a href="#citation">Cite&nbsp;›</a>
</p>

<br>

<p align="center">
  <img src="docs/figures/tile-speed.svg" width="100%" alt="Speed. A third less time per image. Released LPD takes 242.49 ms; range writes take 162.27 ms. Of the 80.22 ms removed, 32.04 ms comes from replacing index lists with ranges and 48.18 ms from reusable buffers, mask preparation and the reader.">
</p>

<p align="center"><a href="#results">See every measurement&nbsp;›</a>&emsp;&emsp;<a href="docs/reproduce.md">Reproduce it without a GPU&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-cache.svg" width="100%" alt="How it works. The schedule already knows every address. Rows 0 to 7 are committed; a step writes context rows 8 and 9 and position queries 10 and 11. Before: one index list, 8, 9, 10, 11. After: two ranges, 8 to 10 and 10 to 12.">
</p>

<p align="center"><a href="docs/cache-example.md">Walk through one step&nbsp;›</a>&emsp;&emsp;<a href="docs/masks-and-fusion.md">Masks and kernels&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-search.svg" width="100%" alt="Search. Programs that rewrite the sampler. The best of eight handwritten choices takes 158.98 ms; the searched program takes 143.83 ms, 9.5 percent less.">
</p>

<p align="center"><a href="docs/search.md">See the winning edits&nbsp;›</a></p>

<br>

<p align="center">
  <img src="docs/figures/tile-batch.svg" width="100%" alt="Trade-off. One image, or many. Relative to the PyTorch reader, the fused kernel takes 0.95 times as long at batch 1 and 1.03 to 1.17 times as long from batch 16 to 64.">
</p>

<p align="center"><a href="docs/protocols.md">How each number was measured&nbsp;›</a></p>

<br>

[Locality-aware Parallel Decoding](https://arxiv.org/abs/2507.01957) (LPD) predicts several
distant parts of an image in the same step, and its schedule fixes in advance which cache rows
each step writes. This package uses that to change how the GPU writes and reads the attention
cache, checks every candidate against released LPD step by step, and times the complete image.
LPD is by Zhuoyang Zhang, Luke J. Huang, Chengyue Wu, Shang Yang, Kelly Peng, Yao Lu and
Song Han at MIT HAN Lab ([code](https://github.com/mit-han-lab/lpd)).

<br>

## Quickstart

Reproduce every published comparison on a laptop. No GPU, model weights or network access needed.

```sh
git clone https://github.com/joseph-mit/mind-the-cache
cd mind-the-cache
pip install .
mind-the-cache verify-results
mind-the-cache results
```

`verify-results` checks the packaged measurements and prints:

```text
Packaged measurements are complete and unmodified: 11 files, 112 cache rows, 214 reader rows, 54 search rows, 4 frozen programs
```

`results` recomputes each comparison below from the stored observations, then lists the files it read.
Requires Python 3.10 or newer.

## Results

One NVIDIA H20, BF16, 20 steps, batch 1 unless noted. Times are medians of the time to a decoded
image. Each row is its own matched experiment; rows are never added together.

| Comparison | Baseline (ms) | Candidate (ms) | Reduction |
| :--- | ---: | ---: | ---: |
| Released LPD → range writes | 242.49 | 162.27 | 33.1% |
| Index lists → ranges, nothing else changed | 194.31 | 162.27 | 16.5% |
| Released LPD → range writes, 32 steps | 372.13 | 247.97 | 33.4% |
| Best handwritten choice → searched program | 158.98 | 143.83 | 9.5% |
| PyTorch reader → fused kernel | 199.10 | 189.56 | 4.8% |
| Separate → fused query projection, batch 24, per image | 16.37 | 17.90 | −9.3% |

| Image quality | Released LPD | Range writes |
| :--- | ---: | ---: |
| FID-50K | 2.3664 | 2.3664 |
| Identical Inception features | | 50,000 of 50,000 |

Range writes beat index lists in 7 of 7 blocks, with a 95% block-resampled interval of 10.7% to
21.4%; across five fresh processes the median saving was 8.6%. The fused-kernel interval at
batch 1 includes zero. The last row is a controlled pair that moves only the query projection
into the kernel. The [experiment protocols](docs/protocols.md) give the settings and source of
every number.

## Run it on a GPU

Download and verify the checkpoint, tokenizer and released orders, about 1.6 GB from Hugging Face:

```sh
pip install ".[assets]"
mind-the-cache prepare
```

| Task | Command |
| :--- | :--- |
| Generate images | `mind-the-cache generate --class Samoyed tiger --implementation HH-masked --out samples.png` |
| Time released, index-list and range writes | `mind-the-cache request --out runs/three-way.json` |
| Time the searched programs | `mind-the-cache request --preset search --out runs/search.json` |
| Record and view a demo trace | `mind-the-cache demo-record --class tiger --out traces/tiger.json`, then `mind-the-cache demo traces/` |

Every candidate must match released LPD on the same request, logits and cache rows at every step,
before it is timed. Commands need an NVIDIA GPU with BF16 support; the kernels need Triton. Other
GPUs can rank the readers differently. `mind-the-cache --help` lists every command.

## Documentation

[The cache example](docs/cache-example.md) &nbsp;·&nbsp;
[Masks and fusion](docs/masks-and-fusion.md) &nbsp;·&nbsp;
[Experiment protocols](docs/protocols.md) &nbsp;·&nbsp;
[The search winners](docs/search.md) &nbsp;·&nbsp;
[The demo](docs/demo.md) &nbsp;·&nbsp;
[Reproduction map](docs/reproduce.md)

## Citation

If you use this work, please cite this project and LPD, which it builds on ([CITATION.cff](CITATION.cff)).

```bibtex
@software{firmansyah2026mindthecache,
  title={Mind the Cache: Rethinking GPU Attention Kernels for Autoregressive Image Generation},
  author={Firmansyah, Joseph and Huang, Rongjie and Ding, Alexandra and Ghatti, Saisneha},
  institution={Department of Electrical Engineering and Computer Science, Massachusetts Institute of Technology},
  url={https://github.com/joseph-mit/mind-the-cache},
  year={2026}
}

@article{zhang2025locality,
  title={Locality-aware Parallel Decoding for Efficient Autoregressive Image Generation},
  author={Zhang, Zhuoyang and Huang, Luke J and Wu, Chengyue and Yang, Shang and Peng, Kelly and Lu, Yao and Han, Song},
  journal={arXiv preprint arXiv:2507.01957},
  year={2025}
}
```

<br>

<p><sub>¹ One NVIDIA H20, batch 1, 20 steps, BF16 autocast, classifier-free guidance 4.8. Medians of seven shuffled, matched timing blocks after two warmups per cell, with the sampler and VQ decoder synchronized and loading excluded. The 48.18 ms covers reusable head-major buffers, mask preparation and the attention path, measured together.</sub></p>

<p><sub>² Median of three search replicates (seeds 41 to 43), 180 GPU seconds per policy, proposals by GPT-6.1 Sol. Held-out checks at batch 4. A separate session from note 1.</sub></p>

<p><sub>³ The same H20 and range-written cache, seven blocks per batch size.</sub></p>

<p><sub>The banner photo is an illustration revealed in one 20-step decoding order; it was not generated by LPD. Code under the MIT License (<a href="LICENSE">LICENSE</a>, <a href="THIRD_PARTY_NOTICES.md">notices</a>). Checkpoints and datasets keep their own terms.</sub></p>
