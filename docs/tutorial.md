[Mind the Cache](../README.md) · [Experiments](experiments.md)

# Follow one patch through the cache

How much time can a generator save by replacing a list of addresses with a single range?
In this tutorial you will trace one step of Locality-aware Parallel Decoding (LPD),
reconstruct the comparison on a CPU and locate the code behind it.

## 1. Find the rows

A 256 × 256 image is represented by a grid of 16 × 16 codes, or **tokens**.
The model chooses the next patches in groups. Each of its 24 layers computes a key
and a value for every row. A key determines how much attention a row receives.
A value is the information that row contributes. The key–value (KV) cache keeps
these pairs for use in later steps.

![One decoding step and the measured time spent on each operation across an image](figures/tile-step.svg)

The timings in the illustration are sums across the layers and steps of one image.
They come from a GPU profile of released LPD. A complete request also includes sampling,
the decoder and time between operations.

At step 15, LPD has already drawn 140 tokens. One extra row holds the class label.
The 18 new positions therefore occupy slots 141 through 158. The next step writes
the sampled tokens into those same slots. Follow the outlined patch in the diagram.
It is the ninth of the 18. Counting from slot 141 puts it at **141 + 8 = 149**.
The next step changes the contents of that slot while its address stays fixed.

![Step 15 asks about 18 positions. Step 16 stores the answers and asks about the next group.](figures/overview.svg)

## 2. Reconstruct the timing comparison

```bash
git clone https://github.com/joseph-mit/mind-the-cache.git
cd mind-the-cache
./reproduce.sh --out reproduction/first
```

You need Bash and Python 3.10 or later. The script creates `.venv` and installs the
plotting dependencies. It checks the data before computing the tables. Choose a new output path
on each run, or omit `--out` for a timestamped directory.

| Open under `reproduction/first/` | What to look for |
| :--- | :--- |
| `verify.txt` | Checksums, coverage and archived search programs |
| `controls.csv` | The first two rows share the same final time and have different starting times |
| `results.md` | All tables from this run, including replay, regrouping and transfer |
| `results.txt` and `results.json` | Cache, reader and search comparisons |
| `studies.md` and `studies.json` | Additional studies, uncertainty estimates and numerical checks |
| `figures/` | All twelve main figures in PDF and SVG, plus four summary charts |

![The 18 highlighted tiger patches occupy a single range. The dark blue bar is shortest in every matched round.](figures/cache_write.svg)

The photograph illustrates prediction order. Each group of three bars shows the time
to generate a complete image in one round. Compare the two darker bars to isolate
the effect of changing how the destination addresses are specified.

The three rows below are medians over the same seven rounds on an H20. Each time
covers a single image through pixel decoding.

| Implementation | What the GPU receives | Time |
| :--- | :--- | ---: |
| Released LPD | Original buffers, masks and list of addresses | 242.49 ms |
| `HH-indexed` | Reusable buffers, prepared masks and list of addresses | 194.31 ms |
| `HH-masked` | Same buffers and masks, with consecutive slices | 162.27 ms |

Using the released model as the starting point gives `1 − 162.27 / 242.49 = 33.1%`.
To isolate addressing, compare the last two rows. That gives `1 − 162.27 / 194.31 = 16.5%`.
The two reductions describe the same final implementation with different starting points.

## 3. Inspect the plan on your own machine

Run this from the repository root. It reads the released group sizes without loading any weights.

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from mind_the_cache.cache.schedule import load_groups, steps

plan = steps(load_groups(256, 20))
for number in (15, 16):
    step = plan[number - 1]
    print(number, "new tokens", (step.past, step.live), "markers", (step.live, step.end))
assert plan[14].live == plan[15].past == 141
assert plan[14].end == plan[15].live == 159
PY
```

Ranges exclude their right endpoint. Step 15 writes markers to `[141, 159)`.
Step 16 stores the newly sampled tokens there. A marker tells the model the location of
an empty patch. Its replacement supplies the content of that patch to later predictions.

In the [index-list control](../src/mind_the_cache/cache/harness.py), each destination
has its own entry in a tensor. The [range writer](../src/mind_the_cache/cache/layouts.py)
uses the endpoints directly. For a group occupying rows 8 through 11, the difference
can be checked directly with NumPy in the CPU environment. The GPU kernels use the same indices.

```python
import numpy as np

# One image, two attention heads, twelve slots, three values per slot
indexed = np.zeros((1, 2, 12, 3))
ranged = np.zeros_like(indexed)
source = np.arange(24, dtype=indexed.dtype).reshape(1, 2, 4, 3)

indices = np.array([8, 9, 10, 11])
indexed[:, :, indices] = source
ranged[:, :, 8:12] = source

assert np.array_equal(indexed, ranged)
```

[One step in detail](cache-example.md) gives the visibility rules for these rows.

## 4. Test a change

```bash
.venv/bin/python -m pip install ".[dev,plots]"
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
```

The CPU tests exercise masks, cache layouts, the selected programs, paired analysis
and launch plans. CUDA tests are skipped on a CPU. For new measurements on one
bfloat16-capable NVIDIA GPU, run `./reproduce.sh --gpu`. For the full loop, start with
the [short replay check](experiments.md#sampler-replay).

[Cache example →](cache-example.md) · [Kernel guide](masks-and-fusion.md) · [Data guide](reproduce.md)
