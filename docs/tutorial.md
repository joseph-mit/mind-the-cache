# Tutorial: from a fresh clone to the 33% result

This walks through the project in the order you would meet it: the idea, the numbers, the
code that produces them and a new measurement on a GPU. Parts 1 to 4 run on any computer with
Python 3.10 or later and take about ten minutes. Part 5 needs an NVIDIA GPU.

## 1. The idea

LPD (Locality-aware Parallel Decoding) builds a 256-token image, a 16 by 16 grid, in 20
steps. At each step it predicts a whole group of positions at once, and it fixes the groups
and their order before generation starts.

Each of LPD's 24 layers keeps a KV cache: the keys and values of every token sampled so far,
so later steps can read them without computing them again. Every step writes new rows into
that cache. Released LPD names the destination rows with an index list, such as
`[8, 9, 10, 11]`. Because the order is fixed in advance, the rows a step fills are always
consecutive, so the same write can be named by two numbers, a start and an end. On a GPU
an index list becomes a scatter, while a range becomes a plain copy.

That one change saved 16.5% of the time to make an image. Together with reusable buffers,
precomputed masks and the attention path, the full saving over released LPD was 33.1%. FID
was unchanged, and all 50,000 image pairs had identical Inception features.

## 2. Reproduce the published numbers

```sh
git clone https://github.com/joseph-mit/mind-the-cache
cd mind-the-cache
./reproduce.sh
```

The script creates `.venv`, installs the package and writes a new folder under
`reproduction/` with five things in it:

| File | What it holds |
| --- | --- |
| `verify.txt` | The integrity check of the packaged measurements |
| `results.txt` | Every published comparison, recomputed from the raw timings |
| `results.md` | The same comparisons as a table |
| `results.json` | The same again, for scripts |
| `figures/` | Charts drawn from the measurements |

`verify.txt` should end with:

```text
Packaged measurements are complete and unmodified:
  11 files, 112 cache rows, 214 reader rows, 54 search rows, 4 frozen programs
```

The check compares every data file with its recorded SHA-256 digest and row count, and
confirms that every timed cell passed its parity check (part 5 explains that check).

## 3. Read the output

The first entry of `results.txt` is the headline:

```text
Complete image: released LPD vs reusable range writes  [H20, batch 1, 20 steps, 7 blocks]
   242.49 ->    162.27 ms         33.1% less  released -> HH-masked
```

The bracket gives the workload: the GPU, images per request, decoding steps and the number of
timing blocks. Each number is a median over those blocks. The last column names the two
implementations, which the code calls cells:

| Cell | What it is |
| --- | --- |
| `released` | LPD as published |
| `HH-indexed` | Reusable head-major buffers, written through index lists |
| `HH-masked` | The same buffers, written through ranges and read with one masked attention call |

In a cell name, the first letter is the layout the cache is written in and the second is the
layout it is read in. `H` is head-major storage, `[batch, heads, rows, dim]`, and `N` is
token-major, `[batch, rows, heads, dim]`.

The second entry changes only the addressing, so it measures the write alone:

```text
Only change index lists to ranges  [H20, batch 1, 20 steps, 7 blocks]
   194.31 ->    162.27 ms         16.5% less  HH-indexed -> HH-masked
    blocks won: 7/7
    interval 95: 10.7% to 21.4% less
```

"Blocks won" counts the timing blocks in which ranges were faster. The interval comes from
resampling whole blocks, every possible resample counted exactly, and recomputing both medians.

## 4. Find the change in the code

A step is three numbers, in `src/mind_the_cache/cache/schedule.py`:

```python
@dataclass(frozen=True)
class Step:
    past: int     # rows already committed to the cache
    added: int    # context rows written now: the class row, or last step's tokens
    queries: int  # position queries, discarded after the step
```

From these, `live = past + added` and `end = live + queries`. The range writer is
`Cache.append` in `src/mind_the_cache/cache/layouts.py`:

```python
for dest, src in zip(self.write, (k, v)):
    dest[:, :, step.past:step.live] = src[:, :, :step.added]
...
for dest, src in zip(self.read, (k, v)):
    dest[:, :, step.live:step.end] = src[:, :, step.added:]
```

The index-list control in `src/mind_the_cache/cache/harness.py` makes the same two writes per
tensor with the destinations given as an index tensor instead:

```python
dest[:, :, input_pos[:step.added]] = src[:, :, :step.added]
dest[:, :, input_pos[step.added:]] = src[:, :, step.added:]
```

[The cache example](cache-example.md) works through one step row by row.

Then run the tests:

```sh
.venv/bin/python -m pip install ".[dev]"
.venv/bin/python -m pytest -q
```

Tests marked `cuda` are skipped on a computer without an NVIDIA GPU.

## 5. Measure it again on a GPU

```sh
./reproduce.sh --gpu
```

This downloads the LPD-L checkpoint, the tokenizer and the decoding orders (about 1.6 GB) and
checks each file against its recorded digest. It then times three request sets: released LPD,
index-list writes and range writes at 20 steps, the same at 32 steps, and the three programs
found by the search.

Before any implementation is timed, the benchmark replays the tokens that released LPD sampled
and compares the token scores (logits) and selected cache rows in all 24 layers at every step.
An implementation outside the tolerances is reported as failed and never timed. The script
ends by printing this machine's medians next to the published ones. They are a new session,
so compare them with the published numbers rather than pooling the two. We measured on an
H20, and other GPUs may rank the implementations differently.

`./reproduce.sh --gpu --fid` adds the matched FID-50K comparison: 50,000 images from each
writer, compared feature by feature.

## 6. Where to go next

- [Masks and fusion](masks-and-fusion.md): the attention mask, the readers and the fused kernels
- [Experiment protocols](protocols.md): every setting behind every published number
- [The search winners](search.md): what the model changed and how it was checked
- [The demo](demo.md): a browser view of a recorded decoding run
- [Reproduction map](reproduce.md): which command reproduces which number
