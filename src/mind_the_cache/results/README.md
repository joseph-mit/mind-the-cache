# Reconstructing a result

[Project](../../../README.md) · [Record index](../../../docs/reproduce.md) · [Experiment protocols](../../../docs/protocols.md)

The analysis starts from two sets of measurements. The [first](data/) contains the cache,
reader and search records. The [second](studies/) covers sampler replay, prediction groups,
step counts, model transfer and the additional controls. Each set has its own checksums.

![Seven timings per reader at batch one and throughput versus time to a complete batch](../../../docs/figures/reader_batch.svg)

## From one row to Figure 8

[reader_sweep.csv](data/reader_sweep.csv) records one reader in one timing round. At each
batch size we take the median time per image over seven rounds. Multiplying the median
by the batch size gives the time to return the batch. Dividing 1,000 by the median gives
the number of images per second.

```python
from statistics import median

from mind_the_cache.results.data import rows

times = [
    float(r["ms_per_image"])
    for r in rows("reader_sweep.csv")
    if r["implementation"] == "contiguous" and int(r["batch"]) == 64
]
assert len(times) == 7
t = median(times)
print(f"{64*t:.0f} ms to return the batch, {1000/t:.0f} images per second")
```

## Where to look

| Module | Responsibility |
| :--- | :--- |
| [integrity.py](integrity.py) | Check file hashes, coverage and consistency with the frozen programs |
| [analysis.py](analysis.py) | Form matched timing comparisons and exact small-sample bootstrap intervals |
| [studies.py](studies.py) | Verify study records, merge overlapping GPU events and compute schedule, transfer and search results |
| [figures.py](figures.py) | Draw the twelve main figures from their records |
| [plots.py](plots.py) | Draw the two summary charts |

The quality comparisons use saved summaries or paired resampling draws, as documented in
the [record index](../../../docs/reproduce.md). The follow-up search medians come from
[refinement.csv](studies/refinement.csv). Empty cells denote unreported measurements.
