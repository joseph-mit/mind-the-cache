# Reconstructing a result

[Project](../../../README.md) · [Record index](../../../docs/reproduce.md) · [Experiment protocols](../../../docs/protocols.md)

The analysis starts from two sets of measurements. The [first](data/) contains the cache,
reader and search records. The [second](studies/) covers sampler replay, prediction groups,
step counts, model transfer and the additional controls. Each set has its own checksums.

![Time saved by fusion relative to direct reading and throughput for three readers](../../../docs/figures/reader_batch.svg)

## When does replay pay for itself?

![The estimated total with replay crosses below eager PyTorch at the fourth image.](../../../docs/figures/payback.svg)

Recording the sampler takes time once. A request pays the cost of running it each time.
For a sequence of single-image requests, estimate total time as setup plus the number of
requests times the median time per image. The inputs to the chart are the per-process setup
times in [execution.csv](studies/execution.csv) and the warm timings in [requests.csv](studies/requests.csv).

| Single-image requests | Eager PyTorch | Step replay | Runs favoring replay, including setup |
| ---: | ---: | ---: | ---: |
| 1 | 0.22 s | 0.69 s | 0 of 6 |
| 4 | 0.89 s | 0.86 s | 4 of 6 |
| 6 | 1.34 s | 0.98 s | 6 of 6 |
| 8 | 1.79 s | 1.10 s | 6 of 6 |

The middle columns use median setup and latency across six campaigns. The final column
repeats the calculation within each campaign, so each process pays its own setup cost.
Each process timed 30 requests after five warmups, alternating two inputs. Run
`mind-the-cache plots --out runs/charts` to rebuild the chart from the records.

## Choosing between three samplers

![One to eight requests with setup. Preparation alone has the lowest estimate in all six runs at four images, replay in all six at eight.](../../../docs/figures/request_costs.svg)

At four requests, replay saves 32 ms against eager execution. Preparing the same sampler
without recording the operations saves a further 110 ms. Preparation costs about 145 ms
up front, compared with 627 ms for replay. Each additional request then costs about
93 ms less with replay. The darker cells use the median setup and median latency.
The dots repeat the comparison within each of the six campaigns, in the same order
in every cell. At two requests the choice splits evenly.

```python
from mind_the_cache.results.studies import execution, request_costs

modes = execution()["modes"]
for name, row in request_costs(modes, 4).items():
    print(name, round(row["estimate_ms"]), "ms", sum(row["lowest_in_campaign"]), "of six runs")
```

**How much does replay contribute?** In the first campaign, eager execution took 222.16 ms,
preparation brought it to 150.81 ms and replay to 58.64 ms. Replay accounts for
`(150.81 − 58.64) / (222.16 − 58.64) = 56.4%` of the total saving in that run. Across
the six campaigns the share ranged from 53.6% to 58.2%. Compute each fraction before
pooling the runs. The six calculations are in `studies.json` under `execution.stages`.

## From timing rounds to Figure 5

Each row of [reader_sweep.csv](data/reader_sweep.csv) records one reader in one timing round.
Match the seven rounds for the direct and fused readers at each batch size.
The bars in Figure 5a show `100 × (1 − median(fused) / median(direct))`.
The negative value at batch 24 means that fusion took 7.2% longer.

For the throughput plot, latency and throughput come from the same observations. At each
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

## When does A100 tuning pay for itself?

One request can return many images. In the A100 study, a cycle of four requests contains
1 + 16 + 24 + 64 = 105 images. The [held-out savings](studies/a100_reader_selection.csv)
are times for entire batches relative to carrying the H20 rule over to A100.

| Images in request | A100 | H20 rule | Tuned reader | Saving per request |
| ---: | :--- | :--- | :--- | ---: |
| 1 | SXM4 | Fused | PyTorch | 3.79 ms |
| 16 | PCIe | Fused | Fused | 0.00 ms |
| 24 | PCIe | Direct | Fused | 101.67 ms |
| 64 | SXM4 | Direct | PyTorch | 40.58 ms |

A cycle saves 146.04 ms. Dividing by four gives **36.51 ms per request**. Batch 24 alone
accounts for 101.67 / 146.04, about 70% of the saving. With a one-time cost of 519.91 s,
the estimate is 519,910 / 36.51 ≈ **14,200 requests**.

The [study summary](studies/a100_tuning.json) supplies the tuning cost and the mean
saving relative to PyTorch with range writes, **8.96 ms per request**. That mean applies
to this particular mix. A different mix requires the corresponding per-batch measurements.

```python
from mind_the_cache.results.studies import tuning_cost

print(tuning_cost()["approximate_requests"])
# {'H20 rule': 14200, 'PyTorch': 58000}
```

## Where to look

| Module | Responsibility |
| :--- | :--- |
| [integrity.py](integrity.py) | Check file hashes, coverage and consistency with the frozen programs |
| [analysis.py](analysis.py) | Form matched timing comparisons and exact small-sample bootstrap intervals |
| [studies.py](studies.py) | Verify study records, merge overlapping GPU events and compute schedule, transfer and search results |
| [experiments.py](experiments.py) | Reconstruct candidate programs, validate paired timings and compute the comparisons in Tables 1 and 4 |
| [web.py](web.py) | Draw the README diagrams and CPU and GPU links |
| [report.py](report.py) | Pair each change with its reference and export the five comparisons to `controls.csv` |
| [figures.py](figures.py) | Draw the twelve main figures from their records |
| [plots.py](plots.py) · [payback.py](payback.py) | Draw the four summary charts, including the animated setup comparison |

The quality comparisons use saved summaries or paired resampling draws, as documented in
the [record index](../../../docs/reproduce.md).

## How to verify the follow-up searches

[Selection records](studies/refinement_runs.csv) give the winning trial and costs
of each main run. [Candidate histories](studies/candidates.json) preserve the trial
order and validity checks. To recover the source, apply the zero-based replacements
in [source_changes.json](studies/source_changes.json) to the
[starting program](../search/frozen/whole-seed-43.txt). The offline verifier checks
the SHA-256 digest of every reconstructed version.

[Confirmation times](studies/confirmation.csv) retain the three requests behind each
median and identify shared timings. The [validation-only runs](studies/feedback_runs.csv)
supply a separate control. The script regenerates [the eight-row comparison](studies/refinement.csv)
from the records and writes it to the output directory at full precision.
[Interpret the paired gains](../../../docs/search.md#five-repeats-on-h20)
