# Sampler and schedule experiments

[Project](../../../../README.md) · [Commands and prerequisites](../../../../docs/experiments.md) · [Analysis](../../results/README.md)

A timing comparison is useful only when its alternatives receive the same inputs.
Each experiment fixes a different part of the generation process. The
[launcher](launch.py) prepares the shared assets and starts the individual runs.

![Device activity above and unprofiled time to a decoded image below. The trace records include profiling overhead.](../../../../docs/figures/replay.svg)

## Which part of generation changes?

| Option | Vary | Hold fixed | Evidence |
| :--- | :--- | :--- | :--- |
| [`--check-replay N`](../../../../docs/experiments.md#compare-eager-and-replayed-images) | Eager execution or replay | Class, order, seed, weights and decoder | Token and pixel agreement for each of N pairs |
| `--graphs` | How the GPU receives work | Sampler workload and decoding boundary | A fresh process per mode in each of six campaigns |
| `--readers` | Where the temporary keys and values are computed | Range writes and group schedule | Fixed-token checks followed by shuffled timing rounds |
| `--regroup` | Which patches share a group | Spatial order and attention counts | Paired timings and optional matched image-quality evaluation |
| `--steps` | Number of prediction steps | Resolution and guidance in the main sweep | Two cache implementations for each schedule |

### Execution

[graph_request.py](graph_request.py) separates setup, numerical checks, warmup and timed
requests. [graph_summary.py](graph_summary.py) compares medians across campaigns.
Profiling uses a separate process because tracing changes the cost of issuing work.

[replay_check.py](replay_check.py) uses the same two sampler implementations for an
additional check after timing. It compares the two records only after verifying that the
workers used the same model, orders, software and requests. The output distinguishes a
change in token IDs from a change in decoded pixels.

### One image or a batch

The [reader sweep](../readers.py) times PyTorch, direct reading and fusion on the same cache.
In the [paired results](../../results/README.md#from-timing-rounds-to-figure-8), each pair
of single-image timings uses the same input. At larger batch sizes, multiply
milliseconds per image by the batch size to recover how long the caller waited.

### The tile boundary

[tiles.py](tiles.py) runs the [projection kernel](tile_kernel.py) with its original
row placement and with the markers packed into 32 rows. Run `./reproduce.sh --tiles`
to time all twelve shapes. [The measurements](../../../../docs/masks-and-fusion.md#the-32-row-boundary)
separate changes in row placement from changes in tile height.

### Token and pixel agreement

[grid.py](grid.py) uses independent random streams for the 16 images in the
[paired grid](../../../../docs/experiments.md#check-the-image-grid). Run
`./reproduce.sh --grid` to compare indexed and consecutive writes. The replay
check above compares execution modes. The two tests isolate different changes.

### Prediction groups

[schedules.py](schedules.py) constructs the controls. [schedule_eval.py](schedule_eval.py)
runs the alternatives on shared inputs. [schedule_stats.py](schedule_stats.py) keeps
corresponding observations together when resampling. Inspect the plan without a GPU
from the repository root after installing the schedule dependencies.

```bash
python -m mind_the_cache.benchmarks.extended.schedules \
    --only reuse --plan-only --out runs/schedule-plan
```

### Time and quality at different step counts

[pareto_orders.py](pareto_orders.py) generates and validates orders.
[pareto.py](pareto.py) records timings and optionally generates samples for Fréchet
Inception Distance. [pareto_stats.py](pareto_stats.py) analyzes new observations.
The 32-step guidance control is separate from the main comparison at fixed guidance.

### Other checkpoints and generators

[transfer.py](transfer.py) loads the native LPD checkpoints and runs the RandAR experiments.
RandAR can retain information about earlier position queries. Compare the
[direct reader](randar_query.py), [full fusion](randar_fused.py) and
[selective fusion](randar_selective.py). The [transfer instructions](../../../../docs/experiments.md#other-models)
list the additional assets and the RandAR revision.

![A retained position key affects a later prediction on RandAR. At batch 24 on H20, selective fusion halves mean score error and costs 34.8 ms per image.](../../../../docs/figures/randar_saved_key.svg)
