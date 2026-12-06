# The demo

## View it

```sh
mind-the-cache demo
mind-the-cache demo traces/
```

The viewer serves one page at http://127.0.0.1:8000. It binds to the local machine unless you
pass `--host`, runs no GPU work and keeps no state between requests.

The page has two parts. The schedule view shows the cache at any step of the released 20- or
32-step schedule: committed rows, the context rows written at that step, the position queries
and the rows not yet written, with the number of allowed query-key pairs. It needs no traces.

The recorded-runs view plays back traces given on the command line. Each implementation gets
a panel whose token grid fills in at the recorded end of the step that predicted each cell,
then shows the decoded image when its request finished. A table lists the time each run had
its tokens and its image, and marks the fastest.

No traces ship with the package, and the viewer never invents a timing. Without a trace it
shows the schedule view and the command to record one.

## Record a trace

```sh
mind-the-cache demo-record --class Samoyed --seed 0 --out traces/samoyed.json
```

Recording needs an NVIDIA GPU and the prepared assets. For one class, seed and released order
it does the following:

1. Every implementation, by default `released`, `HH-indexed` and `HH-masked`, passes the
   parity gate against released LPD on the same request.
2. The implementations run in shuffled order, each after one untimed warmup.
3. Each run has its own clock: CUDA events from the start of its request to the end of each
   step's prediction and to the end of VQ decoding.

Playback starts every run at time zero. It never mixes the clocks of different runs. Sampling
is not forced during recording, so tokens can differ between runs; the trace states which
pairs produced identical tokens, and the page reports equality only for those checked pairs.

`--class` accepts an ImageNet class ID from 0 to 999 or an exact class name, from the
category list shipped with torchvision. Anything else is rejected.

## Trace format

A trace is one JSON file with schema `mind-the-cache.demo-trace.v1`:

| Field | Contents |
| --- | --- |
| `class_id`, `class_name` | the ImageNet class, checked against each other |
| `seed`, `order_offset`, `steps`, `cfg` | the request settings |
| `groups`, `order` | the group sizes and the raster order of the 256 tokens |
| `runs` | one entry per implementation |
| `runs[].step_end_ms` | one time per step, nondecreasing, from the start of the request |
| `runs[].decode_end_ms` | the time the decoded image was ready |
| `runs[].tokens_sha256`, `runs[].image_png_base64` | the tokens' digest and the image |
| `token_agreement` | `"a|b": true` when runs `a` and `b` produced identical tokens |
| `gpu`, `torch`, `package_version`, `created`, `timing` | provenance |

The server validates every trace when it starts and stops with the reason if one is
malformed. `pytest tests/demo` checks the validation, the class mapping and the server.
