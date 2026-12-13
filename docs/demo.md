# Mind the Cache · Interactive demo

[Open the interactive demo](https://joseph-mit.github.io/mind-the-cache/) in your browser. Choose a subject, then press **Play comparison**. You can follow the tour without installing anything or connecting to a GPU.

[![Follow a tiger from the first prediction to the finished image.](figures/web/demo.svg)](https://joseph-mit.github.io/mind-the-cache/)

## Try it in 90 seconds

1. **Choose a subject and press Play comparison.** The clock pauses when the first image is ready. Press **Continue** to see whether every token and pixel matched.
2. **Open Understand and click a patch.** The red outline shows where the model puts that patch in memory. Advance one step to see what replaces its temporary marker.
3. **Choose GPU activity, then Setup cost.** Switch from one request to four and then eight. A faster warm run can take longer overall if you only need one image.
4. **Open Compare → First difference.** Step 21 of the Samoyed run contains one changed token. Select **Final step** to see where the two samples diverged.
5. **Open Explore → Tile size.** Increase the row count from 32 to 33. A single extra row changes how much space the kernel reserves.

Press **F** for fullscreen and **Space** to pause or resume playback. Measurement details under each experiment identify the workload, hardware and timing method.

## What the clocks measure

| Experiment | Source | Read the result as |
| :--- | :--- | :--- |
| Six subjects, nine implementations each | RTX PRO 6000 Blackwell Max-Q, one image, 32 steps | One measured request per method, including decoding. The page compares token IDs and the RGB bytes of the final images. |
| H20 study and GPU activity | [H20 timing blocks and traces](reproduce.md) | Separate controlled experiments. The 3.81× speedup compares warm, single-image requests with weights loaded. |
| Close-up | [Paired L40S outputs](../src/mind_the_cache/results/studies/paired_outputs.npz) | Red squares locate different token IDs. A patch can affect nearby pixels during decoding. |
| Batches | [H20 sampling benchmark](experiments.md) | Token grids per second. Decoding follows sampling. |

The first recordings timed most steps just before sampling. The next timestamp confirms that the preceding group finished. The display gives both bounds and reveals the lower count. **Same step** compares the exact token IDs at a common point in the prediction order. The pictures reveal pieces of the final decoded image. The model decodes the complete grid once.

## Save and reopen a run

On a GPU server, choose **Live GPU** to change the subject, seed or batch size. Each method runs alone. After generation, choose **Save run** from the source menu. Open the resulting JSON in the same menu on any computer. The browser reads it locally. The live service and the six built-in recordings share the `cache-race-v2` format.

## Use the local trace viewer

For offline use, double-click `demo.html` in a local copy of this repository. Keep it next to the `src` folder.

With the [package installed](experiments.md), run `mind-the-cache demo` to serve the same tour at [localhost](http://127.0.0.1:8000/). The [schedule and trace viewer](http://127.0.0.1:8000/traces) accepts the separate traces produced by the command below. It also lets you inspect each row of the 20- and 32-step schedules without recording a run.

## Record a trace

```sh
mind-the-cache demo-record --class Samoyed --seed 0 --out traces/samoyed.json
mind-the-cache demo traces/
```

Recording needs an NVIDIA GPU and the [model assets](experiments.md). The recorder checks each cache implementation against released LPD, performs an untimed warmup and shuffles the order of the timed runs. Each CUDA clock starts with the request. It records a timestamp after storing the sampled IDs for each step and one after decoding the image.

The default implementations are `released`, `HH-indexed` and `HH-masked`. Use an ImageNet class ID from 0 to 999 or an exact class name. At [localhost/traces](http://127.0.0.1:8000/traces), select the saved trace to compare the grids and the final images.

## Trace format

A trace is one JSON file with schema `mind-the-cache.demo-trace.v1`:

| Field | Contents |
| --- | --- |
| `class_id`, `class_name` | the ImageNet class, checked against each other |
| `seed`, `order_offset`, `steps`, `cfg` | the request settings |
| `groups`, `order` | the group sizes and the 256 spatial indices in prediction order |
| `runs` | one entry per implementation |
| `runs[].step_end_ms` | one time per step, nondecreasing, from the start of the request |
| `runs[].decode_end_ms` | the time the decoded image was ready |
| `runs[].tokens_sha256`, `runs[].image_png_base64` | the tokens' digest and the image |
| `token_agreement` | `"a|b": true` when runs `a` and `b` produced identical tokens |
| `gpu`, `torch`, `package_version`, `created`, `timing` | provenance |

The server validates every trace when it starts and stops with the reason if one is
malformed. `pytest tests/demo` checks the validation, the class mapping and the server.
