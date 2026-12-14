# Mind the Cache · Interactive demo

[**Open live interactive demo**](https://mib.media.mit.edu/lpd-demo-tiBQ2IgQ_YzlxEQf/) · [Watch the video (1:48)](https://joseph-mit.github.io/mind-the-cache/video.html) · [Replay saved runs](https://joseph-mit.github.io/mind-the-cache/)

Choose **Samoyed** on the MIT site and press **Race nine live**. The server runs each method separately so the nine implementations can use the same GPU without competing with one another. The browser plays their timings side by side. Open **Compare → Close-up** and switch from **Range writes** to **Fused reader** to see where the predictions first differ.

The model receives a class label and a seed. For the six built-in recordings, Home and the guided tour use photographs to illustrate prediction order. **Compare** shows the generated images. After a live run or a file import, Home shows the baseline output for the selected batch image. The tours and comparisons follow that same run until you choose another one.

[![Open live interactive demo on MIT’s GPU.](figures/web/live-interactive-demo.svg)](https://mib.media.mit.edu/lpd-demo-tiBQ2IgQ_YzlxEQf/)

The narrated video follows a tiger through one cache update, a recorded race, and the first prediction that changes. It also compares image quality, GPU models and the cost of preparing a sampler for repeated use. To try another subject, choose **Watch the demo** on the interactive site. The one-minute tour follows your selection. If the GPU is busy or offline, the recorded version has the same tour and interactive comparisons. It uses timings and predictions saved on a previous run.

## Follow the tour

The model predicts distant patches in groups. LPD already stores each group in consecutive slots. We use the start and end of each range. The tour advances automatically and runs through the finish. The final chart marks the first token that differs and tracks the number of differing tokens to the final step.

1. **Race.** The baseline lists individual addresses. Range writes supply the endpoints. The search winner combines both ranges and prepares the positions for each step in advance.
2. **LPD.** Follow an image through four stages of Locality-aware Parallel Decoding and compare the nine implementations.
3. **Cache.** Select a patch to find its slot in memory. Advance one step to see its contents replace a temporary position marker.
4. **All nine.** Watch the same input pass through nine implementations. Each card explains a change to the code. Select it to compare timings and token IDs with the baseline.
5. **GPU time.** Replaying a recorded sequence of operations closes gaps between launches. Warm image latency falls from 223.37 to 58.66 ms on the H20.
6. **Setup.** Each request generates one image. The 627 ms spent preparing and recording the GPU work is paid once. Step replay overtakes eager execution at four requests and the prepared sampler at six.
7. **Tokens.** The final comparison follows your subject. For example, in the Samoyed recording, the baseline and fused reader first differ at one position in step 15. By step 32, 70 of 256 token positions differ.

**GPUs & batches** takes 50 seconds. It compares one image with 64, switches GPUs and shows how adding a single row doubles the space reserved for a calculation. The last two experiments change which patches can see one another and examine the edits found by program search.

The four sections stay visible as the demo plays. **Generate** opens the races and saved runs. In **Understand**, [LPD & methods](https://joseph-mit.github.io/mind-the-cache/#guide) shows how patches become an image and what each implementation changes. **Compare** follows the selected image from its first differing token to a [close-up](https://joseph-mit.github.io/mind-the-cache/#pairs). **Explore** covers GPU choice, tile sizes, prediction schedules and program search.

In [Split attention](https://joseph-mit.github.io/mind-the-cache/#retriever), the two images come from the baseline and fixed-tile reader in the selected run. For the recorded Samoyed, 77 of 256 tokens differ, starting at step 15. The three-method race omits this reader. Choose **Run all nine** or open a nine-method recording to see the comparison.

**Three variants on L40S** opens a separate experiment on a golden retriever. The maps show where fixed tiles, tuned tiles and two kernels disagree with the same baseline. Choose **Back to selected run** to return to your subject and batch position.

Use **Full screen** or **F** for a presentation. Adjusting a control pauses the tour. **Resume demo** returns to guided playback. **All 19 experiments** opens the complete collection, including comparisons across devices, batch sizes and generation schedules.

## What the clocks measure

| Experiment | Source | Read the result as |
| :--- | :--- | :--- |
| Six subjects, nine implementations each | RTX PRO 6000 Blackwell Max-Q, one image, 32 steps | One measured request per method, including decoding. The page compares token IDs and the RGB bytes of the final images. |
| H20 study and GPU activity | [H20 timing blocks and traces](reproduce.md) | Separate controlled experiments. The 3.81× speedup compares warm, single-image requests with weights loaded. |
| First difference and close-up | Selected run, same input and random draws | Inspect matching coordinates or jump to each changed token. |
| Split attention | Selected run, baseline and fixed tiles | Red squares locate different token IDs. Timings cover the entire batch. |
| Three variants on L40S | [Paired L40S outputs](../src/mind_the_cache/results/studies/paired_outputs.npz) | Golden retriever, seed 0, 20 steps. Clocks give medians across five timing blocks. |
| Throughput | [H20 sampling benchmark](experiments.md) | Token grids per second. Decoding follows sampling. |
| [Batch sizes](https://joseph-mit.github.io/mind-the-cache/#sweep) | H20, seven batch sizes, 20 steps | Time per decoded image for direct, fused and PyTorch attention. |

A red square marks a changed token at that grid position. A change to one token can affect several image regions when the decoder converts tokens to pixels. The separate RGB check compares hashes of the full decoded images.

The **Search winner** (`ml_patch`) combines cache writes and prepares offsets on the CPU. **Step replay** records GPU operations for repeated use. The [batch experiment](https://joseph-mit.github.io/mind-the-cache/#throughput) compares sampling rates after warmup. The [setup experiment](https://joseph-mit.github.io/mind-the-cache/#payback) includes preparation and image decoding, with batch size fixed at one.

## Save and reopen a run

On a GPU server, choose **Live GPU** to change the subject, seed or batch size. Each method runs alone. After generation, choose **Generate** → **Saved runs** → **Open or save a run** → **Save run**. Open the resulting JSON in the same menu on any computer. The browser reads it locally. The live service and the six built-in recordings share the `cache-race-v2` format.

When you reload the page, the tab tries to restore the current run and image. It uses temporary browser session storage for live and imported outputs. Large batches can exceed the available space. Save the JSON if you want to keep a run or move it between the MIT site and the offline demo.

## Use the local trace viewer

For offline use, double-click `demo.html` in a local copy of this repository. Keep it next to the `src` folder.

With the [package installed](experiments.md), run `mind-the-cache demo` to serve the same tour at [localhost](http://127.0.0.1:8000/). The [schedule and trace viewer](http://127.0.0.1:8000/traces) accepts the separate traces produced by the command below. It also lets you inspect each row of the 20- and 32-step schedules without recording a run.

## Record a trace

```sh
mind-the-cache demo-record --class Samoyed --seed 0 --out traces/samoyed.json
mind-the-cache demo traces/
```

Recording needs an NVIDIA GPU and the [model assets](experiments.md). The recorder checks each cache implementation against released LPD, performs an untimed warmup and shuffles the order of the timed runs. Each CUDA clock starts with the request. It records a timestamp after storing the sampled IDs for each step and one after decoding the image.

The default implementations are `released`, `HH-indexed` and `HH-masked`. Use an ImageNet class ID from 0 to 999 or an exact class name. At [localhost/traces](http://127.0.0.1:8000/traces), select the saved trace to compare the patch order, completion times and token checks.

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

## Photographs

The tiger, scarlet macaw and Samoyed also appear in the [opening illustration](figures/hero.svg). The sea turtle photograph is by [Shane Myers Photography](https://www.shanemyersphoto.com/). [Portland Head lighthouse](https://commons.wikimedia.org/wiki/File:Portland_Head_lighthouse.jpg) is by Kimmann, released under CC0.
