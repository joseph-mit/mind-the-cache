# Third-party notices

## LPD

The model (`src/mind_the_cache/model/lpd.py`, `block.py`, `mask.py`), the group-size table
(`src/mind_the_cache/cache/group_sizes_lookup.json`), the order generator in
`src/mind_the_cache/benchmarks/extended/lpd_order.py` and the generation path in
`src/mind_the_cache/evaluation.py` are adapted from
[mit-han-lab/lpd](https://github.com/mit-han-lab/lpd), Copyright (c) 2025 MIT HAN Lab, under
the MIT License reproduced in [LICENSE](LICENSE).

## LlamaGen

`src/mind_the_cache/model/vqgan.py` and `src/mind_the_cache/model/sampling.py` are adapted,
through LPD, from [FoundationVision/LlamaGen](https://github.com/FoundationVision/LlamaGen),
Copyright (c) 2024 FoundationVision, under the MIT License:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this
> software and associated documentation files (the "Software"), to deal in the Software
> without restriction, including without limitation the rights to use, copy, modify, merge,
> publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
> to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
> INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
> PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
> FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
> DEALINGS IN THE SOFTWARE.

## RandAR

The optional transfer experiment imports the model and tokenizer from a separate
[RandAR](https://github.com/ziqipang/RandAR) checkout. The model, configuration and
weights remain with their publishers. See the [experiment guide](docs/experiments.md)
for the revision and inputs.

## ImageNet class names

`src/mind_the_cache/demo/imagenet_classes.json` lists the ImageNet-1k category names in the
order used by torchvision (`torchvision.models._meta._IMAGENET_CATEGORIES`).

## External assets

Checkpoints, the tokenizer weights, generation orders and FID reference statistics are not
included. `mind-the-cache prepare` downloads them from their publishers and checks their
digests: LPD-L-256 and the orders from MIT HAN Lab on Hugging Face, the tokenizer from
FoundationVision on Hugging Face, and the FID statistics from the LPD repository.
