"""Recreate the retriever-first grid and compare indexed and contiguous cache writes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mind_the_cache.results.studies import document


def compare(reference, candidate):
    """Compare raster-order IDs and uncompressed RGB pixels, before plotting."""
    for name, left, right, shape in zip(("tokens", "pixels"), reference, candidate,
                                        ((16, 256), (16, 256, 256, 3))):
        if left.shape != shape or right.shape != shape or left.dtype != right.dtype:
            raise ValueError(f"Incompatible {name} arrays")
        if left.tobytes() != right.tobytes():
            mismatch = np.flatnonzero((left != right).reshape(16, -1).any(axis=1))
            raise ValueError(f"Different {name} at zero-based image indices {mismatch.tolist()}")
    if candidate[1].dtype != np.uint8:
        raise ValueError("Expected 8-bit RGB pixels")
    return hashlib.sha256(candidate[1].tobytes()).hexdigest()


def generate(model, tokenizer, labels, orders, groups, mask, layout, config):
    import torch

    model.set_cache_layout(layout)
    tokens, pixels = [], []
    batch = config["batch"]
    for start in range(0, len(labels), batch):
        seeds = range(config["seed"] + start, config["seed"] + start + batch)
        streams = [torch.Generator(device="cuda").manual_seed(seed) for seed in seeds]

        def draw(scores):
            # Independent Gumbel noise streams give each image the same draws under both writers.
            u = torch.empty_like(scores, dtype=torch.float32, memory_format=torch.contiguous_format)
            for item, generator in zip(u, streams):
                item.uniform_(1e-6, 1 - 1e-6, generator=generator)
            return (scores.float() - torch.log(-torch.log(u))).argmax(-1)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.sample_tokens(bsz=batch, labels=labels[start:start + batch],
                                      orders=orders[start:start + batch].contiguous(), group_sizes=groups,
                                      attn_mask=mask, cfg=config["cfg"], draw_tokens=draw)
        tokens.append(ids.cpu().numpy())
        pixels.append(tokenizer.decode_codes_to_img(ids, config["image_size"]))
    return np.concatenate(tokens), np.concatenate(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from PIL import Image
    from mind_the_cache.assets import orders_for, resolve
    from mind_the_cache.cache.schedule import load_groups
    from mind_the_cache.model import load_lpd, load_tokenizer
    from mind_the_cache.model.mask import block_causal_mask
    from mind_the_cache.model.orders import load_orders

    config = document("paired_grid")
    paths = resolve(check=True)
    groups = load_groups(config["image_size"], config["steps"])
    labels = torch.tensor([item[0] for item in config["classes"]], device="cuda")
    orders = load_orders(orders_for(config["steps"], paths), 256, len(labels), config["order_offset"], device="cuda")
    mask = block_causal_mask(groups, device="cuda").isfinite()
    model = load_lpd(paths["checkpoint"], trusted=True).to(device="cuda", dtype=torch.bfloat16)
    tokenizer = load_tokenizer(paths["tokenizer"], trusted=True).cuda()
    with torch.inference_mode():
        a, b = [generate(model, tokenizer, labels, orders, groups, mask, layout, config)
                for layout in ("indexed", "consecutive")]
    digest = compare(a, b)
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), config=config,
                  tokens_equal=True, pixels_equal=True, pixel_sha256=digest,
                  matches_recorded_prefix=digest.startswith(config["reported"]["pixel_sha256_prefix"]))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    np.save(args.out / "tokens.npy", b[0], allow_pickle=False)
    grid = b[1].reshape(4, 4, 256, 256, 3).transpose(0, 2, 1, 3, 4).reshape(1024, 1024, 3)
    Image.fromarray(grid).save(args.out / "grid.png")
    print(f"All 4,096 tokens and all pixels matched across writers. Pixel SHA-256: {digest}")
    if not report["matches_recorded_prefix"]:
        print("The two writers agree locally. This run produced different pixels from the archived run.")


if __name__ == "__main__":
    main()
