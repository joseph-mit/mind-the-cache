"""Class-conditional image generation over many batches, with optional FID and Inception Score.

Adapted from the evaluation path of https://github.com/mit-han-lab/lpd (MIT License,
Copyright (c) 2025 MIT HAN Lab). Training is not included. Runs in one process or under
``torchrun``. ``benchmark_mode`` generates exactly the requested number of images (the
last batch may be partial in the image count, never in shape) and skips the pauses that
let distributed file writes settle.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist

from mind_the_cache.attention.registry import available_impls
from mind_the_cache.cache.schedule import group_size_table
from mind_the_cache.model.lpd import parse_group_sizes
from mind_the_cache.model.mask import block_causal_mask


def distributed():
    return dist.is_available() and dist.is_initialized()


def get_world_size():
    return dist.get_world_size() if distributed() else 1


def get_rank():
    return dist.get_rank() if distributed() else 0


def is_main_process():
    return get_rank() == 0


def barrier():
    if distributed():
        dist.barrier()


def init_distributed_mode(args):
    """Join the process group started by ``torchrun``; otherwise run in one process."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ["LOCAL_RANK"])
    else:
        args.distributed = False
        return
    args.distributed = True
    torch.cuda.set_device(args.gpu)
    dist.init_process_group(backend="nccl", init_method=args.dist_url,
                            world_size=args.world_size, rank=args.rank)
    dist.barrier()


def get_args_parser(add_help=False):
    """Generation options, named as in the released LPD scripts."""
    parser = argparse.ArgumentParser("LPD generation", add_help=add_help)
    parser.add_argument("--model", default="lpd_l", choices=("lpd_l", "lpd_xl", "lpd_xxl"))
    parser.add_argument("--img_size", default=256, type=int)
    parser.add_argument("--vqgan_path", type=str, required=True, help="LlamaGen VQ tokenizer checkpoint")
    parser.add_argument("--vqgan_stride", default=16, type=int)
    parser.add_argument("--vqgan_vocab_size", default=16384, type=int)
    parser.add_argument("--pretrained_ckpt", default=None, type=str)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--attn_dropout", type=float, default=0.1)
    parser.add_argument("--proj_dropout", type=float, default=0.1)
    parser.add_argument("--label_drop_prob", default=0.1, type=float)
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument("--output_dir", default="./output_dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=1, type=int)
    parser.add_argument("--class_num", default=1000, type=int)
    parser.add_argument("--eval_bsz", type=int, default=64, help="generation batch size per process")
    parser.add_argument("--num_images", default=50000, type=int)
    parser.add_argument("--cfg", default=1.0, type=float, help="classifier-free guidance scale")
    parser.add_argument("--cfg_schedule", default="linear", choices=("linear", "constant"))
    parser.add_argument("--lpd_order_file", default=None, type=str)
    parser.add_argument("--generation_steps", type=int, default=None)
    parser.add_argument("--attn_impl", default="baseline", choices=available_impls())
    parser.add_argument("--group_sizes", type=str, default="[1] * 256")
    parser.add_argument("--order", type=str, default="random", choices=("random", "lpd"))
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--dist_url", default="env://")
    return parser


def interpolate_pos_embed(state_dict, model, mode="bicubic"):
    """Resize a checkpoint's positional embedding to the model's token grid."""
    pos_embed_checkpoint = state_dict["pos_embed"]
    num_tokens_old = pos_embed_checkpoint.shape[1] - 1
    num_tokens_new = model.pos_embed.shape[1] - 1
    grid_old = int(num_tokens_old ** 0.5)
    grid_new = int(num_tokens_new ** 0.5)
    pos_embed = pos_embed_checkpoint[0, 1:].reshape(1, grid_old, grid_old, -1).permute(0, 3, 1, 2)
    pos_embed = torch.nn.functional.interpolate(pos_embed, size=(grid_new, grid_new), mode=mode)
    pos_embed = pos_embed.permute(0, 2, 3, 1).reshape(1, num_tokens_new, -1)
    return torch.cat([pos_embed_checkpoint[:, :1], pos_embed], dim=1)


def resolve_group_sizes(args):
    if args.generation_steps is not None:
        lookup = group_size_table()
        try:
            args.group_sizes = lookup[f"{args.img_size} resolution"][f"{args.generation_steps} steps"]
        except KeyError:
            raise ValueError(f"No released group sizes for {args.img_size} resolution and "
                             f"{args.generation_steps} steps") from None
    return parse_group_sizes(args.group_sizes)


def create_evaluation_orders(model, order="random", total_samples=50000, lpd_order_file=None, device="cuda"):
    if order == "random":
        return model.sample_orders(bsz=total_samples, device=device)
    if order == "lpd":
        with open(lpd_order_file) as f:
            orders = json.load(f)
        if len(orders) < total_samples:
            raise ValueError(f"{lpd_order_file} holds {len(orders)} orders; {total_samples} are needed")
        return torch.tensor(orders[:total_samples], device=device)
    raise ValueError(f"Unknown order {order!r}")


def save_png(image, path):
    from PIL import Image

    Image.fromarray(image).save(path)


def evaluate(model, vqgan, args, epoch, batch_size=16, log_writer=None, cfg=1.0, benchmark_mode=False):
    """Generate ``args.num_images`` images into ``args.output_dir``.

    With ``log_writer`` (a TensorBoard-style writer) FID and Inception Score are computed
    with torch-fidelity against the ImageNet reference statistics in ``args.fid_stats_file``,
    and the image folder is deleted afterwards.
    """
    model.eval()
    world_size = get_world_size()
    local_rank = get_rank()
    images_per_step = batch_size * world_size
    num_steps = (math.ceil(args.num_images / images_per_step) if benchmark_mode
                 else args.num_images // images_per_step + 1)
    save_folder = os.path.join(args.output_dir, "temp{}-{}cfg{}-topk{}-topp{}-image{}_evaluate".format(
        args.temperature, args.cfg_schedule, cfg, args.top_k, args.top_p, args.num_images))
    if is_main_process():
        print("Save to:", save_folder)
        os.makedirs(save_folder, exist_ok=True)
    barrier()

    class_num = args.class_num
    if args.num_images % class_num:
        raise ValueError("num_images must be a multiple of class_num so every class gets the same count")
    labels_world = np.arange(0, class_num).repeat(args.num_images // class_num)
    labels_world = np.hstack([labels_world, np.zeros(50000)])
    used_time = 0.0
    generated = 0

    group_sizes = resolve_group_sizes(args)
    attn_mask = block_causal_mask(group_sizes, device="cuda")
    device = attn_mask.device
    all_orders = create_evaluation_orders(model, args.order, num_steps * images_per_step, args.lpd_order_file,
                                          device=device)

    for i in range(num_steps):
        if is_main_process():
            print(f"Generation step {i}/{num_steps}")
        lo = world_size * batch_size * i + local_rank * batch_size
        labels = torch.as_tensor(labels_world[lo:lo + batch_size], device=device).long()
        orders = all_orders[lo:lo + batch_size]

        torch.cuda.synchronize()
        start_time = time.time()
        # Without --bf16, CUDA autocast uses its default half precision, as in the released scripts.
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16 if args.bf16 else None):
            tokens = model.sample_tokens(bsz=batch_size, cfg=cfg, cfg_schedule=args.cfg_schedule, labels=labels,
                                         temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                                         group_sizes=group_sizes, attn_mask=attn_mask, orders=orders)
            side = int(tokens.shape[1] ** 0.5)
            images = vqgan.decode_code(tokens, shape=(tokens.shape[0], -1, side, side))

        # The first batch includes compilation and allocator warmup, so it is not timed.
        if i >= 1:
            torch.cuda.synchronize()
            used_time += time.time() - start_time
            generated += batch_size
            if is_main_process():
                print(f"Generating {generated} images takes {used_time:.5f} seconds, "
                      f"{used_time / generated:.5f} sec per image")

        barrier()
        images = ((images.detach().cpu() + 1) / 2).to(torch.float32)
        for b in range(images.size(0)):
            image_id = i * images.size(0) * world_size + local_rank * images.size(0) + b
            if image_id >= args.num_images:
                break
            array = np.round(np.clip(images[b].numpy().transpose([1, 2, 0]) * 255, 0, 255)).astype(np.uint8)
            save_png(array, os.path.join(save_folder, f"{str(image_id).zfill(5)}.png"))

    barrier()
    if not benchmark_mode:
        time.sleep(10)

    metrics = None
    if log_writer is not None:
        import torch_fidelity

        metrics_dict = torch_fidelity.calculate_metrics(
            input1=save_folder, input2=None, fid_statistics_file=args.fid_stats_file,
            cuda=True, isc=True, fid=True, kid=False, prc=False, verbose=False)
        metrics = dict(fid=metrics_dict["frechet_inception_distance"],
                       inception_score=metrics_dict["inception_score_mean"])
        postfix = f"_cfg{cfg}" if cfg != 1.0 else ""
        log_writer.add_scalar(f"fid{postfix}", metrics["fid"], epoch)
        log_writer.add_scalar(f"is{postfix}", metrics["inception_score"], epoch)
        print(f"FID: {metrics['fid']:.4f}, Inception Score: {metrics['inception_score']:.4f}")
        shutil.rmtree(save_folder)

    barrier()
    if not benchmark_mode:
        time.sleep(10)
    return metrics
