"""The three whole-program search winners as audited, static code.

The search let a proposal model (GPT-6.1 Sol) edit three functions of the sampler
evaluator: ``rollout`` (the sampling loop), ``write`` (the cache writer) and
``restore_order`` (the final scatter back to raster order), under a cap of 180 GPU
seconds per policy and replicate, with seeds 41, 42 and 43. Each replicate's winning
program is kept byte for byte in ``frozen/whole-seed-<seed>.txt`` and the original
functions in ``frozen/search-base.txt``. Those files are data: nothing here executes
them. The functions below restate each program's edits so they can be run and tested.

Differences from the frozen text, all deliberate: the device follows ``orders`` instead
of being fixed to CUDA, and the class-embedding and sampling calls are unchanged.

Edits by seed:

========================  ===  ===  ===
edit                       41   42   43
========================  ===  ===  ===
host offsets, no .item()   x    x    x
one spanning cache write   x    x    x
positional embedding view  x    x
mask-token view            x    x
shared mask-token view               x
normalize after slicing         x
uninitialized scatter      x
========================  ===  ===  ===
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
from importlib import resources

FROZEN = {
    "search-base": "cb1acc7b4ba295bed504258535a7ec4785c3fd53bae98cc886dabc6e767963d2",
    41: "ebc0867184c66e9cdc11ed97c932aba4bb4c303b57d0eb221bb82abeefbe3103",
    42: "4e97433981098d26f7d75e79f28b5e808829bad97731ef0a45a583954f843e5f",
    43: "0b9c7d36c53134b0cadd494222965631de46c3ff891cc4b4319a75af02cd3a10",
}


@dataclass(frozen=True)
class Program:
    """Which edits a program applies to the original sampler, writer and scatter."""
    host_offsets: bool = False
    spanning_write: bool = False
    pos_embed_view: bool = False
    mask_token_view: bool = False
    shared_mask_tokens: bool = False
    norm_after_slice: bool = False
    empty_scatter: bool = False


PROGRAMS = {
    "search-base": Program(),
    41: Program(host_offsets=True, spanning_write=True, pos_embed_view=True, mask_token_view=True,
                empty_scatter=True),
    42: Program(host_offsets=True, spanning_write=True, pos_embed_view=True, mask_token_view=True,
                norm_after_slice=True),
    43: Program(host_offsets=True, spanning_write=True, shared_mask_tokens=True),
}
# Ablations that keep the rest of the original program.
ABLATIONS = {
    "write-only": Program(spanning_write=True),
    "rollout-only-41": Program(host_offsets=True, pos_embed_view=True, mask_token_view=True),
}


def frozen_text(name) -> str:
    """The archived program text for a seed (41, 42, 43) or ``"search-base"``."""
    filename = "search-base.txt" if name == "search-base" else f"whole-seed-{name}.txt"
    return resources.files("mind_the_cache.search").joinpath("frozen", filename).read_text()


def verify_frozen() -> dict:
    """SHA-256 of each archived program; raises if any differs from the recorded value."""
    digests = {}
    for name, expected in FROZEN.items():
        digest = hashlib.sha256(frozen_text(name).encode("utf-8")).hexdigest()
        if digest != expected:
            raise ValueError(f"Frozen program {name} has SHA-256 {digest}, expected {expected}")
        digests[name] = digest
    return digests


def original_write(cache, step, k, v):
    # A mismatch materializes only the newly committed rows in the reader layout.
    for dest, src in zip(cache.write, (k, v)):
        dest[:, :, step.past:step.live] = src[:, :, :step.added]
    if cache.read is not cache.write:
        cache.adapt(step)
    for dest, src in zip(cache.read, (k, v)):
        dest[:, :, step.live:step.end] = src[:, :, step.added:]


def spanning_write(cache, step, k, v):
    """One write of rows ``[past, end)`` when reader and writer share storage.

    With different layouts the committed prefix is written, adapted to the reader layout,
    and the temporary suffix is written in reader order, as in :func:`original_write`.
    """
    if cache.read is cache.write:
        for dest, src in zip(cache.write, (k, v)):
            dest[:, :, step.past:step.end] = src
        return
    original_write(cache, step, k, v)


def restore_order(torch, tokens, orders, empty=False):
    """Scatter decoding-order tokens back to raster order.

    ``empty=True`` skips zero-filling the destination; it is correct only when every row of
    ``orders`` is a complete permutation, which the harness validates for each request.
    """
    output = torch.empty_like(tokens) if empty else torch.zeros_like(tokens)
    return output.scatter_(1, orders, tokens)


def rollout(program: Program, model, bsz, cfg=1.0, cfg_schedule="linear", labels=None, temperature=1.0,
            attn_mask=None, top_k=0, top_p=1.0, group_sizes=None, orders=None):
    """The search evaluator's sampling loop with ``program``'s edits applied."""
    import torch

    from mind_the_cache.model import lpd as lpd_module

    device = orders.device
    tokens = torch.zeros(bsz, model.seq_len, dtype=torch.int64, device=device)

    orders_original = orders.clone()
    orders = torch.cat([torch.zeros(bsz, 1, device=orders.device, dtype=orders.dtype), orders + 1], dim=1)
    source = model.pos_embed.expand(bsz, -1, -1) if program.pos_embed_view else model.pos_embed.clone().repeat(bsz, 1, 1)
    pos_embed = torch.gather(source, dim=1, index=orders.unsqueeze(-1).expand(-1, -1, model.pos_embed.shape[2]))

    if labels is not None:
        class_embedding = model.class_emb(labels)
    else:
        class_embedding = model.fake_latent.repeat(bsz, 1)

    if cfg != 1.0:
        class_embedding = torch.cat([class_embedding, model.fake_latent.repeat(bsz, 1)], dim=0)
        pos_embed = torch.cat([pos_embed, pos_embed], dim=0)
        bsz = bsz * 2

    model.enable_kv_cache(max_bs=bsz, max_seq_len=tokens.shape[1], n_cond_tokens=1, device=tokens.device)

    if program.host_offsets:
        sizes = [int(g) for g in group_sizes]
        cumsum = [0, 1]
        for size in sizes:
            cumsum.append(cumsum[-1] + size)
        all_input_pos = torch.arange(cumsum[-1])
    else:
        sizes = torch.tensor(group_sizes, dtype=torch.int, device=device)
        cumsum = torch.cumsum(sizes, dim=0)
        cumsum = torch.cat([torch.tensor([0, 1], dtype=torch.int, device=device), cumsum + 1])
    if program.shared_mask_tokens:
        all_mask_tokens = model.mask_token.expand(bsz, max(sizes), -1)

    for i in range(len(sizes)):
        if i == 0:
            previous_token = class_embedding.unsqueeze(1)
        else:
            previous_token = model.token_emb(tokens[:, cumsum[i] - 1:cumsum[i + 1] - 1])
            if cfg != 1.0:
                previous_token = torch.cat([previous_token, previous_token], dim=0)

        if program.shared_mask_tokens:
            x_mask = all_mask_tokens[:, :sizes[i]]
        elif program.mask_token_view:
            x_mask = model.mask_token.expand(bsz, sizes[i], -1)
        else:
            x_mask = model.mask_token.repeat(bsz, sizes[i], 1)

        x = torch.cat([previous_token, x_mask], dim=1)
        x = x + pos_embed[:, cumsum[i]:cumsum[i + 2], :]
        x = model.z_proj_ln(x)

        if program.host_offsets:
            input_pos = all_input_pos[cumsum[i]:cumsum[i + 2]]
            num_query_tokens = sizes[i]
        else:
            input_pos = torch.arange(cumsum[i], cumsum[i + 2])
            num_query_tokens = int(sizes[i].item())
        num_new_ctx = previous_token.shape[1]

        for block in model.blocks:
            x = block.forward_inference(x, input_pos, attn_mask, num_new_ctx=num_new_ctx,
                                        num_query_tokens=num_query_tokens)

        if program.norm_after_slice:
            x = model.norm(x[:, -sizes[i]:])
        else:
            x = model.norm(x)
            x = x[:, -sizes[i]:]
        logits = model.head(x)

        if cfg_schedule == "linear":
            cfg_iter = 1 + (cfg - 1) * torch.linspace(cumsum[i + 1] - 1, cumsum[i + 1] + logits.shape[1] - 2,
                                                      logits.shape[1], device=device) / (cumsum[-1] - 1)
        elif cfg_schedule == "constant":
            cfg_iter = torch.tensor([cfg], device=device)
        else:
            raise ValueError(f"Unknown cfg_schedule {cfg_schedule!r}")
        if cfg != 1.0:
            cond_logits, uncond_logits = torch.chunk(logits, 2, dim=0)
            B, N, C = cond_logits.shape
            logits = uncond_logits + cfg_iter.unsqueeze(0).unsqueeze(-1).expand(B, N, C) * (cond_logits - uncond_logits)
        else:
            B, N, C = logits.shape

        sampled = lpd_module.sample(logits.reshape(B * N, 1, C), temperature=temperature, top_k=top_k, top_p=top_p)[0]
        tokens[:, cumsum[i + 1] - 1:cumsum[i + 2] - 1] = sampled.reshape(B, N)

    tokens = restore_order(torch, tokens, orders_original, empty=program.empty_scatter)
    model.disable_kv_cache()
    return tokens.long()


def program_for(name) -> Program:
    if name in PROGRAMS:
        return PROGRAMS[name]
    if name in ABLATIONS:
        return ABLATIONS[name]
    raise ValueError(f"Unknown program {name!r}; expected one of {[*PROGRAMS, *ABLATIONS]}")


@contextmanager
def installed(model, name):
    """Replace ``model.sample_tokens`` with the program's rollout for the duration of the block.

    Yields the cache writer to pass to :func:`mind_the_cache.cache.harness.install`.
    """
    from mind_the_cache.cache.harness import override

    program = program_for(name)

    # Spelled out so the harness can bind the request's orders and guidance by name.
    def sample_tokens(bsz, cfg=1.0, cfg_schedule="linear", labels=None, temperature=1.0, attn_mask=None,
                      top_k=0, top_p=1.0, group_sizes=None, orders=None):
        return rollout(program, model, bsz, cfg, cfg_schedule, labels, temperature, attn_mask, top_k, top_p,
                       group_sizes, orders)

    with ExitStack() as stack:
        override(stack, model, "sample_tokens", sample_tokens)
        yield spanning_write if program.spanning_write else original_write
