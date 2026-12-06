"""Teacher-forced CPU replay using the real LPD embeddings, blocks and head.

This driver replaces only the CUDA-specific sampler loop. Token IDs are frozen in
spatial order; neither sampling nor the VQ image decoder belongs to this workload.
"""
import argparse
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.cache.harness import TABLE_CELL, bind_request, install
from mind_the_cache.cache.layouts import CELLS
from mind_the_cache.cache.schedule import load_groups, steps

from mind_the_cache.model.lpd import LPD

PACKAGE = Path(__file__).resolve().parents[1]

ATOL = 2e-5
RTOL = 2e-5


@dataclass(frozen=True)
class Config:
    resolution: int = 256
    width: int = 64
    layers: int = 2
    heads: int = 4
    vocab: int = 128
    classes: int = 10
    output_batch: int = 2
    cfg: float = 4.8
    seed: int = 41
    threads: int = 1


def configure(config):
    if min(config.width, config.layers, config.heads, config.output_batch, config.threads) < 1:
        raise ValueError("Model dimensions, batch and threads must be positive")
    if config.width % config.heads:
        raise ValueError("Width must be divisible by heads")
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)


def make_model(config):
    configure(config)
    return LPD(img_size=config.resolution, decoder_embed_dim=config.width,
               decoder_depth=config.layers, decoder_num_heads=config.heads, mlp_ratio=2,
               class_num=config.classes, vqgan_vocab_size=config.vocab,
               norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
               attn_dropout=0, proj_dropout=0, attn_impl="baseline").cpu().float().eval()


def weight_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def request(config, length, request_id=0):
    generator = torch.Generator().manual_seed(config.seed + 1009 * (request_id + 1))
    orders = torch.stack([torch.randperm(length, generator=generator) for _ in range(config.output_batch)])
    tokens = torch.randint(config.vocab, (config.output_batch, length), generator=generator)
    labels = torch.arange(config.output_batch) % config.classes
    return orders, tokens, labels


class Replay:
    """Reusable geometry and frozen inputs, with fresh logical cache state per call."""

    def __init__(self, model, config, groups, request_id=0):
        if sum(groups) != model.seq_len:
            raise ValueError("The replay schedule must cover the model's spatial grid")
        self.model, self.config, self.groups = model, config, list(groups)
        self.plan = steps(groups)
        self.orders, self.tokens, self.labels = request(config, model.seq_len, request_id)
        self.ordered_tokens = self.tokens.gather(1, self.orders)
        self.batch = config.output_batch * (1 + (config.cfg != 1.0))
        capacity = model.seq_len + 1
        self.mask = torch.full((capacity, capacity), -torch.inf)
        begin = 0
        for count in [1, *groups]:
            self.mask[begin:begin + count, :begin + count] = 0
            begin += count
        self.masks = [self.mask[s.past:s.end, :s.end] for s in self.plan]
        self.input_positions = [torch.arange(s.past, s.end) for s in self.plan]
        # These are schedule/order preparation, reused by every timed candidate.
        self.position_indices = torch.cat((torch.zeros(config.output_batch, 1, dtype=torch.long),
                                            self.orders + 1), 1)
        self.guidance = [1 + (config.cfg - 1) * torch.arange(s.live - 1, s.end - 1) / model.seq_len
                         for s in self.plan]

    def run(self, collect=False, collect_guided=False):
        model, cfg = self.model, self.config
        bind_request(model, self.orders, cfg.cfg != 1.0, shared_histories=True)
        positions = model.pos_embed[0, self.position_indices]
        classes = model.class_emb(self.labels)
        if cfg.cfg != 1.0:
            classes = torch.cat((classes, model.fake_latent.expand(cfg.output_batch, -1)))
            positions = torch.cat((positions, positions))
        model.enable_kv_cache(self.batch, model.seq_len, device="cpu")
        outputs = [] if collect else None
        guided_outputs = [] if collect_guided else None
        try:
            for i, step in enumerate(self.plan):
                if i == 0:
                    context = classes.unsqueeze(1)
                else:
                    context = model.token_emb(self.ordered_tokens[:, step.past - 1:step.live - 1])
                    if cfg.cfg != 1.0:
                        context = torch.cat((context, context))
                queries = model.mask_token.expand(self.batch, step.queries, -1)
                x = model.z_proj_ln(torch.cat((context, queries), 1) + positions[:, step.past:step.end])
                for block in model.blocks:
                    x = block.forward_inference(x, self.input_positions[i], self.mask,
                                                num_new_ctx=step.added, num_query_tokens=step.queries)
                branch_logits = model.head(model.norm(x)[:, -step.queries:])
                if cfg.cfg != 1.0:
                    conditional, unconditional = branch_logits.chunk(2)
                    logits = unconditional + self.guidance[i][None, :, None] * (conditional - unconditional)
                else:
                    logits = branch_logits
                if collect:
                    outputs.append(branch_logits.detach().clone())
                if collect_guided:
                    guided_outputs.append(logits.detach().clone())
            model.disable_kv_cache()
        except BaseException:
            # Drop real baseline allocations even if a candidate fails mid-request.
            for block in model.blocks:
                block.attn.kv_cache = False
                if hasattr(block.attn, "k_cache"):
                    block.attn.k_cache = block.attn.v_cache = None
            raise
        return (outputs, guided_outputs) if collect_guided else (outputs if collect else logits)

    def dense(self):
        if not all(block.attn.fused_attn for block in self.model.blocks):
            raise RuntimeError("The fork's nonfused dense path ignores the mask; require fused SDPA")
        model, cfg = self.model, self.config
        embedding = model.token_emb(self.tokens)
        classes = model.class_emb(self.labels)
        orders = self.orders
        if cfg.cfg != 1.0:
            classes = torch.cat((classes, model.fake_latent.expand(cfg.output_batch, -1)))
            embedding = torch.cat((embedding, embedding))
            orders = torch.cat((orders, orders))
        cumulative = torch.tensor([0, 1, *[1 + sum(self.groups[:i + 1]) for i in range(len(self.groups))]])
        return model.head(model.forward_decoder(embedding, classes, cumulative, orders))


def compare(actual, expected, label, atol=ATOL, rtol=RTOL):
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError(f"{label}: mismatched shapes or nonfinite data")
    error = (actual - expected).abs().max().item()
    if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"{label}: max_abs={error:.9g}, atol={atol}, rtol={rtol}")
    return error


def check_candidate(replay, cell, reference=None):
    """Full live K/V at every layer/step; bounded to the small correctness model."""
    snapshots = {} if reference is None else reference["cache"]
    visited = set()
    cache_error = 0.0
    def observe(layer, index, step, k, v):
        nonlocal cache_error
        for name, tensor in (("k", k), ("v", v)):
            key = (layer, index, name)
            live = tensor[:, :, :step.end]
            visited.add(key)
            if reference is None:
                if not torch.isfinite(live).all():
                    raise AssertionError(f"Nonfinite reference cache {key}")
                snapshots[key] = live.detach().clone()
            else:
                cache_error = max(cache_error, compare(live, snapshots[key], str(key)))
    begin = time.perf_counter()
    with install(torch, replay.model, replay.plan, replay.masks, cell, observe,
                 replay.orders, observe_all=True):
        logits = replay.run(collect=True)
        first = [x.clone() for x in logits]
        # A second request in the same installation exercises buffer and observer reset.
        again = replay.run(collect=True)
        for i, (actual, expected) in enumerate(zip(again, first)):
            compare(actual, expected, f"reset logits {i}")
    logit_error = 0.0
    if reference is not None:
        if visited != set(snapshots) or len(logits) != len(reference["logits"]):
            raise AssertionError("Incomplete parity trace")
        for i, (actual, expected) in enumerate(zip(logits, reference["logits"])):
            logit_error = max(logit_error, compare(actual, expected, f"logits {i}"))
    gate = dict(passed=True, max_logit_abs=logit_error, max_cache_abs=cache_error,
                cache_tensors_per_request=len(visited), requests=2, steps=len(replay.plan),
                wall_s=time.perf_counter() - begin)
    return dict(cache=snapshots, logits=logits), gate


def audit(config):
    cases = [(256, load_groups(256, 20), 4.8), (256, load_groups(256, 32), 4.8),
             (64, [3, 1, 4, 8], 4.8), (16, [1], 4.8), (64, [3, 1, 4, 8], 1.0)]
    result = dict(scope="actual random-weight LPD fixed-token CPU replay", config=asdict(config),
                  dtype="float32", backend="SDPBackend.MATH", atol=ATOL, rtol=RTOL, cases=[], complete=False)
    for resolution, groups, cfg in cases:
        local = Config(**{**asdict(config), "resolution": resolution, "cfg": cfg})
        model = make_model(local)
        row = dict(resolution=resolution, groups=groups, cfg=cfg, requests=[])
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            for request_id in (0, 1):
                replay = Replay(model, local, groups, request_id)
                reference, baseline = check_candidate(replay, "released")
                dense_error = compare(torch.cat(reference["logits"], 1), replay.dense(), "dense logits")
                gates = {"released": baseline}
                for cell in (*CELLS, TABLE_CELL):
                    _, gates[cell] = check_candidate(replay, cell, reference)
                row["requests"].append(dict(request_id=request_id, orders=replay.orders.tolist(),
                                             dense_logit_max_abs=dense_error, candidates=gates))
        result["cases"].append(row)
    result["complete"] = True
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(Config())
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Passed {len(result['cases'])} model cases, two input seeds, ten implementations, cache reset and dense parity")
