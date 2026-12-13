"""H20 full-request execution study; separate processes for isolation."""

import argparse
import contextlib
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path

from mind_the_cache.benchmarks.extended.identity import revision
from mind_the_cache.model import load_state

ROOT = Path(__file__).resolve().parents[2]

MODES = ("ordinary_normal", "ordinary", "prepared", "step_graph", "whole_graph", "compile")


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def stochastic_gate(sample_checked, equal, inputs, seed, record_check):
    """Exercise the real timed path with single-axis perturbations and A-B-A replay."""
    labels, orders = inputs[0]
    other_labels, other_orders = inputs[1]
    if equal(orders, other_orders) or equal(labels, other_labels):
        raise ValueError("Audit requires distinct class and order inputs")
    anchor = sample_checked(labels, orders, seed)
    for name, l, o, s in [
        ("class", other_labels, orders, seed),
        ("order", labels, other_orders, seed),
        ("seed", labels, orders, seed + 100000),
    ]:
        changed = sample_checked(l, o, s)
        again = sample_checked(labels, orders, seed)
        entry = {"test": name, "changed": not equal(anchor, changed), "anchor_repeat_equal": equal(anchor, again)}
        record_check(entry)
        if not entry["changed"] or not entry["anchor_repeat_equal"]:
            raise RuntimeError(f"Stochastic sensitivity or A-B-A replay failed: {name}")
    return anchor


def fixed_replay_gate(torch, actual, expected, logits, ref_logits, cache, ref_cache, steps_count, atol, rtol):
    if len(logits) != steps_count or len(ref_logits) != steps_count or len(cache) != 2 or len(ref_cache) != 2:
        raise RuntimeError("Incomplete guided-logit or KV trace")

    def compare(xs, ys, tol):
        errors = []
        good = True
        for x, y in zip(xs, ys):
            if x.shape != y.shape:
                raise RuntimeError("Trace tensor shape mismatch")
            if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
                raise RuntimeError("Nonfinite trace tensor")
            errors.append(float((x.float() - y.float()).abs().max()))
            good = good and bool(torch.allclose(x, y, atol=tol, rtol=rtol))
        return good, max(errors)

    log_good, log_err = compare(logits, ref_logits, atol)
    cache_good, cache_err = compare(cache, ref_cache, 0.08)
    tokens_good = bool(torch.equal(actual, expected))
    return {
        "passed": log_good and cache_good and tokens_good,
        "max_guided_logit_abs": log_err,
        "cache_passed": cache_good,
        "max_cache_abs": cache_err,
        "fixed_tokens_equal": tokens_good,
    }


# FP32-envelope gate, as in the schedule comparison: an FP32 PyTorch
# replay of the forced tokens is the reference; accepted BF16 implementations define the
# envelope; a candidate passes if every gated statistic is at most GATE_SLACK x the worst
# accepted value. Fixed absolute tolerances fail any kernel whose BF16 rounding differs from
# eager PyTorch once CFG amplifies it (torch.compile on the L40S pilot: guided error 0.53-0.75).
ACCEPTED = (
    ("baseline_bf16", "baseline", "indexed"),
    ("baseline_consecutive", "baseline", "consecutive"),
    ("split_cq_qq_unified_fixed", "split_cq_qq_unified_fixed", "indexed"),
    ("split_cq_qq_unified", "split_cq_qq_unified", "indexed"),
    ("split_cq_qq_triton", "split_cq_qq_triton", "indexed"),
)
GATE_SLACK = 1.05
BRANCHES = ("guided", "cond", "uncond")
GATED_STATS = tuple(f"{k}_{s}" for k in BRANCHES for s in ("mean", "p999")) + ("cache_mean", "cache_p999")


def err_stats(torch, cur, ref):
    """Mean, 99.9th percentile and max absolute error (deterministic subsample above 2^24)."""
    if cur.shape != ref.shape:
        raise RuntimeError("Trace tensor shape mismatch")
    err = (cur.float() - ref.float()).abs().flatten()
    if not bool(torch.isfinite(err).all()):
        raise RuntimeError("Nonfinite trace tensor")
    q = err
    if err.numel() > 2**24:
        gen = torch.Generator(device=err.device)
        gen.manual_seed(0)
        q = err[torch.randperm(err.numel(), generator=gen, device=err.device)[: 2**24]]
    return {"mean": float(err.mean()), "p999": float(torch.quantile(q, 0.999)), "max": float(err.max())}


GATE_POOL = 8  # single-image requests pooled per statistic, like fixed-token replay's batch of eight
GATE_REPLICATES = 3  # independent sets of requests; the worst set decides, like fixed-token replay's three seeds


def err_trace(torch, trace, ref):
    """Absolute errors of one request against its FP32 reference, flattened on the CPU."""
    if len(trace["steps"]) != len(ref["steps"]) or len(trace["cache"]) != len(ref["cache"]):
        raise RuntimeError("Incomplete guided-logit or KV trace")

    def e(x, y):
        if x.shape != y.shape:
            raise RuntimeError("Trace tensor shape mismatch")
        d = (x.float() - y.float()).abs().flatten()
        if not bool(torch.isfinite(d).all()):
            raise RuntimeError("Nonfinite trace tensor")
        return d.cpu()

    return {
        "steps": [{k: e(x[k], y[k]) for k in BRANCHES} for x, y in zip(trace["steps"], ref["steps"])],
        "cache": [e(x, y) for x, y in zip(trace["cache"], ref["cache"])],
    }


def pooled_stats(torch, errs):
    """fixed-token replay aggregation over requests pooled per step (as one batch): per-step mean/p99.9
    averaged over steps; cache mean averaged and p99.9 worst over tensors."""
    if not errs or len({len(e["steps"]) for e in errs}) != 1 or len({len(e["cache"]) for e in errs}) != 1:
        raise RuntimeError("Pooled traces disagree in length")
    ref0 = lambda x: torch.zeros_like(x)
    steps = [
        {
            k: err_stats(
                torch, torch.cat([e["steps"][s][k] for e in errs]), ref0(torch.cat([e["steps"][s][k] for e in errs]))
            )
            for k in BRANCHES
        }
        for s in range(len(errs[0]["steps"]))
    ]
    cache = [
        err_stats(torch, torch.cat([e["cache"][t] for e in errs]), ref0(torch.cat([e["cache"][t] for e in errs])))
        for t in range(len(errs[0]["cache"]))
    ]
    out = {}
    for k in BRANCHES:
        out[f"{k}_mean"] = sum(e[k]["mean"] for e in steps) / len(steps)
        out[f"{k}_p999"] = sum(e[k]["p999"] for e in steps) / len(steps)
        out[f"{k}_max"] = max(e[k]["max"] for e in steps)
    out["cache_mean"] = sum(c["mean"] for c in cache) / len(cache)
    out["cache_p999"] = max(c["p999"] for c in cache)
    out["cache_max"] = max(c["max"] for c in cache)
    return out


def trace_stats(torch, trace, ref):
    """Statistics of a single request: trace/ref {'steps':[{guided,cond,uncond}], 'cache':[tensors]}."""
    return pooled_stats(torch, [err_trace(torch, trace, ref)])


def envelope_gate(torch, actual, expected, stats, accepted):
    """accepted: name -> stats or {'error': ...}; baseline_bf16 must be usable."""
    ok = [r for r in accepted.values() if "error" not in r]
    if "error" in accepted.get("baseline_bf16", {"error": "missing"}):
        raise RuntimeError("BF16 PyTorch reference failed its own replay")
    env = {k: max(r[k] for r in ok) for k in GATED_STATS}
    ratio = max(stats[k] / max(env[k], 1e-12) for k in GATED_STATS)
    worst = max(GATED_STATS, key=lambda k: stats[k] / max(env[k], 1e-12))
    tokens = bool(torch.equal(actual, expected))
    return {
        "passed": tokens and ratio <= GATE_SLACK,
        "envelope_ratio": ratio,
        "worst_statistic": worst,
        "slack": GATE_SLACK,
        "fixed_tokens_equal": tokens,
        "envelope": env,
        "candidate": stats,
        "accepted_used": [k for k, r in accepted.items() if "error" not in r],
        "accepted_errors": {k: r["error"] for k, r in accepted.items() if "error" in r},
        "method": "FP32 fixed-token replay, accepted-implementation envelope (the fixed-token study)",
    }


def run(a):
    from contextlib import nullcontext

    import torch

    import mind_the_cache.model.lpd as lpd
    from mind_the_cache.cache.schedule import load_groups
    from mind_the_cache.model.sampling import sample
    from mind_the_cache.model.vqgan import VQModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required")
    gpu = torch.cuda.get_device_name()
    if a.require_gpu.lower() not in gpu.lower():
        raise RuntimeError(f"Expected {a.require_gpu}, got {gpu}")
    groups = load_groups(256, a.steps, ROOT / "cache/group_sizes_lookup.json")
    data = json.loads(Path(a.orders).read_text())
    n_audit = 2 if a.mode in ("ordinary", "ordinary_normal") else GATE_POOL * GATE_REPLICATES - 2
    if len(data) < a.batch * n_audit or any(
        len(row) != 256 or any(type(x) is not int for x in row) or sorted(row) != list(range(256))
        for row in data[: a.batch * n_audit]
    ):
        raise ValueError(f"Need >={n_audit} batches of valid orders")
    if a.check_pairs > len(data):
        raise ValueError(f"Only {len(data)} orders available for {a.check_pairs} pairs")
    if a.batch * 2 > 1000:
        raise ValueError("Two distinct class batches must fit ImageNet classes")
    offsets = [0, 1]
    for g in groups:
        offsets.append(offsets[-1] + g)
    model = lpd.lpd_l(img_size=256).eval()
    w = load_state(a.checkpoint)
    model.load_state_dict(w["model"])
    del w
    model.cuda()
    vq = VQModel(codebook_size=16384).eval()
    w = load_state(a.tokenizer)
    vq.load_state_dict(w.get("model", w))
    del w
    vq.cuda()
    B = a.batch
    guided = a.cfg != 1.0
    M = B * (2 if guided else 1)
    mask = torch.full((257, 257), -torch.inf, device="cuda", dtype=torch.float32)
    start = 0
    for g in [1, *groups]:
        mask[start : start + g, : start + g] = 0
        start += g
    inputs = [
        (
            torch.arange(B, device="cuda") + i * B,
            torch.tensor(data[i * B : (i + 1) * B], device="cuda", dtype=torch.long),
        )
        for i in range(2)
    ]
    # Further distinct class/order requests for the envelope gate (prepared modes only).
    extra = [
        (
            ((torch.arange(B, device="cuda") + i * B) * 37 + 11) % 1000,
            torch.tensor(data[i * B : (i + 1) * B], device="cuda", dtype=torch.long),
        )
        for i in range(2, n_audit)
    ]

    def decode(ids):
        return vq.decode_code(ids, (B, -1, 16, 16))

    def ordinary(labels, orders, forced=None, hook=None, cache_hook=None):
        return model.sample_tokens(
            bsz=B,
            cfg=a.cfg,
            cfg_schedule="linear",
            labels=labels,
            temperature=1.0,
            attn_mask=mask,
            top_k=0,
            top_p=1.0,
            group_sizes=groups,
            orders=orders,
            forced_tokens=forced,
            step_hook=hook,
            cache_hook=cache_hook,
        )

    def ac():
        return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=a.mode == "ordinary_normal")

    def scope(name):
        if not a.profile:
            return nullcontext()

        @contextlib.contextmanager
        def ctx():
            torch.cuda.nvtx.range_push(name)
            try:
                yield
            finally:
                torch.cuda.nvtx.range_pop()

        return ctx()

    # Independent static implementation, reusing original transformer weights and block operations.
    # No tensor-dependent Python condition, no CPU read of GPU boundaries.
    class Prepared:
        def __init__(self, audit=False):
            self.labels = torch.empty(B, device="cuda", dtype=torch.long)
            self.orders = torch.empty((B, 256), device="cuda", dtype=torch.long)
            self.tokens = torch.empty_like(self.orders)
            self.output = torch.empty_like(self.orders)
            self.forced = torch.empty_like(self.orders)
            self.masks = [
                mask[offsets[i] : offsets[i + 2], : offsets[i + 2]].to(torch.bfloat16).contiguous()
                for i in range(len(groups))
            ]
            self.guidance = [
                1 + (a.cfg - 1) * torch.linspace(offsets[i + 1] - 1, offsets[i + 1] + g - 2, g, device="cuda") / 256
                for i, g in enumerate(groups)
            ]
            self.caches = []
            for block in model.blocks:
                attn = block.attn
                shape = (M, attn.num_heads, 257, attn.head_dim)
                self.caches.append(
                    (
                        torch.empty(shape, device="cuda", dtype=torch.bfloat16),
                        torch.empty(shape, device="cuda", dtype=torch.bfloat16),
                    )
                )
            self.cache_logs = (
                [
                    (
                        torch.empty(
                            (2, M, block.attn.num_heads, 2, block.attn.head_dim), device="cuda", dtype=torch.bfloat16
                        )
                    )
                    for block in (model.blocks[0], model.blocks[-1])
                ]
                if audit
                else []
            )
            self.logs = (
                [torch.empty((B, g, model.head.out_features), device="cuda", dtype=torch.float32) for g in groups]
                if audit
                else []
            )
            self.raw_logs = (
                [torch.empty((M, g, model.head.out_features), device="cuda", dtype=torch.float32) for g in groups]
                if audit
                else []
            )

        def load(self, labels, orders, forced=None):
            self.labels.copy_(labels)
            self.orders.copy_(orders)
            if forced is not None:
                self.forced.copy_(forced)

        def begin(self):
            # Position embeddings are request-dependent, not frozen to the capture inputs.
            order = torch.cat([torch.zeros_like(self.orders[:, :1]), self.orders + 1], dim=1)
            pos = torch.gather(
                model.pos_embed.clone().repeat(B, 1, 1), 1, order.unsqueeze(-1).expand(-1, -1, model.pos_embed.shape[2])
            )
            cls = model.class_emb(self.labels)
            if guided:
                cls = torch.cat([cls, model.fake_latent.repeat(B, 1)], 0)
                pos = torch.cat([pos, pos], 0)
            self.tokens.zero_()
            return cls, pos

        def step(self, i, cls, pos, forced=False, audit=False):
            lo, live, end = offsets[i : i + 3]
            g = groups[i]
            prev = cls.unsqueeze(1) if i == 0 else model.token_emb(self.tokens[:, lo - 1 : live - 1])
            if i and guided:
                prev = torch.cat([prev, prev], 0)
            x = model.z_proj_ln(torch.cat([prev, model.mask_token.repeat(M, g, 1)], 1) + pos[:, lo:end])
            for block, (kc, vc) in zip(model.blocks, self.caches):
                attn = block.attn
                y = block.norm1(x)
                b, n, w = y.shape
                q, k, v = attn.qkv(y).reshape(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
                q, k = attn.q_norm(q), attn.k_norm(k)
                kc[:, :, lo:end] = k
                vc[:, :, lo:end] = v
                # Match repository baseline's additive mask cast.
                y = torch.nn.functional.scaled_dot_product_attention(
                    q, kc[:, :, :end], vc[:, :, :end], attn_mask=self.masks[i], dropout_p=0.0
                )
                y = attn.proj_drop(attn.proj(y.transpose(1, 2).reshape(b, n, w)))
                x = x + block.drop_path1(block.ls1(y))
                x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
            logits = model.head(model.norm(x)[:, -g:])
            if audit:
                self.raw_logs[i].copy_(logits)
            if guided:
                c, u = logits.chunk(2, 0)
                logits = u + self.guidance[i].view(1, g, 1) * (c - u)
            if audit:
                self.logs[i].copy_(logits)
            if forced:
                ids = self.forced.gather(1, self.orders[:, live - 1 : end - 1])
            else:
                ids = sample(logits.reshape(B * g, 1, -1), temperature=1.0, top_k=0, top_p=1.0)[0].reshape(B, g)
            self.tokens[:, live - 1 : end - 1].copy_(ids)

        def finish(self, audit=False):
            if audit:
                for dest, (kc, vc) in zip(self.cache_logs, (self.caches[0], self.caches[-1])):
                    for j, cache in enumerate((kc, vc)):
                        dest[j, :, :, 0, :].copy_(cache[:, :, 0, :])
                        dest[j, :, :, 1, :].copy_(cache[:, :, offsets[-2] - 1, :])
            self.output.scatter_(1, self.orders, self.tokens)
            return self.output

        def all(self, forced=False, audit=False):
            cls, pos = self.begin()
            for i in range(len(groups)):
                self.step(i, cls, pos, forced, audit)
            return self.finish(audit)

    def build(p, mode, forced=False, audit=False):
        if mode == "prepared":
            return lambda: p.all(forced, audit), []
        if mode == "compile":
            # Full graph requested; do not silently substitute eager or per-step compilation.
            compiled = []

            def backend(gm, example_inputs):
                import torch._inductor

                executable = torch._inductor.compile(gm, example_inputs, options={"triton.cudagraphs": False})
                compiled.append(True)
                return executable

            fn = torch.compile(lambda: p.all(forced, audit), fullgraph=True, dynamic=False, backend=backend)
            return fn, [fn, compiled]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                p.all(forced, audit)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graphs = []
        if mode == "whole_graph":
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                p.all(forced, audit)
            return lambda: (g.replay(), p.output)[1], [g]
        if mode != "step_graph":
            raise ValueError(mode)
        pool = torch.cuda.graph_pool_handle()

        def capture(fn):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                ret = fn()
            graphs.append(g)
            return ret

        cls, pos = capture(p.begin)
        for i in range(len(groups)):
            capture(lambda: p.step(i, cls, pos, forced, audit))
        capture(lambda: p.finish(audit))

        def replay():
            for g in graphs:
                g.replay()
            return p.output

        return replay, graphs

    record = {
        "mode": a.mode,
        "gpu": gpu,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "batch": B,
        "steps": a.steps,
        "cfg": a.cfg,
        "seed": a.seed,
        "groups": groups,
        "blocks": a.blocks,
        "warmups": a.warmups,
        "source_commit": revision(ROOT),
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "model/lpd.py",
                ROOT / "model/block.py",
                ROOT / "model/sampling.py",
                ROOT / "attention/registry.py",
                ROOT / "model/vqgan.py",
                ROOT / "cache/group_sizes_lookup.json",
            ]
        },
        "assets": {k: sha(getattr(a, k)) for k in ["checkpoint", "tokenizer", "orders"]},
        "status": "running",
        "timings": [],
        "campaign": a.campaign,
        "autocast_cache_enabled": a.mode == "ordinary_normal",
        "input_order_ids": [list(range(i * B, (i + 1) * B)) for i in range(2)],
        "input_class_ids": [list(range(i * B, (i + 1) * B)) for i in range(2)],
        "timing_boundary": "sampler_through_eager_vq_decode_and_sync",
    }
    atomic(a.out, record)
    with torch.inference_mode(), ac():
        # Separate class/order perturbations plus a combined request; fixed-token traces
        # validate each axis independently before stochastic capture.
        # Original, class-only change, order-only change, both changed; prepared modes add further
        # distinct requests so the envelope gate pools GATE_POOL requests in each of GATE_REPLICATES sets.
        audit_inputs = [inputs[0], (inputs[1][0], inputs[0][1]), (inputs[0][0], inputs[1][1]), inputs[1]]
        if a.mode not in ("ordinary", "ordinary_normal"):
            audit_inputs += extra
        references = []
        envelopes = []
        pending = {}

        def branches(l, r):
            r = r.float()
            c, u = (r[:B], r[B:]) if guided else (r, r)
            return {"guided": l.float().clone(), "cond": c.clone(), "uncond": u.clone()}

        def traced(labels, orders, ids, impl="baseline", layout="indexed", fp32=False):
            """Forced replay through the repository sampler with a chosen attention implementation."""
            steps = []
            cache = []

            def cache_hook(m, end):
                if end != offsets[-2]:
                    raise RuntimeError("Cache boundary mismatch")
                for block in (m.blocks[0], m.blocks[-1]):
                    cache.append(
                        torch.stack(
                            [
                                torch.stack([v[:, :, 0, :], v[:, :, end - 1, :]], dim=2)
                                for v in (block.attn.k_cache, block.attn.v_cache)
                            ]
                        ).float()
                    )

            for blk in model.blocks:
                blk.attn.set_attn_impl(impl)
                blk.attn.cache_layout = layout
            try:
                with torch.autocast("cuda", enabled=False) if fp32 else nullcontext():
                    out = ordinary(labels, orders, ids, lambda i, l, r: steps.append(branches(l, r)), cache_hook)
            finally:
                for blk in model.blocks:
                    blk.attn.set_attn_impl("baseline")
                    blk.attn.cache_layout = "indexed"
            if not torch.equal(out, ids):
                raise RuntimeError(f"{impl}: forced replay changed tokens")
            if (
                len(steps) != len(groups)
                or len(cache) != 2
                or not all(bool(torch.isfinite(x).all()) for d in steps for x in d.values())
                or not all(bool(torch.isfinite(x).all()) for x in cache)
            ):
                raise RuntimeError(f"{impl}: incomplete or nonfinite trace")
            return {"steps": steps, "cache": cache}

        for j, (labels, orders) in enumerate(audit_inputs):
            torch.manual_seed(a.seed + j)
            ids = ordinary(labels, orders).clone()
            bf16 = traced(labels, orders, ids)
            logs = [d["guided"] for d in bf16["steps"]]
            cache = bf16["cache"]
            fixed_ids = ids
            entry = {"ids": ids, "logs": logs, "cache": cache}
            if a.mode not in ("ordinary", "ordinary_normal"):
                fp32 = traced(labels, orders, ids, fp32=True)
                entry.update(fp32=fp32)
                for name, impl, layout in ACCEPTED:
                    if "error" in pending.get(name, {}):
                        continue
                    try:
                        pending.setdefault(name, {"errs": []})["errs"].append(
                            err_trace(torch, traced(labels, orders, ids, impl, layout), fp32)
                        )
                    except Exception as exc:
                        pending[name] = {"error": f"{type(exc).__name__}: {exc}"}
                if (j + 1) % GATE_POOL == 0:  # close a replicate: pooled accepted statistics, then free errors
                    envelopes.append(
                        {n: (v if "error" in v else pooled_stats(torch, v["errs"])) for n, v in pending.items()}
                    )
                    pending = {}
            references.append(entry)
        p = None
        keep = []
        if a.mode not in ("ordinary", "ordinary_normal"):
            setup = time.perf_counter()
            p = Prepared(audit=True)
            p.load(*inputs[0], references[0]["ids"])
            torch.cuda.synchronize()
            audit_fn, keepers = build(p, a.mode, True, True)
            requests = []
            checks = []
            errs = []
            actuals = []
            for j, (labels, orders) in enumerate(audit_inputs):
                ref = references[j]
                ids = ref["ids"]
                p.load(labels, orders, ids)
                actual = audit_fn().clone()
                torch.cuda.synchronize()
                trace = {
                    "steps": [branches(p.logs[i], p.raw_logs[i]) for i in range(len(groups))],
                    "cache": [x.float() for x in p.cache_logs],
                }
                errs.append(err_trace(torch, trace, ref["fp32"]))
                actuals.append((actual, ids))
                ref.pop("fp32")
                absolute = fixed_replay_gate(
                    torch, actual, ids, p.logs, ref["logs"], trace["cache"], ref["cache"], len(groups), a.atol, a.rtol
                )
                requests.append(
                    dict(
                        request=j,
                        fixed_tokens_equal=bool(torch.equal(actual, ids)),
                        max_guided_logit_abs=absolute["max_guided_logit_abs"],
                        max_cache_abs=absolute["max_cache_abs"],
                        absolute_tolerance_check={
                            "passed": absolute["passed"],
                            "atol": a.atol,
                            "cache_atol": 0.08,
                            "rtol": a.rtol,
                            "informational": True,
                        },
                    )
                )
                if (j + 1) % GATE_POOL == 0:
                    r = len(checks)
                    got = torch.stack([x for x, _ in actuals])
                    want = torch.stack([y for _, y in actuals])
                    gate = envelope_gate(torch, got, want, pooled_stats(torch, errs), envelopes[r])
                    checks.append(
                        dict(
                            request=f"replicate {r} (requests {j + 1 - GATE_POOL}-{j})",
                            replicate=r,
                            requests=list(range(j + 1 - GATE_POOL, j + 1)),
                            **gate,
                        )
                    )
                    errs = []
                    actuals = []
            if a.mode == "compile" and len(keepers[1]) != 1:
                raise RuntimeError("Expected one actual fullgraph Inductor audit compilation")
            if len(checks) != GATE_REPLICATES:
                raise RuntimeError("Incomplete envelope replicates")
            record["fixed_replay"] = checks
            record["fixed_replay_requests"] = requests
            atomic(a.out, record)
            if not all(x["passed"] for x in checks):
                raise RuntimeError(
                    "Fixed-token replay failed the FP32 envelope: "
                    + "; ".join(
                        f"{x['request']} ratio {x['envelope_ratio']:.3f} ({x['worst_statistic']})"
                        for x in checks
                        if not x["passed"]
                    )
                )
            del audit_fn, keepers, p, actual
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            if a.mode == "compile":
                # Discard Dynamo's audit graph and isolate persistent compiler caches.
                # CUDA runtime/library initialization remains warm, as in other modes.
                torch._dynamo.reset()
                for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
                    if key in os.environ:
                        os.environ[key] += "_deployment"
            # Actual stochastic capture, no diagnostic copies in timing.
            record["audit_s"] = time.perf_counter() - setup
            setup = time.perf_counter()
            p = Prepared()
            p.load(*inputs[0])
            fn, keep = build(p, a.mode)

            def sampler(labels, orders):
                p.load(labels, orders)
                return fn()

            # Include lazy torch.compile compilation and first execution in setup.
            sampler(*inputs[0])
            torch.cuda.synchronize()
            record["execution_setup_s"] = time.perf_counter() - setup
            if a.mode == "compile" and len(keep[1]) != 1:
                raise RuntimeError("Expected one actual fullgraph Inductor deployment compilation")
            if a.mode in ("step_graph", "whole_graph"):
                record["captured_graphs"] = len(keep)
                if len(keep) != (len(groups) + 2 if a.mode == "step_graph" else 1):
                    raise RuntimeError("Unexpected capture count")
            record["setup_and_audit_s"] = record["audit_s"] + record["execution_setup_s"]
        else:
            sampler = ordinary
            record["execution_setup_s"] = 0.0
            record["fixed_replay"] = [
                {"request": j, "passed": True, "reference": True} for j in range(len(audit_inputs))
            ]

        # Change one input dimension at a time; repeat A after every perturbation.
        def sample_checked(l, o, seed):
            torch.manual_seed(seed)
            ids = sampler(l, o).clone()
            img = decode(ids)
            torch.cuda.synchronize()
            if (
                ids.shape != (B, 256)
                or not bool(((ids >= 0) & (ids < model.head.out_features)).all())
                or not bool(torch.isfinite(img).all())
            ):
                raise RuntimeError("Invalid sampled output")
            return ids

        smoke = []

        def record_check(entry):
            smoke.append(entry)
            record["stochastic_smoke"] = smoke
            atomic(a.out, record)

        anchor = stochastic_gate(sample_checked, torch.equal, inputs, a.seed, record_check)
        record["reference_token_agreement"] = float((anchor == references[0]["ids"]).float().mean())
        del references, logs, cache, anchor, ids, fixed_ids
        import gc

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        for i in range(a.warmups):
            decode(sampler(*inputs[i % 2]))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if a.profile:
            torch.cuda.cudart().cudaProfilerStart()
        try:
            for block in range(a.blocks):
                j = block % 2
                torch.manual_seed(a.seed + 100 + block)
                torch.cuda.synchronize()
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                with scope(f"request/{a.mode}/{block}"):
                    t = time.perf_counter()
                    ev[0].record()
                    with scope("sampler"):
                        ids = sampler(*inputs[j])
                        ev[1].record()
                    with scope("decode"):
                        _decoded = decode(ids)
                        ev[2].record()
                    with scope("benchmark_sync"):
                        torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - t) * 1000
                record["timings"].append(
                    {
                        "block": block,
                        "input": j,
                        "seed": a.seed + 100 + block,
                        "wall_ms": elapsed,
                        "sampler_gpu_span_ms": ev[0].elapsed_time(ev[1]),
                        "decode_gpu_span_ms": ev[1].elapsed_time(ev[2]),
                    }
                )
        finally:
            if a.profile:
                torch.cuda.cudart().cudaProfilerStop()
        if a.mode == "compile":
            record["compiler_graph_count"] = len(keep[1])
            if len(keep[1]) != 1:
                raise RuntimeError("Deployment recompiled or did not invoke Inductor")
        record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        if a.check_pairs:
            from mind_the_cache.benchmarks.extended import replay_check

            for source in (Path(replay_check.__file__), Path(__file__).with_name("pareto.py")):
                record["source_sha256"][str(source.relative_to(ROOT))] = sha(source)
            record["samples"] = replay_check.collect(sampler, decode, data, a.check_pairs, a.seed)
    record["status"] = "complete"
    atomic(a.out, record)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["checkpoint", "tokenizer", "orders", "out"]:
        ap.add_argument("--" + k, required=True, type=Path)
    ap.add_argument("--campaign", type=int, default=0)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cfg", type=float, default=4.8)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--blocks", type=int, default=30)
    ap.add_argument("--warmups", type=int, default=5)
    ap.add_argument("--require-gpu", default="H20")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--check-pairs", type=int, default=0, help="Additional single-image comparisons after timing")
    ap.add_argument("--atol", type=float, default=0.15)
    ap.add_argument("--rtol", type=float, default=0.02)
    a = ap.parse_args()
    if min(a.batch, a.blocks, a.warmups, a.steps) < 1 or not math.isfinite(a.cfg) or a.cfg <= 0 or a.campaign < 0:
        ap.error("positive batch, blocks, warmups, CFG required")
    if a.check_pairs:
        from mind_the_cache.benchmarks.extended import replay_check

        if not 1 <= a.check_pairs <= replay_check.MAX_PAIRS or a.batch != 1 or a.profile or a.mode not in replay_check.MODES:
            ap.error("--check-pairs requires 1–50000 samples, batch one, eager or step replay, and no profiler")
    if a.out.exists():
        ap.error("output already exists; use a fresh path")
    try:
        run(a)
    except Exception as e:
        r = json.loads(a.out.read_text()) if a.out.exists() else {"mode": a.mode}
        r.update(status="failed", error=str(e), traceback=traceback.format_exc())
        atomic(a.out, r)
        raise


if __name__ == "__main__":
    main()
