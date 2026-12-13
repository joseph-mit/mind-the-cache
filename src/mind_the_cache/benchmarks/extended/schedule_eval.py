"""Shared pretrained LPD timing, correctness and resumable FID on a single GPU."""

from __future__ import annotations

import hashlib
import math
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mind_the_cache.benchmarks.extended.identity import revision
from mind_the_cache.benchmarks.extended.schedule_utils import (
    bind,
    canonical_hash,
    digest,
    groups_ok,
    order_task,
    read,
    write,
)
from mind_the_cache.model import load_state


def decoder_pixels(image):
    """Match evaluation.py: BF16 CPU (x+1)/2, then float32, round to RGB uint8."""
    import torch

    if not bool(torch.isfinite(image).all()):
        raise ValueError("Nonfinite decoded image")
    # Match the repository's operation order, including normalization dtype.
    x = ((image.detach().cpu() + 1) / 2).to(torch.float32)
    return (x.mul(255).clamp(0, 255).round()).to(torch.uint8).contiguous()


# FP32-envelope gate, as the fixed-token study. Accepted implementations define the
# envelope; a candidate may exceed the worst accepted statistic by at most 5%.
ACCEPTED = (
    ("baseline_bf16", "baseline", "indexed"),
    ("baseline_consecutive", "baseline", "consecutive"),
    ("split_cq_qq_unified_fixed", "split_cq_qq_unified_fixed", "indexed"),
    ("split_cq_qq_unified", "split_cq_qq_unified", "indexed"),
    ("split_cq_qq_triton", "split_cq_qq_triton", "indexed"),
)
GATE_SLACK = 1.05
GATE_BATCH = 8  # images per replay, as fixed-token replay (all rows audited)
GATE_REPLICATES = 3  # independent class/order/seed inputs; the worst ratio must pass, as fixed-token replay
BRANCHES = ("guided", "cond", "uncond")
GATED_STATS = tuple(f"{k}_{s}" for k in BRANCHES for s in ("mean", "p999")) + ("cache_mean", "cache_p999")


def err_stats(t, cur, ref):
    """Mean, 99.9th percentile and max absolute error (deterministic subsample above 2^24)."""
    if cur.shape != ref.shape:
        raise RuntimeError("Replay tensor shape mismatch")
    err = (cur.float() - ref.float()).abs().flatten()
    if not bool(t.isfinite(err).all()):
        raise RuntimeError("Nonfinite replay error")
    q = err
    if err.numel() > 2**24:
        gen = t.Generator(device=err.device)
        gen.manual_seed(0)
        q = err[t.randperm(err.numel(), generator=gen, device=err.device)[: 2**24]]
    return {"mean": float(err.mean()), "p999": float(t.quantile(q, 0.999)), "max": float(err.max())}


def summarize(step_stats, cache_stats):
    """Aggregate like fixed-token replay: mean over steps for logit statistics, max over tensors for p999."""
    out = {}
    for k in BRANCHES:
        out[f"{k}_mean"] = float(np.mean([e[k]["mean"] for e in step_stats]))
        out[f"{k}_p999"] = float(np.mean([e[k]["p999"] for e in step_stats]))
        out[f"{k}_max"] = max(e[k]["max"] for e in step_stats)
    out["cache_mean"] = float(np.mean([c["mean"] for c in cache_stats]))
    out["cache_p999"] = max(c["p999"] for c in cache_stats)
    out["cache_max"] = max(c["max"] for c in cache_stats)
    return out


def order_hashes(orders):
    return np.array([hashlib.sha256(np.asarray(row, dtype="<i4").tobytes()).hexdigest() for row in orders], dtype="U64")


def labels_for(ids, n):
    return (np.asarray(ids, dtype=np.int64) * 1000 // n).astype(np.int64)


def validate_perms(x, n):
    if (
        x.ndim != 2
        or x.shape[1] != n
        or not np.issubdtype(x.dtype, np.integer)
        or not np.all(np.sort(x, axis=1) == np.arange(n))
    ):
        raise ValueError("Invalid spatial permutation")


def save_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **values)
    os.replace(tmp, path)


def source_identity(repo):
    paths = [
        "model/lpd.py",
        "model/block.py",
        "attention/registry.py",
        "attention/query_kernel.py",
        "model/sampling.py",
        "model/vqgan.py",
        "benchmarks/extended/lpd_order.py",
        "cache/group_sizes_lookup.json",
        "evaluation.py",
        "cache/schedule.py",
        "cache/harness.py",
        "quality/features.py",
    ]
    return {
        "git_commit": revision(repo),
        "repo_sha256": {p: digest(Path(repo) / p) for p in paths},
        "experiment_sha256": {
            p.name: digest(p)
            for p in sorted(
                [
                    *Path(__file__).resolve().parent.glob("schedule_*.py"),
                    Path(__file__).resolve().parent / "schedules.py",
                ]
            )
        },
    }


def gpu_identity(torch):
    prop = torch.cuda.get_device_properties(0)
    return dict(
        gpu=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        memory_bytes=prop.total_memory,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )


class Engine:
    def __init__(self, repo, checkpoint, tokenizer, res, cfg, expected_gpu):

        import torch

        import mind_the_cache.model.lpd as lpd
        from mind_the_cache.model.vqgan import VQModel

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA BF16 GPU")
        if expected_gpu.lower() not in torch.cuda.get_device_name(0).lower():
            raise RuntimeError(f"Expected {expected_gpu}; found {torch.cuda.get_device_name(0)}")
        self.t = torch
        self.res = res
        self.grid = res // 16
        self.n = self.grid**2
        self.cfg = cfg
        self.repo = Path(repo)
        self.identity = dict(
            **gpu_identity(torch),
            **source_identity(repo),
            checkpoint=digest(checkpoint),
            tokenizer=digest(tokenizer),
            resolution=res,
            cfg=cfg,
            cfg_schedule="linear",
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            precision="BF16 autocast",
            pixel_protocol="evaluation.py CPU normalize in decoded dtype, float32 round clip RGB uint8",
        )
        self.model = lpd.lpd_l(img_size=res, attn_impl="baseline").eval()
        w = load_state(checkpoint)
        self.model.load_state_dict(w["model"], strict=True)
        del w
        self.vq = VQModel(codebook_size=16384).eval()
        w = load_state(tokenizer)
        self.vq.load_state_dict(w.get("model", w), strict=True)
        del w
        self.model.cuda()
        self.vq.cuda()
        self.masks = {}
        self.fe = None
        self.fe_sha = None
        self.fe_on_gpu = False
        self.mode = None
        self.validated = set()
        if self.model.seq_len != self.n or self.model.num_classes != 1000:
            raise ValueError("Unexpected model dimensions")

    def mask(self, g):
        t = self.t
        k = tuple(g)
        if k not in self.masks:
            mask = t.full((self.n + 1, self.n + 1), -t.inf, device="cuda", dtype=t.float32)
            start = 0
            for n in [1, *g]:
                mask[start : start + n, : start + n] = 0
                start += n
            self.masks[k] = mask
        return self.masks[k]

    def backend(self, reader, tile):
        if reader not in ("baseline", "query_buffer_triton", "fused_query"):
            raise ValueError(reader)
        if reader != "baseline" and tile not in (16, 32, 64):
            raise ValueError("Invalid context tile")
        if self.mode == (reader, tile):
            return
        for block in self.model.blocks:
            a = block.attn
            a.set_attn_impl(reader)
            a.cache_layout = "indexed" if reader == "baseline" else "consecutive"
            if reader != "baseline":
                a.kernel_config = (tile, 4)
                a.collect_kernel_resources = False
        self.model.query_only_last_block = False
        self.mode = (reader, tile)

    def tensors(self, labels, orders):
        return self.t.as_tensor(labels, device="cuda", dtype=self.t.long), self.t.as_tensor(
            orders, device="cuda", dtype=self.t.long
        )

    def sample(self, arm, labels, orders, **kw):
        self.backend(arm["reader"], arm["tile"])
        g = arm["groups"]
        key = (tuple(g), arm["reader"])
        if key not in self.validated:
            groups_ok(g, self.n, 64 if arm["reader"] != "baseline" else None)
            self.validated.add(key)
        return self.model.sample_tokens(
            bsz=len(labels),
            cfg=self.cfg,
            cfg_schedule="linear",
            labels=labels,
            temperature=1.0,
            group_sizes=g,
            orders=orders,
            attn_mask=self.mask(g),
            top_k=0,
            top_p=1.0,
            **kw,
        )

    def decode(self, tokens):
        return self.vq.decode_code(tokens, (len(tokens), -1, self.grid, self.grid))

    def check_tokens(self, tokens, b):
        if tokens.shape != (b, self.n) or not bool(((tokens >= 0) & (tokens < self.model.head.out_features)).all()):
            raise RuntimeError("Invalid generated tokens")

    def check_image(self, img, b):
        if tuple(img.shape) != (b, 3, self.res, self.res) or not bool(self.t.isfinite(img).all()):
            raise RuntimeError("Invalid decoded images")

    def configure(self, impl, layout, tile=None):
        """Set every block's attention implementation directly (envelope replays)."""
        for block in self.model.blocks:
            a = block.attn
            a.set_attn_impl(impl)
            a.cache_layout = layout
            if tile is not None:
                a.kernel_config = (tile, 4)
                a.collect_kernel_resources = False
        self.model.query_only_last_block = False
        self.mode = None

    def replay(self, groups, labels, orders, ids, impl, layout, tile, bf16, ref=None):
        """Fixed-token decode of ids. Without ref: capture audited logits/caches (the FP32
        reference). With ref: error statistics against it, as the fixed-token study."""
        import contextlib

        t = self.t
        bsz = len(labels)
        base = list(range(bsz))
        guided = self.cfg != 1.0
        rows = base + ([x + bsz for x in base] if guided else [])
        layers = sorted({0, len(self.model.blocks) // 2, len(self.model.blocks) - 1})
        cap = {"steps": [], "cache": {}}
        step_stats = []
        cache_stats = []

        def step_hook(i, g, r):
            r = r.float()
            c, u = (r[:bsz][base], r[bsz:][base]) if guided else (r[base], r[base])
            cur = {"guided": g[base].float(), "cond": c, "uncond": u}
            if ref is None:
                cap["steps"].append({k: v.clone() for k, v in cur.items()})
                return
            if i >= len(ref["steps"]):
                raise RuntimeError("Unexpected replay step")
            step_stats.append({k: err_stats(t, cur[k], ref["steps"][i][k]) for k in BRANCHES})

        def cache_hook(m, end):
            if end != 1 + self.n - groups[-1]:
                raise RuntimeError("Wrong committed cache boundary")
            for li in layers:
                for name in ("k", "v"):
                    cur = getattr(m.blocks[li].attn, name + "_cache")[rows][:, :, :end].float()
                    if ref is None:
                        cap["cache"][(li, name)] = cur.clone()
                    else:
                        cache_stats.append(err_stats(t, cur, ref["cache"][(li, name)]))

        self.configure(impl, layout, tile)
        try:
            ctx = t.autocast("cuda", dtype=t.bfloat16) if bf16 else contextlib.nullcontext()
            with t.inference_mode(), ctx:
                out = self.model.sample_tokens(
                    bsz=bsz,
                    cfg=self.cfg,
                    cfg_schedule="linear",
                    labels=labels,
                    temperature=1.0,
                    group_sizes=groups,
                    orders=orders,
                    attn_mask=self.mask(groups),
                    top_k=0,
                    top_p=1.0,
                    forced_tokens=ids,
                    step_hook=step_hook,
                    cache_hook=cache_hook,
                )
        finally:
            self.mode = None
        if not t.equal(out, ids):
            raise RuntimeError(f"{impl}: forced replay changed tokens")
        if ref is None:
            if (
                len(cap["steps"]) != len(groups)
                or len(cap["cache"]) != 2 * len(layers)
                or not all(bool(t.isfinite(x).all()) for d in cap["steps"] for x in d.values())
                or not all(bool(t.isfinite(x).all()) for x in cap["cache"].values())
            ):
                raise RuntimeError("Invalid FP32 reference trace")
            return cap
        if len(step_stats) != len(groups) or len(cache_stats) != 2 * len(layers):
            raise RuntimeError(f"{impl}: incomplete replay trace")
        return summarize(step_stats, cache_stats)

    def gate(self, arm, inputs, seed):
        """Same-schedule fixed-token replay against an FP32 baseline with the repository's
        accepted-implementation envelope (the fixed-token study): for each of the
        GATE_REPLICATES inputs (GATE_BATCH images, all audited), every gated error statistic
        must be at most GATE_SLACK x the worst accepted BF16 implementation on that input;
        the worst ratio over inputs decides. Not equivalence across schedules."""
        t = self.t
        g = arm["groups"]
        reference = dict(arm, reader="baseline", tile=None)
        runs = []
        for k, (labels, orders) in enumerate(inputs):
            with t.inference_mode(), t.autocast("cuda", dtype=t.bfloat16):
                t.manual_seed(seed + k)
                ids = self.sample(reference, labels, orders)
                self.check_tokens(ids, len(labels))
            fp32 = self.replay(g, labels, orders, ids, "baseline", "indexed", None, bf16=False)
            accepted = {}
            for name, impl, layout in ACCEPTED:
                try:
                    accepted[name] = self.replay(g, labels, orders, ids, impl, layout, None, True, fp32)
                except Exception as exc:
                    accepted[name] = {"error": f"{type(exc).__name__}: {exc}"}
            if "error" in accepted["baseline_bf16"]:
                raise RuntimeError("BF16 PyTorch baseline failed its own replay: " + accepted["baseline_bf16"]["error"])
            ok = [r for r in accepted.values() if "error" not in r]
            env = {s_: max(r[s_] for r in ok) for s_ in GATED_STATS}
            stats = (
                accepted["baseline_bf16"]
                if arm["reader"] == "baseline"
                else self.replay(g, labels, orders, ids, arm["reader"], "consecutive", arm["tile"], True, fp32)
            )
            ratio = max(stats[s_] / max(env[s_], 1e-12) for s_ in GATED_STATS)
            runs.append(
                dict(
                    input=k,
                    seed=seed + k,
                    envelope_ratio=ratio,
                    worst_statistic=max(GATED_STATS, key=lambda s_: stats[s_] / max(env[s_], 1e-12)),
                    envelope=env,
                    candidate=stats,
                    accepted_runs=accepted,
                    accepted_used=[n for n, r in accepted.items() if "error" not in r],
                )
            )
            del fp32
            t.cuda.empty_cache()
        worst = max(runs, key=lambda r: r["envelope_ratio"])
        labels, orders = inputs[0]
        with t.inference_mode(), t.autocast("cuda", dtype=t.bfloat16):
            t.manual_seed(seed)
            a = self.sample(arm, labels, orders)
            self.check_tokens(a, len(labels))
            self.check_image(self.decode(a), len(labels))
            t.manual_seed(seed)
            b = self.sample(arm, labels, orders)
            deterministic = bool(t.equal(a, b))
            t.manual_seed(seed)
            ids = self.sample(reference, labels, orders)
        return dict(
            passed=worst["envelope_ratio"] <= GATE_SLACK and deterministic,
            method=f"FP32 fixed-token replay, accepted-implementation envelope (the fixed-token study): {len(inputs)} inputs x {len(labels)} images, worst ratio",
            envelope_ratio=worst["envelope_ratio"],
            worst_statistic=worst["worst_statistic"],
            ratios=[r["envelope_ratio"] for r in runs],
            slack=GATE_SLACK,
            gated_statistics=list(GATED_STATS),
            replicates=runs,
            accepted_used=worst["accepted_used"],
            fixed_tokens_equal=True,
            stochastic_repeat_equal=deterministic,
            reference_token_agreement=float((a == ids).float().mean()),
            steps_checked=len(g),
            audited_images=len(labels),
        )

    def ensure_fe(self):
        if self.fe is None:
            from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

            self.fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).eval()
            h = hashlib.sha256()
            for k, v in sorted(self.fe.state_dict().items()):
                h.update(k.encode())
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
            self.fe_sha = h.hexdigest()

    def offload_fe(self):
        if self.fe_on_gpu:
            self.fe.cpu()
            self.fe_on_gpu = False
            self.t.cuda.synchronize()
            self.t.cuda.empty_cache()

    def features(self, img):
        t = self.t
        pixels = decoder_pixels(img).to("cuda")
        self.ensure_fe()
        if not self.fe_on_gpu:
            self.fe.cuda()
            self.fe_on_gpu = True
        with t.inference_mode(), t.autocast("cuda", enabled=False):
            f = self.fe(pixels)[0].detach().float().cpu().numpy()
        if f.shape != (len(img), 2048) or not np.isfinite(f).all():
            raise RuntimeError("Invalid Inception features")
        return f

    def calibration(self, shapes_list, reader, batch, reps, warmups, seed, out):
        """Measure actual first transformer block including custom attention at three context tiles."""
        t = self.t
        p = Path(out)
        protocol = dict(
            **self.identity,
            reader=reader,
            batch=batch,
            reps=reps,
            warmups=warmups,
            seed=seed,
            shapes=[list(x) for x in shapes_list],
            tiles=[16, 32, 64],
            warps=4,
            scope="one pretrained transformer block, synthetic BF16 cache and random hidden state, CUDA-event span",
        )
        bind(p / "protocol.json", protocol)
        dest = p / "measurements.json"
        rows = read(dest)["rows"] if dest.exists() else []
        done = {(r["past"], r["c"], r["q"], r["tile"]) for r in rows}
        work = [(*x, tile) for x in shapes_list for tile in (16, 32, 64)]
        random.Random(seed).shuffle(work)
        block = self.model.blocks[0]
        a = block.attn
        cap = self.n + 1
        b = batch * (1 + (self.cfg != 1))
        t.manual_seed(seed)
        a.enable_kv_cache(b, cap, "cuda", t.bfloat16)
        a.k_cache.normal_()
        a.v_cache.normal_()
        initial_k = a.k_cache.clone()
        initial_v = a.v_cache.clone()
        try:
            with t.inference_mode(), t.autocast("cuda", dtype=t.bfloat16):
                for past, c, q, tile in work:
                    if (past, c, q, tile) in done:
                        continue
                    n = c + q
                    end = past + n
                    row = dict(past=past, c=c, q=q, tile=tile, row_tile=max(16, 1 << (n - 1).bit_length()))
                    begin = time.perf_counter()
                    try:
                        self.backend(reader, tile)
                        a.collect_kernel_resources = True
                        a.k_cache.copy_(initial_k)
                        a.v_cache.copy_(initial_v)
                        t.manual_seed(seed + past * 101 + c * 131 + q)
                        x = t.randn((b, n, a.num_heads * a.head_dim), device="cuda", dtype=t.float32)
                        mask = t.zeros((cap, cap), device="cuda", dtype=t.float32)
                        mask[past : past + c, past + c : end] = -t.inf
                        ip = t.arange(past, end)

                        def call():
                            return block.forward_inference(
                                x, ip, mask, num_new_ctx=c, num_query_tokens=q, cache_start=past
                            )

                        z = call()
                        t.cuda.synchronize()
                        resources = dict(a.last_kernel_resources)
                        if (
                            resources["context_tile"] != tile
                            or resources["attention_tile_rows"] != row["row_tile"]
                            or not bool(t.isfinite(z).all())
                        ):
                            raise RuntimeError("Unexpected kernel or nonfinite calibration output")
                        a.collect_kernel_resources = False
                        for _ in range(warmups):
                            call()
                        t.cuda.synchronize()
                        ts = []
                        for _ in range(reps):
                            e0 = t.cuda.Event(enable_timing=True)
                            e1 = t.cuda.Event(enable_timing=True)
                            e0.record()
                            call()
                            e1.record()
                            e1.synchronize()
                            ts.append(float(e0.elapsed_time(e1)))
                        if not all(math.isfinite(x) and x > 0 for x in ts):
                            raise ValueError("Invalid calibration timings")
                        row.update(status="complete", median_ms=statistics.median(ts), times_ms=ts, resources=resources)
                    except Exception as exc:
                        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                        t.cuda.empty_cache()
                    row["wall_s"] = time.perf_counter() - begin
                    rows.append(row)
                    write(dest, dict(complete=len(rows) == len(work), rows=rows))
                    print("calibration", past, c, q, tile, row["status"], flush=True)
        finally:
            a.disable_kv_cache()
            self.mode = None
            t.cuda.synchronize()
        return rows


def arm(name, groups, reader="baseline", tile=None, order="fixed"):
    return dict(name=name, groups=list(groups), reader=reader, tile=tile, order=order)


class Orders:
    def __init__(self, engine, fixed, workers):
        self.e = engine
        self.fixed = fixed
        self.workers = workers
        self.pool = None
        # spawn: never fork a live CUDA runtime
        if workers > 1:
            import multiprocessing as mp

            self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))

    def close(self):
        if self.pool:
            self.pool.shutdown()

    def get(self, arm, ids, seed):
        ids = np.asarray(ids, dtype=np.int64)
        if arm["order"] == "fixed":
            if self.fixed is None or ids.min() < 0 or ids.max() >= len(self.fixed):
                raise ValueError("Insufficient fixed spatial orders")
            return self.fixed[ids]
        if arm["order"] != "lpd":
            raise ValueError("Unknown order source")
        tasks = [(arm["groups"], self.e.grid, int(seed + i), 4 if self.e.res == 512 else 2) for i in ids]
        rows = (
            list(self.pool.map(order_task, tasks, chunksize=max(1, len(tasks) // (4 * self.workers))))
            if self.pool
            else [order_task(x) for x in tasks]
        )
        x = np.asarray(rows, dtype=np.int32)
        validate_perms(x, self.e.n)
        return x


def timing(engine, orders, arms, phase, seed, batch, blocks, warmups, root, fixed_hash):
    t = engine.t
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    begin_run = time.perf_counter()
    engine.offload_fe()
    protocol = dict(
        **engine.identity,
        phase=phase,
        seed=seed,
        batch=batch,
        blocks=blocks,
        warmups=warmups,
        arms=arms,
        fixed_orders_sha256=fixed_hash,
        timing="synchronized wall clock, sampling through VQ decode, exclude input/CPU order preparation and file I/O",
        timing_order_seed=seed + 1000000,
    )
    bind(root / "timing_protocol.json", protocol)
    path = root / "timing.json"
    if path.exists():
        r = read(path)
        if r.get("complete"):
            if r.get("protocol_hash") != canonical_hash(protocol):
                raise ValueError("Timing protocol hash mismatch")
            return r
    result = {"complete": False, "gates": {}, "rows": [], "failures": {}, "protocol_hash": canonical_hash(protocol)}
    # Independent input for the correctness gate, all actual timing batch sizes.
    for a in arms:
        name = a["name"]
        begin = time.perf_counter()
        try:
            # Gate inputs are independent of timing inputs: GATE_REPLICATES x GATE_BATCH images,
            # distinct classes and order rows. Per-row numerics do not depend on batch size.
            inputs = []
            for k in range(GATE_REPLICATES):
                ix = np.arange(k * GATE_BATCH, (k + 1) * GATE_BATCH)
                o = orders.get(a, ix, seed + 2000000)
                inputs.append(engine.tensors((ix * 37 + k * 101) % 1000, o))
            g = engine.gate(a, inputs, seed + 9000000)
            g["wall_s"] = time.perf_counter() - begin
            result["gates"][name] = g
            if not g["passed"]:
                raise RuntimeError("Fixed-token/cache or stochastic gate failed")
        except Exception as exc:
            result["failures"][name] = str(exc)
            print("gate failed", name, exc, flush=True)
        write(path, result)
    passing = [a for a in arms if a["name"] not in result["failures"]]
    if not passing:
        result.update(complete=True, medians={}, wall_s=time.perf_counter() - begin_run)
        write(path, result)
        return result
    # Pre-generate all order arrays and CUDA masks before measurement. Fixed arms reuse the same rows.
    order_begin = time.perf_counter()
    input_orders = {}
    for a in passing:
        ix = np.arange(blocks * batch)
        input_orders[a["name"]] = orders.get(a, ix, seed + 1000000)
        engine.mask(a["groups"])
    result["order_preparation_s"] = time.perf_counter() - order_begin
    with t.inference_mode(), t.autocast("cuda", dtype=t.bfloat16):
        for a in passing:
            try:
                lab, ord_ = engine.tensors(np.arange(batch) % 1000, input_orders[a["name"]][:batch])
                engine.backend(a["reader"], a["tile"])
                for j in range(warmups):
                    t.manual_seed(seed + 8000000 + j)
                    engine.decode(engine.sample(a, lab, ord_))
                t.cuda.synchronize()
            except Exception as exc:
                result["failures"][a["name"]] = f"warmup: {exc}"
        for block in range(blocks):
            queue = [a for a in passing if a["name"] not in result["failures"]]
            random.Random(seed + block).shuffle(queue)
            labels = (np.arange(block * batch, (block + 1) * batch) + seed) % 1000
            for a in queue:
                name = a["name"]
                o = input_orders[name][block * batch : (block + 1) * batch]
                lab, ord_ = engine.tensors(labels, o)
                engine.backend(a["reader"], a["tile"])
                t.manual_seed(seed + block)
                t.cuda.synchronize()
                try:
                    start = time.perf_counter()
                    img = engine.decode(engine.sample(a, lab, ord_))
                    t.cuda.synchronize()
                    elapsed = (time.perf_counter() - start) * 1000
                    engine.check_image(img, batch)
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        raise ValueError("Invalid latency")
                    result["rows"].append(
                        dict(
                            block=block,
                            name=name,
                            ms_request=elapsed,
                            ms_image=elapsed / batch,
                            seed=seed + block,
                            class_ids=labels.tolist(),
                            order_hashes=order_hashes(o).tolist(),
                        )
                    )
                except Exception as exc:
                    result["failures"][name] = f"timing block {block}: {exc}"
            write(path, result)
    result["medians"] = {
        a["name"]: statistics.median(r["ms_image"] for r in result["rows"] if r["name"] == a["name"])
        for a in passing
        if a["name"] not in result["failures"] and len([r for r in result["rows"] if r["name"] == a["name"]]) == blocks
    }
    result["complete"] = True
    result["wall_s"] = time.perf_counter() - begin_run
    write(path, result)
    return result


def fid_features(engine, orders, arm, seed, batch, images, chunk, root, fixed_hash, ref_stats):
    t = engine.t
    root = Path(root) / arm["name"]
    root.mkdir(parents=True, exist_ok=True)
    if chunk % batch or images % batch:
        raise ValueError("Images and chunk must be divisible by batch")
    engine.ensure_fe()
    protocol = dict(
        **engine.identity,
        arm=arm,
        seed=seed,
        batch=batch,
        images=images,
        chunk=chunk,
        fixed_orders_sha256=fixed_hash,
        reference_stats_sha256=digest(ref_stats),
        order_seed=seed + 1000000,
        feature_extractor="torch-fidelity inception-v3-compat 2048 RGB uint8",
        feature_weights_sha256=engine.fe_sha,
        image_id_rule="class=floor(id*1000/N); RNG=seed+batch_start",
        torch_fidelity_version=__import__("importlib.metadata", fromlist=["version"]).version("torch-fidelity"),
    )
    bind(root / "protocol.json", protocol)
    ph = canonical_hash(protocol)
    begin = time.perf_counter()
    for lo in range(0, images, chunk):
        hi = min(images, lo + chunk)
        ix = np.arange(lo, hi, dtype=np.int64)
        labels = labels_for(ix, images)
        seeds = seed + (ix // batch) * batch
        dest = root / f"features_{lo:07d}.npz"
        if dest.exists():
            check_chunk(dest, protocol, lo, orders.fixed)
            continue
        o = orders.get(arm, ix, seed + 1000000)
        fs = []
        with t.inference_mode():
            for j in range(0, len(ix), batch):
                lab, ord_ = engine.tensors(labels[j : j + batch], o[j : j + batch])
                t.manual_seed(int(seeds[j]))
                with t.autocast("cuda", dtype=t.bfloat16):
                    ids = engine.sample(arm, lab, ord_)
                    img = engine.decode(ids)
                engine.check_tokens(ids, batch)
                engine.check_image(img, batch)
                fs.append(engine.features(img))
                del ids, img
        f = np.concatenate(fs)
        save_npz(
            dest,
            features=f,
            image_ids=ix,
            class_ids=labels,
            seeds=seeds,
            orders=o.astype(np.int32),
            order_hashes=order_hashes(o),
            protocol_hash=np.array(ph),
        )
        check_chunk(dest, protocol, lo, orders.fixed)
        print("features", arm["name"], hi, "/", images, flush=True)
    expected = {f"features_{lo:07d}.npz" for lo in range(0, images, chunk)}
    if {p.name for p in root.glob("features_*.npz")} != expected:
        raise ValueError("Unexpected feature chunks")
    write(
        root / "complete.json",
        dict(
            complete=True,
            protocol_hash=ph,
            feature_files=sorted(expected),
            last_invocation_wall_s=time.perf_counter() - begin,
        ),
    )
    return root


def check_chunk(path, protocol, lo, fixed=None):
    hi = min(protocol["images"], lo + protocol["chunk"])
    ix = np.arange(lo, hi)
    n = (protocol["resolution"] // 16) ** 2
    with np.load(path, allow_pickle=False) as z:
        f = z["features"]
        orders = z["orders"]
        validate_perms(orders, n)
        if (
            str(z["protocol_hash"]) != canonical_hash(protocol)
            or not np.array_equal(z["image_ids"], ix)
            or not np.array_equal(z["class_ids"], labels_for(ix, protocol["images"]))
            or not np.array_equal(z["seeds"], protocol["seed"] + (ix // protocol["batch"]) * protocol["batch"])
            or f.shape != (hi - lo, 2048)
            or not np.isfinite(f).all()
            or not np.array_equal(z["order_hashes"], order_hashes(orders))
        ):
            raise ValueError(f"Invalid or unpaired feature chunk: {path}")
        if fixed is not None and protocol["arm"]["order"] == "fixed" and not np.array_equal(orders, fixed[ix]):
            raise ValueError(f"Fixed orders mismatch: {path}")
        return f, z["order_hashes"].copy()
