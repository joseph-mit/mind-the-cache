"""Split-attention checks on pretrained activations, and a paired replay on one shared clock.

Part A (--part activations)
  Free-running BF16 baseline generation with the pretrained LPD-L-256 (cfg 4.8, linear).
  At every step and layer, the attention block hands its live q, k, v and step mask to a hook.
  The hook runs each split kernel and the BF16 baseline on exactly those inputs and compares
  the attention outputs with a 32-bit reference (TF32 off). Context rows and query rows are
  reported separately, since the split kernels compute them in different code paths.
  A subset of the activations is saved to disk and re-checked from the file at the end.
  Cases: seeds 7, 8, 9 x the 20- and 32-step schedules, batch 8 (16 with guidance),
  the same labels and spatial orders as the fixed-token replay study (model-studies).

Part A' (--part check-saved --saved FILE)
  Re-runs the kernels on a saved activation file (for example on another GPU).

Part B (--part replay)
  For each (class, seed) pair, every kernel generates one image with the same class label,
  spatial order and sampling seed. Normal sampling, so tokens can diverge. One CUDA event
  recorded at the start of the script is the origin for every timestamp: request start,
  the end of each step's prediction, and the end of image decoding, for every run. Kernels
  run in a shuffled order within each block, after one untimed warmup each. No profiler.
  The baseline also runs a second time per block ("baseline_repeat") as a determinism control.

Usage:
  mind-the-cache paired-replay --part activations --out runs/paired-replay/A
  mind-the-cache paired-replay --part replay --out runs/paired-replay/B
  mind-the-cache paired-replay --part check-saved --saved runs/paired-replay/A/saved_activations.pt
  mind-the-cache paired-replay --part all --out runs/paired-replay/run1      # A then B
  add --smoke for one case / one pair / one block.
"""
import argparse
import csv
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from mind_the_cache import __version__
from mind_the_cache.assets import prepared

SPLIT_KERNELS = ["split_cq_qq_unified_fixed", "split_cq_qq_unified", "split_cq_qq_triton"]
CHECK_KERNELS = ["baseline"] + SPLIT_KERNELS          # baseline = BF16 masked SDPA
LABELS = {"baseline": "BF16 baseline (SDPA)", "split_cq_qq_unified_fixed": "Fixed unified split",
          "split_cq_qq_unified": "Autotuned unified split", "split_cq_qq_triton": "Two-kernel split",
          "baseline_repeat": "BF16 baseline, repeated"}
REPLAY_SEEDS = (7, 8, 9)          # same as the fixed-token replay study
ACT_BSZ = 8
QUANTILE_CAP = 2 ** 24


# ----------------------------------------------------------------------------- shared helpers

def build_runner(a):
    from mind_the_cache.benchmarks.model_studies import RealLPDRunner

    for f in (a.pretrained_ckpt, a.vqgan_path):
        if not f or not Path(f).is_file():
            raise SystemExit(f"Missing {f}; this experiment needs the pretrained weights "
                             "(set --pretrained_ckpt and --vqgan_path)")
    a.random_weights = False
    return RealLPDRunner(a, torch.device("cuda"), torch.bfloat16)


def case_inputs(seed, bsz, seq_len, class_num, device):
    """Labels and spatial orders exactly as the fixed-token replay study draws them."""
    rng = np.random.default_rng(seed)
    labels = torch.as_tensor(rng.integers(0, class_num, bsz), device=device)
    orders = torch.as_tensor(np.stack([rng.permutation(seq_len) for _ in range(bsz)]), device=device).long()
    return labels, orders


def fp32_reference(q, k, v, mask):
    """Masked attention in FP32 with TF32 disabled; mask is the model's additive step mask."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf, vf = q.float(), k.float(), v.float()
        s = torch.matmul(qf, kf.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]))
        if mask is not None:
            s = s + mask.float()
        return torch.matmul(torch.softmax(s, dim=-1), vf)


def run_kernel(name, q, k, v, mask, n_ctx, n_qry):
    from mind_the_cache.attention.registry import get_attn_fn
    return get_attn_fn(name)(q, k, v, attn_mask=mask, dropout_p=0.0, num_new_ctx=n_ctx, num_query_tokens=n_qry)


def _quantile(x, p):
    x = x.flatten()
    if x.numel() > QUANTILE_CAP:
        g = torch.Generator(device=x.device).manual_seed(0)
        x = x[torch.randperm(x.numel(), device=x.device, generator=g)[:QUANTILE_CAP]]
    return float(torch.quantile(x, p).item())


def compare(out, ref, n_ctx):
    """Error statistics of one attention output against the FP32 reference.
    Rows [0, n_ctx) are context queries; the rest are query (mask) tokens."""
    o = out.float()
    err = (o - ref).abs()
    cos = torch.nn.functional.cosine_similarity(o, ref, dim=-1)       # per (batch, head, row)
    res = {"n": err.numel(), "sum": float(err.sum().item()), "max": float(err.max().item()),
           "p999": _quantile(err, 0.999), "min_cos": float(cos.min().item()),
           "nonfinite": int((~torch.isfinite(o)).sum().item())}
    for part, sl in (("ctx", slice(0, n_ctx)), ("qry", slice(n_ctx, None))):
        e = err[:, :, sl]
        if e.numel():
            res[f"{part}_max"] = float(e.max().item())
            res[f"{part}_min_cos"] = float(cos[:, :, sl].min().item())
    return res


class Agg:
    """Running worst-case / mean aggregation per kernel."""
    def __init__(self):
        self.d = {}

    def add(self, kernel, r):
        a = self.d.setdefault(kernel, {"calls": 0, "n": 0, "sum": 0.0, "max": 0.0, "p999": 0.0, "min_cos": 1.0,
                                       "ctx_max": 0.0, "qry_max": 0.0, "ctx_min_cos": 1.0, "qry_min_cos": 1.0,
                                       "nonfinite": 0})
        a["calls"] += 1
        a["n"] += r["n"]
        a["sum"] += r["sum"]
        a["nonfinite"] += r["nonfinite"]
        for k in ("max", "p999", "ctx_max", "qry_max"):
            if k in r:
                a[k] = max(a[k], r[k])
        for k in ("min_cos", "ctx_min_cos", "qry_min_cos"):
            if k in r:
                a[k] = min(a[k], r[k])

    def table(self):
        return {k: {**{x: v for x, v in a.items() if x not in ("sum", "n")}, "mean": a["sum"] / max(a["n"], 1)}
                for k, a in self.d.items()}


# ----------------------------------------------------------------------------- part A

def _save_points(steps, depth):
    return {0, steps // 2, steps - 1}, {0, depth // 2, depth - 1}


@torch.no_grad()
def part_activations(runner, a, out):
    model = runner.model
    depth = len(model.blocks)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = [(20, 7)] if a.smoke else [(s, seed) for s in (20, 32) for seed in REPLAY_SEEDS]
    agg_all, per_case, rows, saved = Agg(), {}, [], []
    save_case = cases[0]
    t_start = time.time()
    for steps, seed in cases:
        agg = Agg()
        labels, orders = case_inputs(seed, ACT_BSZ, model.seq_len, a.class_num, runner.device)
        runner._configure_blocks("baseline", "indexed")
        group_sizes, attn_mask = runner._get_schedule(steps)
        save_steps, save_layers = _save_points(steps, depth)
        state = {"step": 0}

        def make_hook(layer):
            def hook(q, k, v, mask, n_ctx, n_qry):
                ref = fp32_reference(q, k, v, mask)
                outs = {}
                for kern in CHECK_KERNELS:
                    o = run_kernel(kern, q, k, v, mask, n_ctx, n_qry)
                    outs[kern] = o
                    r = compare(o, ref, n_ctx)
                    agg.add(kern, r)
                    agg_all.add(kern, r)
                    rows.append({"steps": steps, "seed": seed, "step": state["step"], "layer": layer, "kernel": kern,
                                 "n_ctx": n_ctx, "n_query": n_qry, "kv_len": k.shape[-2],
                                 "max": r["max"], "mean": r["sum"] / r["n"], "p999": r["p999"],
                                 "ctx_max": r.get("ctx_max"), "qry_max": r.get("qry_max"), "min_cos": r["min_cos"],
                                 "max_vs_bf16_baseline": float((o.float() - outs["baseline"].float()).abs().max().item())})
                if (steps, seed) == save_case and state["step"] in save_steps and layer in save_layers:
                    saved.append({"steps": steps, "seed": seed, "step": state["step"], "layer": layer,
                                  "n_ctx": n_ctx, "n_query": n_qry, "q": q.detach().cpu(), "k": k.detach().cpu(),
                                  "v": v.detach().cpu(), "mask": None if mask is None else mask.detach().cpu(),
                                  "live": {kern: compare(outs[kern], ref, n_ctx) for kern in CHECK_KERNELS}})
            return hook

        def step_hook(i, guided, raw):
            state["step"] = i + 1

        for li, blk in enumerate(model.blocks):
            blk.attn.capture_qkv_fn = make_hook(li)
        torch.manual_seed(seed)
        try:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                model.sample_tokens(bsz=ACT_BSZ, cfg=a.cfg, cfg_schedule=a.cfg_schedule, labels=labels,
                                    temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                                    group_sizes=group_sizes, attn_mask=attn_mask, orders=orders,
                                    step_hook=step_hook)
        finally:
            for blk in model.blocks:
                blk.attn.capture_qkv_fn = None
        per_case[f"steps_{steps}_seed_{seed}"] = agg.table()
        print(f"[A] steps={steps} seed={seed}: {agg.d['baseline']['calls']} attention calls | "
              + " | ".join(f"{k}: max {v['max']:.4g} cos>={v['min_cos']:.6f}" for k, v in agg.table().items())
              + f"  ({time.time() - t_start:.0f}s)", flush=True)

    # Re-check the saved subset from the file it was written to.
    path = out / "saved_activations.pt"
    torch.save({"meta": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                         "ckpt": a.pretrained_ckpt, "cfg": a.cfg, "cfg_schedule": a.cfg_schedule,
                         "batch": ACT_BSZ, "kernels": CHECK_KERNELS},
                "items": saved}, path)
    reloaded = check_saved(path, quiet=True)
    mismatch = [i for i, (s, r) in enumerate(zip(saved, reloaded["items"]))
                if any(s["live"][k]["max"] != r[k]["max"] for k in CHECK_KERNELS)]

    with open(out / "activations_per_call.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    worst = agg_all.table()
    per_layer_excess = {}
    for kern in SPLIT_KERNELS:   # how often a split kernel's error exceeds the baseline's on the same call
        ks = [r for r in rows if r["kernel"] == kern]
        bs = [r for r in rows if r["kernel"] == "baseline"]
        per_layer_excess[kern] = {"calls": len(ks),
                                  "calls_max_above_baseline": sum(k["max"] > b["max"] for k, b in zip(ks, bs))}
    res = {"cases": [f"steps_{s}_seed_{x}" for s, x in cases], "batch": ACT_BSZ, "cfg": a.cfg,
           "gpu": torch.cuda.get_device_name(0), "tf32": False, "worst_over_all_cases": worst,
           "per_case": per_case, "calls_above_baseline": per_layer_excess,
           "saved_file": str(path), "saved_items": len(saved),
           "saved_recheck_identical": not mismatch, "saved_recheck_mismatch_items": mismatch,
           "elapsed_s": time.time() - t_start}
    (out / "activations_summary.json").write_text(json.dumps(res, indent=2))

    lines = ["# Part A: split attention on pretrained activations", "",
             f"GPU {res['gpu']}; pretrained {a.pretrained_ckpt}; cfg {a.cfg} ({a.cfg_schedule}); batch {ACT_BSZ} "
             f"({2 * ACT_BSZ} rows with guidance); cases {', '.join(res['cases'])}; every step and layer; "
             "reference FP32 with TF32 off. Worst over all calls (mean is element-weighted).", "",
             "| Kernel | Mean | 99.9th pct. | Max | Max, context rows | Max, query rows | Min cosine | Non-finite |",
             "|---|---|---|---|---|---|---|---|"]
    for kern in CHECK_KERNELS:
        v = worst[kern]
        lines.append(f"| {LABELS[kern]} | {v['mean']:.3g} | {v['p999']:.3g} | {v['max']:.3g} | {v['ctx_max']:.3g} | "
                     f"{v['qry_max']:.3g} | {v['min_cos']:.6f} | {v['nonfinite']} |")
    lines += ["", "Calls where a split kernel's max error exceeded the BF16 baseline's on the same inputs: "
              + ", ".join(f"{LABELS[k]} {v['calls_max_above_baseline']}/{v['calls']}" for k, v in per_layer_excess.items()),
              "", f"Saved {len(saved)} activation sets to {path.name}; recheck from file identical: "
              f"{res['saved_recheck_identical']}."]
    (out / "activations_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return res


@torch.no_grad()
def check_saved(path, quiet=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    blob = torch.load(path, map_location="cpu", weights_only=False)
    agg, items = Agg(), []
    for it in blob["items"]:
        q, k, v = (it[x].cuda() for x in ("q", "k", "v"))
        mask = None if it["mask"] is None else it["mask"].cuda()
        ref = fp32_reference(q, k, v, mask)
        r = {}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for kern in blob["meta"]["kernels"]:
                r[kern] = compare(run_kernel(kern, q, k, v, mask, it["n_ctx"], it["n_query"]), ref, it["n_ctx"])
                agg.add(kern, r[kern])
        items.append(r)
    res = {"file": str(path), "gpu": torch.cuda.get_device_name(0), "saved_on": blob["meta"].get("gpu"),
           "items": items, "worst": agg.table()}
    if not quiet:
        print(f"{len(items)} saved activation sets from {blob['meta'].get('gpu')}, checked on {res['gpu']}")
        for kern, v in res["worst"].items():
            print(f"  {LABELS.get(kern, kern):<26} max {v['max']:.4g}  p99.9 {v['p999']:.4g}  "
                  f"mean {v['mean']:.3g}  min cos {v['min_cos']:.6f}")
    return res


# ----------------------------------------------------------------------------- part B

def step_bounds(schedule):
    """Generation-order token ranges committed at each step."""
    b, s = [], 0
    for g in schedule:
        b.append((s, s + g))
        s += g
    return b


@torch.no_grad()
def one_request(runner, a, kernel, cls, seed, steps, origin):
    model = runner.model
    impl = "baseline" if kernel == "baseline_repeat" else kernel
    runner._configure_blocks(impl, "indexed")
    group_sizes, attn_mask = runner._get_schedule(steps)
    rng = np.random.default_rng(seed)
    orders = torch.as_tensor(rng.permutation(model.seq_len)[None], device=runner.device).long()
    labels = torch.tensor([cls], device=runner.device)
    evs = []

    def step_hook(i, guided, raw):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        evs.append(e)

    torch.cuda.synchronize()
    torch.manual_seed(seed)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        tokens = model.sample_tokens(bsz=1, cfg=a.cfg, cfg_schedule=a.cfg_schedule, labels=labels,
                                     temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                                     group_sizes=group_sizes, attn_mask=attn_mask, orders=orders,
                                     step_hook=step_hook)
        side = int(tokens.shape[1] ** 0.5)
        img = runner.vqgan.decode_code(tokens, shape=(1, -1, side, side))
    end.record()
    torch.cuda.synchronize()
    t = [origin.elapsed_time(e) for e in [start] + evs + [end]]       # one shared GPU clock, ms
    img = torch.clamp((img.float() + 1) / 2, 0, 1)[0].permute(1, 2, 0).cpu().numpy()
    gen_order = tokens.gather(1, orders)[0].cpu().numpy()
    return {"t": t, "schedule": [int(g) for g in group_sizes], "tokens": tokens[0].cpu().numpy(),
            "gen_order": gen_order, "img": np.round(img * 255).astype(np.uint8)}


def _save_png(arr, path):
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except ImportError:
        import cv2
        cv2.imwrite(str(path), arr[:, :, ::-1])


@torch.no_grad()
def part_replay(runner, a, out):
    kernels = ["baseline", "baseline_repeat"] + [k for k in a.replay_kernels if k != "baseline"]
    pairs = [tuple(int(x) for x in p.split(":")) for p in a.pairs]
    blocks = 1 if a.smoke else a.blocks
    if a.smoke:
        pairs = pairs[:1]
    steps = a.replay_steps
    (out / "images").mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    origin = torch.cuda.Event(enable_timing=True)
    origin.record()
    order_rng = random.Random(a.order_seed)
    rows, res = [], {"kernels": kernels, "steps": steps, "cfg": a.cfg, "blocks": blocks, "gpu": torch.cuda.get_device_name(0),
                     "clock": "CUDA events; every time is ms since one origin event recorded at the start of part B",
                     "pairs": {}}
    for cls, seed in pairs:
        for k in kernels:                                   # untimed warmup (Triton compile/autotune)
            one_request(runner, a, k, cls, seed, steps, origin)
        runs = {k: [] for k in kernels}
        for blk in range(blocks):
            order = kernels[:]
            order_rng.shuffle(order)
            for pos, k in enumerate(order):
                r = one_request(runner, a, k, cls, seed, steps, origin)
                r.update(block=blk, position=pos)
                runs[k].append(r)
                t = r["t"]
                for s in range(len(t) - 2):
                    rows.append({"class": cls, "seed": seed, "block": blk, "position": pos, "kernel": k, "step": s,
                                 "t_start_ms": t[0], "t_step_end_ms": t[s + 1], "since_request_start_ms": t[s + 1] - t[0],
                                 "step_ms": t[s + 1] - t[s], "tokens_committed": r["schedule"][s]})
                rows.append({"class": cls, "seed": seed, "block": blk, "position": pos, "kernel": k, "step": "decode",
                             "t_start_ms": t[0], "t_step_end_ms": t[-1], "since_request_start_ms": t[-1] - t[0],
                             "step_ms": t[-1] - t[-2], "tokens_committed": 0})
            print(f"[B] class {cls} seed {seed} block {blk}: order {order} | "
                  + ", ".join(f"{k} {runs[k][-1]['t'][-1] - runs[k][-1]['t'][0]:.1f} ms" for k in kernels), flush=True)

        ref = runs["baseline"][0]
        bounds = step_bounds(ref["schedule"])
        pr = {}
        for k in kernels:
            first = runs[k][0]
            same = first["gen_order"] == ref["gen_order"]
            per_step_match = [float(same[lo:hi].mean()) for lo, hi in bounds]
            div = next((s for s, m in enumerate(per_step_match) if m < 1.0), None)
            pix = np.abs(first["img"].astype(np.int16) - ref["img"].astype(np.int16))
            totals = [r["t"][-1] - r["t"][0] for r in runs[k]]
            sample_ms = [r["t"][-2] - r["t"][0] for r in runs[k]]
            step_ms = [[r["t"][s + 1] - r["t"][s] for r in runs[k]] for s in range(steps)]
            pr[k] = {"label": LABELS.get(k, k),
                     "deterministic_across_blocks": all(np.array_equal(r["tokens"], first["tokens"]) for r in runs[k]),
                     "first_divergent_step": div,
                     "token_agreement_with_baseline": float(same.mean()),
                     "per_step_token_agreement": per_step_match,
                     "image_identical_to_baseline": bool(pix.max() == 0),
                     "pixel_max_abs_diff_0_255": int(pix.max()), "pixel_mean_abs_diff_0_255": float(pix.mean()),
                     "request_ms_median": statistics.median(totals), "request_ms_per_block": totals,
                     "sampling_ms_median": statistics.median(sample_ms),
                     "decode_ms_median": statistics.median([r["t"][-1] - r["t"][-2] for r in runs[k]]),
                     "step_ms_median": [statistics.median(x) for x in step_ms],
                     "step_end_since_start_ms_median": [statistics.median(r["t"][s + 1] - r["t"][0] for r in runs[k])
                                                        for s in range(steps)]}
            _save_png(first["img"], out / "images" / f"class{cls}_seed{seed}_{k}.png")
        b = pr["baseline"]["request_ms_median"]
        for k in kernels:
            pr[k]["request_reduction_vs_baseline"] = 1 - pr[k]["request_ms_median"] / b
        strip = np.concatenate([runs[k][0]["img"] for k in kernels], axis=1)
        _save_png(strip, out / "images" / f"class{cls}_seed{seed}_strip.png")
        res["pairs"][f"class{cls}_seed{seed}"] = pr

    with open(out / "replay_steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "replay_summary.json").write_text(json.dumps(res, indent=2))
    lines = ["# Part B: paired same-class, same-seed replay on one shared clock", "",
             f"GPU {res['gpu']}; batch 1; {steps} steps; cfg {a.cfg}; {blocks} blocks, shuffled order, one warmup "
             "per kernel; times from CUDA events against one origin event; no profiler.", "",
             f"Image strips (left to right: {', '.join(kernels)}) are in images/.", ""]
    for name, pr in res["pairs"].items():
        lines += [f"## {name}", "",
                  "| Kernel | Request ms (median) | vs baseline | Sampling ms | Decode ms | First divergent step | "
                  "Token agreement | Pixel max / mean diff | Same tokens every block |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in pr.items():
            d = "none" if v["first_divergent_step"] is None else str(v["first_divergent_step"])
            red = v["request_reduction_vs_baseline"]
            lines.append(f"| {v['label']} | {v['request_ms_median']:.2f} | {100 * abs(red):.1f}% "
                         f"{'lower' if red >= 0 else 'higher'} | {v['sampling_ms_median']:.2f} | {v['decode_ms_median']:.2f} | {d} | "
                         f"{v['token_agreement_with_baseline']:.3f} | {v['pixel_max_abs_diff_0_255']} / "
                         f"{v['pixel_mean_abs_diff_0_255']:.2f} | {v['deterministic_across_blocks']} |")
        lines.append("")
    (out / "replay_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    try:
        plot_replay(res, out)
    except Exception as e:   # plotting is optional
        print(f"[B] plot skipped: {type(e).__name__}: {e}")
    return res


def plot_replay(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, pr in res["pairs"].items():
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        for k, v in pr.items():
            if k == "baseline_repeat":
                continue
            st = range(1, len(v["step_ms_median"]) + 1)
            ax[0].plot(st, v["step_end_since_start_ms_median"], marker="o", ms=3, label=v["label"])
            ax[1].plot(st, v["step_ms_median"], marker="o", ms=3, label=v["label"])
            if v["first_divergent_step"] is not None:
                ax[0].axvline(v["first_divergent_step"] + 1, ls=":", lw=0.8, color=ax[0].lines[-1].get_color())
        ax[0].set(xlabel="Step", ylabel="ms since request start (median)", title=f"{name}: step end times")
        ax[1].set(xlabel="Step", ylabel="ms per step (median)", title="Step durations")
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"replay_timeline_{name}.png", dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["activations", "replay", "all", "check-saved"], default="all")
    p.add_argument("--out", default="runs/paired-replay")
    p.add_argument("--saved", help="saved_activations.pt for --part check-saved")
    p.add_argument("--smoke", action="store_true", help="one case, one pair, one block")
    p.add_argument("--pairs", nargs="+", default=["207:0", "360:1", "388:2"], help="class:seed pairs for part B")
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--replay_steps", type=int, default=20)
    p.add_argument("--replay_kernels", nargs="+", default=SPLIT_KERNELS)
    p.add_argument("--order_seed", type=int, default=0)
    p.add_argument("--model", default="lpd_l")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--vqgan_stride", type=int, default=16)
    p.add_argument("--vqgan_vocab_size", type=int, default=16384)
    p.add_argument("--vqgan_path", default=prepared("tokenizer"))
    p.add_argument("--pretrained_ckpt", default=prepared("checkpoint"))
    p.add_argument("--trust_checkpoints", action="store_true",
                   help="allow a full unpickle of the checkpoints; use only for files with verified digests")
    p.add_argument("--class_num", type=int, default=1000)
    p.add_argument("--cfg", type=float, default=4.8)
    p.add_argument("--cfg_schedule", default="linear")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--top_p", type=float, default=1.0)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required (the split kernels are Triton kernels)")
    if a.part == "check-saved":
        if not a.saved:
            raise SystemExit("--saved FILE required")
        res = check_saved(a.saved)
        Path(a.saved).with_name("check_saved_" + torch.cuda.get_device_name(0).replace(" ", "_") + ".json") \
            .write_text(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=2))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runner = build_runner(a)
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "args": vars(a), "package_version": __version__}
    try:
        import triton
        env["triton"] = triton.__version__
    except ImportError:
        env["triton"] = None
    (out / "run_config.json").write_text(json.dumps(env, indent=2))
    if a.part in ("activations", "all"):
        part_activations(runner, a, out)
    if a.part in ("replay", "all"):
        runner._configure_blocks("baseline", "indexed")
        part_replay(runner, a, out)
    runner._configure_blocks("baseline", "indexed")
    print(f"Done. Results in {out}")
