"""Matched released vs reusable HH-masked LPD: batch-one latency and streaming FID.

One output directory holds one CFG. Every file name also carries the step count and
the CFG tag (e.g. ``timing_s32_cfg4.8.json``), so runs at different guidance scales
cannot be mixed. The two arms are measured independently: nothing here assumes they
produce identical images or FID. Saved tokens let the analysis report how often they do.
"""

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

from mind_the_cache.benchmarks.extended.identity import revision
from mind_the_cache.model import load_state

ROOT = Path(__file__).resolve().parents[2]
STEPS = (16, 20, 24, 32)
ARMS = ("released", "HH-masked")
GATE_KEYS = ("released", "optimized")
SEQ_LEN = 256
FEATURE_DIM = 2048


def write(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cfg_tag(cfg):
    """Exact, filename-safe CFG tag: 4.8 -> 'cfg4.8'. Refuses values that would collide."""
    cfg = float(cfg)
    if not math.isfinite(cfg) or cfg <= 0:
        raise ValueError(f"CFG must be finite and positive, got {cfg!r}")
    text = format(cfg, "g")
    if "e" in text or float(text) != cfg:
        raise ValueError(f"CFG {cfg!r} has no exact short tag; use a value like 4.8")
    return "cfg" + text


def config_name(steps, cfg, arm):
    return f"{steps}:{cfg_tag(cfg)}:{arm}"


def protocol_path(d, phase, cfg):
    return Path(d) / f"{phase}_{cfg_tag(cfg)}_protocol.json"


def timing_path(d, steps, cfg):
    return Path(d) / f"timing_s{steps}_{cfg_tag(cfg)}.json"


def fid_path(d, steps, cfg):
    return Path(d) / f"fid_s{steps}_{cfg_tag(cfg)}.json"


def gate_path(d, phase, steps, cfg):
    return Path(d) / f"gate_{phase}_s{steps}_{cfg_tag(cfg)}.json"


def chunk_paths(d, steps, cfg, arm, lo):
    stem = f"s{steps}_{cfg_tag(cfg)}_{arm}_{lo:06d}.npy"
    return Path(d) / f"features_{stem}", Path(d) / f"tokens_{stem}"


def chunk_starts(images, chunk):
    return list(range(0, images, chunk))


def quality_labels(start, count, images, classes=1000):
    """Class-balanced labels for FID image IDs: ID j has class j*classes//images."""
    return [(j * classes) // images for j in range(start, start + count)]


def decoded_to_uint8(images):
    """VQ decoder output in [-1, 1] to uint8 RGB, NCHW, exactly as engine.evaluate does.

    engine.evaluate computes ``(x + 1) / 2`` in the decoder's dtype (BF16 under autocast),
    casts to float32, scales by 255, clips to [0, 255] and rounds half to even before
    writing PNGs. The pixel tests check rounding before the conversion to bytes.
    """
    x = ((images + 1) / 2).float()
    return (x * 255).clamp(0, 255).round().byte()


def fid_factory(mu, sigma, device):
    """FP64 FID against reference statistics, via the reference covariance square root."""
    import torch

    mu = torch.as_tensor(mu, dtype=torch.float64, device=device)
    cov = torch.as_tensor(sigma, dtype=torch.float64, device=device)
    w, v = torch.linalg.eigh((cov + cov.T) / 2)
    if w.min() < -1e-7 * max(1.0, float(w.max())):
        raise ValueError("Reference covariance is not PSD")
    root = (v * w.clamp_min(0).sqrt()) @ v.T

    def fid(x):
        x = torch.as_tensor(x, dtype=torch.float64, device=device)
        m = x.mean(0)
        z = x - m
        c = z.T @ z / (len(x) - 1)
        a = root @ c @ root
        ev = torch.linalg.eigvalsh((a + a.T) / 2).clamp_min(0)
        return float((m - mu).square().sum() + c.trace() + cov.trace() - 2 * ev.sqrt().sum())

    return fid


def valid_chunk(features, tokens, n):
    import numpy as np

    if not (features.exists() and tokens.exists()):
        return False
    f = np.load(features, mmap_mode="r")
    t = np.load(tokens, mmap_mode="r")
    if f.shape != (n, FEATURE_DIM) or not np.isfinite(f).all():
        raise ValueError(f"Invalid chunk {features}")
    if t.shape != (n, SEQ_LEN) or t.dtype != np.uint16:
        raise ValueError(f"Invalid chunk {tokens}")
    return True


def save_npy(path, array):
    import numpy as np

    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, array)
    tmp.replace(path)


def check_other_cfgs(out, cfg):
    """Refuse to put a second CFG into a directory that already holds one."""
    for p in Path(out).glob("*_protocol.json"):
        other = json.loads(p.read_text()).get("cfg")
        if other != cfg:
            raise RuntimeError(f"{out} already holds CFG {other} ({p.name}); use one directory per CFG")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["timing", "fid"])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--orders-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, nargs="+", default=list(STEPS), choices=STEPS)
    p.add_argument("--cfg", type=float, required=True, help="Guidance scale; part of every output name")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--blocks", type=int, default=30)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--images", type=int, default=50000)
    p.add_argument("--batch", type=int, default=1, help="FID only; latency always batch one")
    p.add_argument("--chunk", type=int, default=100, help="FID checkpoint size, divisible by batch")
    p.add_argument("--stats", type=Path, default=ROOT / "fid_stats/adm_in256_stats.npz")
    p.add_argument("--require-gpu", default="H20")
    a = p.parse_args(argv)
    if (
        len(set(a.steps)) != len(a.steps)
        or min(a.blocks, a.warmups, a.images, a.batch, a.chunk) < 1
        or a.images < 2
        or a.chunk % a.batch
        or a.images % a.batch
    ):
        p.error("Invalid counts or duplicate steps; images and chunk must divide by batch")
    try:
        cfg_tag(a.cfg)
    except ValueError as exc:
        p.error(str(exc))
    return a


def main(argv=None):
    a = parse(argv)

    import numpy as np
    import torch

    import mind_the_cache.model.lpd as lpd
    from mind_the_cache.cache.harness import install, parity, variant_options
    from mind_the_cache.cache.schedule import run_groups, steps
    from mind_the_cache.model.vqgan import VQModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    gpu = torch.cuda.get_device_name()
    if a.require_gpu.lower() not in gpu.lower():
        raise RuntimeError(f"Expected {a.require_gpu}, got {gpu}")
    a.out.mkdir(parents=True, exist_ok=True)
    check_other_cfgs(a.out, a.cfg)
    tag = cfg_tag(a.cfg)
    files = {s: a.orders_dir / f"res256_steps{s}_repulsion2.json" for s in a.steps}
    sources = [
        Path(__file__).resolve(),
        ROOT / "cache/harness.py",
        ROOT / "cache/schedule.py",
        ROOT / "model/lpd.py",
        ROOT / "model/block.py",
        ROOT / "model/vqgan.py",
        ROOT / "cache/group_sizes_lookup.json",
    ]
    protocol = dict(
        gpu=gpu,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        commit=revision(ROOT),
        source={str(f.relative_to(ROOT)): digest(f) for f in sources},
        checkpoint=digest(a.checkpoint),
        tokenizer=digest(a.tokenizer),
        cfg=a.cfg,
        cfg_tag=tag,
        seed=a.seed,
        arms=list(ARMS),
        phase=a.phase,
        steps=sorted(a.steps),
        orders={str(s): digest(f) for s, f in files.items()},
        blocks=a.blocks,
        warmups=a.warmups,
        images=a.images,
        batch=a.batch,
        chunk=a.chunk,
        pixels="engine.evaluate: ((x+1)/2 in decoder dtype) -> float32 *255, clip, round half even",
        stats=digest(a.stats) if a.phase == "fid" else None,
    )
    manifest = protocol_path(a.out, a.phase, a.cfg)
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise RuntimeError("Protocol differs from existing results; use a new directory")
    write(manifest, protocol)
    model = lpd.lpd_l(img_size=256).eval()
    w = load_state(a.checkpoint)
    model.load_state_dict(w["model"])
    del w
    vq = VQModel(codebook_size=16384).eval()
    w = load_state(a.tokenizer)
    vq.load_state_dict(w.get("model", w))
    del w
    model.cuda()
    vq.cuda()
    schedule_order = list(a.steps)
    random.Random(a.seed).shuffle(schedule_order)
    if a.phase == "fid":
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

        fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).cuda().eval()
        ref = np.load(a.stats)
        fid = fid_factory(ref["mu"], ref["sigma"], "cuda")
    for s in schedule_order:
        group = run_groups(256, s, ROOT / "cache/group_sizes_lookup.json", "released")
        plan = steps(group)
        raw = json.loads(files[s].read_text())
        need = max(a.blocks, a.warmups, a.images if a.phase == "fid" else 1)
        if len(raw) < need or any(sorted(x) != list(range(SEQ_LEN)) for x in raw[:need]):
            raise ValueError(f"{s}: need {need} complete orders; no silent cycling")
        orders_all = torch.tensor(raw[:need], device="cuda", dtype=torch.long)
        mask = torch.full((SEQ_LEN + 1, SEQ_LEN + 1), -torch.inf, device="cuda", dtype=torch.float32)
        start = 0
        for n in [1, *group]:
            mask[start : start + n, : start + n] = 0
            start += n
        masks = [mask[t.past : t.end, : t.end] for t in plan]

        def inputs(i, b, quality=False):
            labels = quality_labels(i, b, a.images) if quality else [j % 1000 for j in range(i, i + b)]
            return torch.tensor(labels, device="cuda"), orders_all[i : i + b]

        def sample(labels, orders):
            return model.sample_tokens(
                bsz=len(labels),
                cfg=a.cfg,
                cfg_schedule="linear",
                labels=labels,
                temperature=1.0,
                group_sizes=group,
                orders=orders,
                attn_mask=mask,
                top_k=0,
                top_p=1.0,
            )

        def decode(ids, b):
            return vq.decode_code(ids, (b, -1, 16, 16))

        def scope(arm):
            return install(torch, model, plan, masks, **variant_options(arm))

        # Gate each schedule at the actual generation batch before collecting results.
        b = 1 if a.phase == "timing" else a.batch
        labels, orders = inputs(0, b, a.phase == "fid")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(a.seed)
            data, g0 = parity(torch, lpd, model, plan, masks, orders, lambda: sample(labels, orders), ARMS[0], b)
            torch.manual_seed(a.seed)
            _, g1 = parity(torch, lpd, model, plan, masks, orders, lambda: sample(labels, orders), ARMS[1], b, data)
        del data, _
        write(gate_path(a.out, a.phase, s, a.cfg), dict(steps=s, cfg=a.cfg, released=g0, optimized=g1))
        if not g0["passed"] or not g1["passed"]:
            raise RuntimeError(f"Parity failed at {s} steps, {tag}")
        if a.phase == "timing":
            dest = timing_path(a.out, s, a.cfg)
            rows = []
            # Each block warms the installed arm before timing, preserving reusable buffers.
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for block in range(a.blocks):
                    arms = list(ARMS)
                    random.Random(a.seed + block).shuffle(arms)
                    labels, orders = inputs(block, 1)
                    for arm in arms:
                        with scope(arm):
                            for j in range(a.warmups):
                                torch.manual_seed(a.seed + 100000 + j)
                                decode(sample(labels, orders), 1)
                            torch.manual_seed(a.seed + block)
                            torch.cuda.synchronize()
                            t = time.perf_counter()
                            im = decode(sample(labels, orders), 1)
                            torch.cuda.synchronize()
                            elapsed = (time.perf_counter() - t) * 1000
                            del im
                        rows.append(dict(block=block, arm=arm, ms=elapsed))
                    write(
                        dest,
                        dict(
                            complete=block + 1 == a.blocks,
                            steps=s,
                            cfg=a.cfg,
                            cfg_tag=tag,
                            rows=rows,
                            medians={arm: statistics.median(r["ms"] for r in rows if r["arm"] == arm) for arm in ARMS},
                        ),
                    )
        else:
            pixel_checks = {}
            for arm in ARMS:
                with torch.inference_mode(), scope(arm):
                    # Pixel check on image 0: decoder range and GPU vs CPU conversion agree.
                    labels, orders = inputs(0, 1, True)
                    torch.manual_seed(a.seed)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        im = decode(sample(labels, orders), 1)
                    gpu_px, cpu_px = decoded_to_uint8(im).cpu(), decoded_to_uint8(im.cpu())
                    if not torch.equal(gpu_px, cpu_px):
                        raise RuntimeError("GPU and CPU pixel conversion disagree")
                    x = im.float()
                    pixel_checks[arm] = dict(
                        dtype=str(im.dtype),
                        min=float(x.min()),
                        max=float(x.max()),
                        clipped_fraction=float(((x < -1) | (x > 1)).float().mean()),
                        uint8_mean=float(gpu_px.float().mean()),
                    )
                    for lo in chunk_starts(a.images, a.chunk):
                        hi = min(lo + a.chunk, a.images)
                        feat_path, tok_path = chunk_paths(a.out, s, a.cfg, arm, lo)
                        if valid_chunk(feat_path, tok_path, hi - lo):
                            continue
                        features, tokens = [], []
                        for i in range(lo, hi, a.batch):
                            labels, orders = inputs(i, a.batch, True)
                            torch.manual_seed(a.seed + i)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                ids = sample(labels, orders)
                                im = decode(ids, a.batch)
                            pixels = decoded_to_uint8(im)
                            with torch.autocast("cuda", enabled=False):
                                f = fe(pixels)[0]
                            features.append(f.float().cpu().numpy())
                            tokens.append(ids.to(torch.int32).cpu().numpy().astype(np.uint16))
                        x, t = np.concatenate(features), np.concatenate(tokens)
                        if (
                            x.shape != (hi - lo, FEATURE_DIM)
                            or not np.isfinite(x).all()
                            or t.shape != (hi - lo, SEQ_LEN)
                        ):
                            raise ValueError("Invalid features or tokens")
                        # Tokens first: a chunk counts as complete only when both files are valid.
                        save_npy(tok_path, t)
                        save_npy(feat_path, x)
                        print(s, tag, arm, hi, flush=True)
            results, toks = {}, {}
            for arm in ARMS:
                parts = [chunk_paths(a.out, s, a.cfg, arm, lo) for lo in chunk_starts(a.images, a.chunk)]
                x = np.concatenate([np.load(fp) for fp, _ in parts])
                results[arm] = fid(x)
                del x
                toks[arm] = np.concatenate([np.load(tp) for _, tp in parts])
            same = toks[ARMS[0]] == toks[ARMS[1]]
            agreement = dict(identical_images=float(same.all(1).mean()), identical_tokens=float(same.mean()))
            write(
                fid_path(a.out, s, a.cfg),
                dict(
                    complete=True,
                    steps=s,
                    cfg=a.cfg,
                    cfg_tag=tag,
                    images=a.images,
                    batch=a.batch,
                    fid=results,
                    arm_agreement=agreement,
                    pixel_checks=pixel_checks,
                ),
            )


if __name__ == "__main__":
    main()
