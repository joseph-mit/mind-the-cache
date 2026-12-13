"""Paired percentile bootstrap of FID and median latency from saved run directories.

Only the run directories and the ADM reference statistics are needed, so the FP64
bootstrap can run on another machine (for example an A100) than the H20 that generated
the images. Each configuration's bootstrap draws are checkpointed under ``OUT/bootstrap``;
rerun with the same arguments to resume.

Several run directories (one CFG each) can be analysed together. Image IDs, classes and
seeds match across them, and so do the orders for a given step count, so contrasts across
CFG stay paired by image ID. Every configuration name carries its CFG (``32:cfg5.4:released``).
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from mind_the_cache.benchmarks.extended.pareto import (
    ARMS,
    FEATURE_DIM,
    GATE_KEYS,
    SEQ_LEN,
    cfg_tag,
    chunk_paths,
    chunk_starts,
    config_name,
    digest,
    fid_factory,
    fid_path,
    gate_path,
    protocol_path,
    timing_path,
    write,
)

SHARED = ("gpu", "torch", "cuda", "commit", "source", "checkpoint", "tokenizer", "seed", "arms")


def read(p):
    return json.loads(Path(p).read_text())


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def load_run(d):
    d = Path(d).resolve()
    protos = {}
    for p in sorted(d.glob("*_protocol.json")):
        x = read(p)
        protos.setdefault(x.get("phase"), []).append((p, x))
    if sorted(protos) != ["fid", "timing"] or any(len(v) != 1 for v in protos.values()):
        raise ValueError(f"{d}: expected exactly one timing and one FID protocol")
    (tp, t), (fp, f) = protos["timing"][0], protos["fid"][0]
    if t["cfg"] != f["cfg"]:
        raise ValueError(f"{d}: timing CFG {t['cfg']} differs from FID CFG {f['cfg']}")
    if tp != protocol_path(d, "timing", t["cfg"]) or fp != protocol_path(d, "fid", f["cfg"]):
        raise ValueError(f"{d}: protocol file names do not match their CFG")
    for k in SHARED:
        if t[k] != f[k]:
            raise ValueError(f"{d}: protocol mismatch: {k}")
    if f["batch"] != 1:
        raise ValueError("Primary comparison requires FID at batch one, as for latency")
    missing = set(f["steps"]) - set(t["steps"])
    if missing:
        raise ValueError(f"{d}: FID steps {sorted(missing)} have no timing")
    for s in f["steps"]:
        if t["orders"][str(s)] != f["orders"][str(s)]:
            raise ValueError(f"{d}: timing and FID orders differ at {s} steps")
        for phase in ("timing", "fid"):
            g = read(gate_path(d, phase, s, f["cfg"]))
            if not all(g[k]["passed"] for k in GATE_KEYS):
                raise ValueError(f"{d}: failed {phase} gate at {s} steps")
    return dict(dir=d, cfg=f["cfg"], timing=t, fid=f, protocols=[tp, fp])


def check_runs(runs):
    base = runs[0]
    for r in runs[1:]:
        for k in SHARED + ("images", "batch", "chunk", "stats"):
            if r["fid"][k] != base["fid"][k]:
                raise ValueError(f"Runs differ in {k}: {base['dir']} vs {r['dir']}")
        for k in ("blocks", "warmups"):
            if r["timing"][k] != base["timing"][k]:
                raise ValueError(f"Runs differ in timing {k}: {base['dir']} vs {r['dir']}")
    orders, seen = {}, set()
    for r in runs:
        for s in r["fid"]["steps"]:
            h = r["fid"]["orders"][str(s)]
            if orders.setdefault(s, h) != h:
                raise ValueError(f"Runs use different {s}-step orders")
            if (s, r["cfg"]) in seen:
                raise ValueError(f"{s} steps at {cfg_tag(r['cfg'])} appears in more than one run")
            seen.add((s, r["cfg"]))


def load_features(d, s, cfg, arm, n, chunk):
    tag = cfg_tag(cfg)
    starts = chunk_starts(n, chunk)
    for kind in ("features", "tokens"):
        found = {p.name for p in d.glob(f"{kind}_s{s}_{tag}_{arm}_*.npy")}
        expected = {getattr(chunk_paths(d, s, cfg, arm, lo)[kind == "tokens"], "name") for lo in starts}
        if found != expected:
            raise ValueError(f"Missing or unexpected {kind} chunks for {config_name(s, cfg, arm)}")
    parts, tokens, hashes = [], [], {}
    for lo in starts:
        fp, tp = chunk_paths(d, s, cfg, arm, lo)
        x, t = np.load(fp, allow_pickle=False), np.load(tp, allow_pickle=False)
        rows = min(chunk, n - lo)
        if x.shape != (rows, FEATURE_DIM) or not np.isfinite(x).all() or t.shape != (rows, SEQ_LEN):
            raise ValueError(f"Invalid chunk {fp}")
        parts.append(x)
        tokens.append(t)
        hashes[str(fp)] = digest(fp)
        hashes[str(tp)] = digest(tp)
    return np.concatenate(parts), np.concatenate(tokens), hashes


def bootstrap_fid(fid, z, n, resamples, seed, meta, path):
    """FID draws on shared resample indices, checkpointed per configuration."""
    import torch

    if path.exists():
        saved = np.load(path, allow_pickle=False)
        if json.loads(str(saved["meta"])) == meta and saved["fid"].shape == (resamples,):
            print("reusing", path.name, flush=True)
            return saved["fid"]
        raise ValueError(f"{path} was made with other inputs; use a new --out")
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for i in range(resamples):
        idx = torch.as_tensor(rng.integers(n, size=n), device=z.device)
        draws[i] = fid(z[idx])
        if (i + 1) % 100 == 0:
            print(meta["name"], i + 1, flush=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, fid=draws, meta=np.array(json.dumps(meta, sort_keys=True)))
    tmp.replace(path)
    return draws


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="Run directories, one CFG each")
    p.add_argument("--out", type=Path, required=True, help="Analysis directory")
    p.add_argument("--stats", type=Path, required=True, help="ADM reference statistics (hash-checked)")
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu; all FID arithmetic is FP64")
    p.add_argument("--require-gpu", help="Substring the analysis GPU name must contain, e.g. A100")
    p.add_argument("--allow-pilot", action="store_true")
    a = p.parse_args(argv)
    if a.resamples < 2:
        p.error("Need at least two resamples")
    import torch

    device_name = "cpu"
    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            p.error("CUDA requested but not available; use --device cpu")
        device_name = torch.cuda.get_device_name(torch.device(a.device))
        if a.require_gpu and a.require_gpu.lower() not in device_name.lower():
            raise RuntimeError(f"Expected analysis GPU {a.require_gpu}, got {device_name}")
    elif a.require_gpu:
        p.error("--require-gpu needs a CUDA device")
    runs = [load_run(d) for d in a.runs]
    check_runs(runs)
    f0, t0 = runs[0]["fid"], runs[0]["timing"]
    n, B, R = f0["images"], t0["blocks"], a.resamples
    if n != 50000 and not a.allow_pilot:
        raise ValueError("Use --allow-pilot for non-50K runs")
    if B < 2 or n < 2:
        raise ValueError("Insufficient observations")
    stats_hash = digest(a.stats)
    if stats_hash != f0["stats"]:
        raise ValueError("Reference stats hash mismatch")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "bootstrap").mkdir(exist_ok=True)
    ref = np.load(a.stats)
    fid = fid_factory(ref["mu"], ref["sigma"], a.device)
    keys = sorted(
        ((s, r["cfg"], arm, r) for r in runs for s in r["fid"]["steps"] for arm in ARMS),
        key=lambda k: (k[1], k[0], ARMS.index(k[2])),
    )
    names = [config_name(s, cfg, arm) for s, cfg, arm, _ in keys]
    # Shared indices: the same resampled image IDs for every configuration, the same
    # resampled block indices for every latency arm.
    timing_idx = np.random.default_rng(a.seed + 1).integers(B, size=(R, B))
    fb = np.empty((len(keys), R))
    tb = np.empty_like(fb)
    points, hashes, result_hashes, tokens = [], {}, {}, {}
    for j, (s, cfg, arm, run) in enumerate(keys):
        d = run["dir"]
        tpath, fpath = timing_path(d, s, cfg), fid_path(d, s, cfg)
        x, y = read(tpath), read(fpath)
        if (
            not x["complete"]
            or not y["complete"]
            or y["images"] != n
            or y["batch"] != f0["batch"]
            or x["cfg"] != cfg
            or y["cfg"] != cfg
        ):
            raise ValueError(f"Incomplete or inconsistent result for {names[j]}")
        result_hashes[str(tpath)] = digest(tpath)
        result_hashes[str(fpath)] = digest(fpath)
        rows = sorted((r for r in x["rows"] if r["arm"] == arm), key=lambda r: r["block"])
        if [r["block"] for r in rows] != list(range(B)):
            raise ValueError(f"Missing/duplicate timing blocks for {names[j]}")
        lat = np.array([r["ms"] for r in rows])
        if not (np.isfinite(lat).all() and (lat > 0).all()):
            raise ValueError(f"Invalid latency for {names[j]}")
        if not np.isclose(np.median(lat), x["medians"][arm]):
            raise ValueError("Timing median mismatch")
        tb[j] = np.median(lat[timing_idx], axis=1)
        features, toks, h = load_features(d, s, cfg, arm, n, f0["chunk"])
        hashes.update(h)
        tokens[s, cfg, arm] = toks
        z = torch.as_tensor(features, dtype=torch.float64, device=a.device)
        del features
        observed = fid(z)
        if not np.isclose(observed, y["fid"][arm], atol=1e-4, rtol=1e-6):
            raise ValueError(f"FID mismatch {names[j]}: {observed} vs {y['fid'][arm]}")
        meta = dict(
            name=names[j],
            seed=a.seed,
            resamples=R,
            images=n,
            stats=stats_hash,
            chunks=digest_list(sorted((Path(k).name, v) for k, v in h.items())),
        )
        fb[j] = bootstrap_fid(fid, z, n, R, a.seed, meta, a.out / "bootstrap" / (names[j].replace(":", "_") + ".npz"))
        del z
        points.append(
            dict(
                name=names[j],
                steps=s,
                cfg=cfg,
                cfg_tag=cfg_tag(cfg),
                arm=arm,
                run=str(d),
                ms=float(np.median(lat)),
                fid=observed,
                ms_ci=interval(tb[j]),
                fid_ci=interval(fb[j]),
            )
        )
    agreement = []
    for s, cfg in sorted({(s, cfg) for s, cfg, _, _ in keys}, key=lambda k: (k[1], k[0])):
        same = tokens[s, cfg, ARMS[0]] == tokens[s, cfg, ARMS[1]]
        agreement.append(
            dict(
                steps=s,
                cfg=cfg,
                cfg_tag=cfg_tag(cfg),
                identical_images=float(same.all(1).mean()),
                identical_tokens=float(same.mean()),
            )
        )
    contrasts = []
    for i, j in itertools.combinations(range(len(keys)), 2):
        contrasts.append(
            dict(
                reference=names[i],
                alternative=names[j],
                delta_fid=points[j]["fid"] - points[i]["fid"],
                delta_fid_ci=interval(fb[j] - fb[i]),
                delta_ms=points[j]["ms"] - points[i]["ms"],
                delta_ms_ci=interval(tb[j] - tb[i]),
            )
        )
    np.savez_compressed(a.out / "pareto_bootstrap_draws.npz", names=np.array(names), fid=fb, ms=tb)
    write(
        a.out / "pareto_stats.json",
        dict(
            method="paired percentile bootstrap; shared image-ID and timing-block resample indices",
            resamples=R,
            seed=a.seed,
            images=n,
            blocks=B,
            batch=f0["batch"],
            cfgs=sorted({r["cfg"] for r in runs}),
            generation_gpu=f0["gpu"],
            analysis=dict(device=a.device, device_name=device_name, torch=str(torch.__version__), dtype="float64"),
            stats_file=dict(path=str(a.stats.resolve()), sha256=stats_hash),
            runs=[
                dict(
                    dir=str(r["dir"]),
                    cfg=r["cfg"],
                    cfg_tag=cfg_tag(r["cfg"]),
                    steps=sorted(r["fid"]["steps"]),
                    protocol_hashes={str(q): digest(q) for q in r["protocols"]},
                )
                for r in runs
            ],
            result_hashes=result_hashes,
            feature_hashes=hashes,
            points=points,
            arm_agreement=agreement,
            contrasts=contrasts,
            notes=[
                "Delta = alternative minus reference; negative is better for FID and latency.",
                "Marginal 95% percentile intervals; not simultaneous or multiplicity-adjusted.",
                "Latency blocks from different run directories were timed in different sessions and are "
                "matched by block index, not interleaved.",
                "arm_agreement reports measured token agreement between arms; it is not assumed.",
            ],
        ),
    )


def digest_list(items):
    import hashlib

    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


if __name__ == "__main__":
    main()
