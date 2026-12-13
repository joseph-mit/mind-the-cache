"""ADM FID, resumable paired bootstrap, audited latency contrasts and plots."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from pathlib import Path

import numpy as np

from mind_the_cache.benchmarks.extended.schedule_eval import check_chunk, save_npz
from mind_the_cache.benchmarks.extended.schedule_utils import canonical_hash, digest, read, write


def ci(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


class FID:
    def __init__(self, ref_stats, device):
        import torch

        self.t = torch
        self.device = device
        with np.load(ref_stats, allow_pickle=False) as ref:
            mu = ref["mu"]
            sigma = ref["sigma"]
        if (
            mu.shape != (2048,)
            or sigma.shape != (2048, 2048)
            or not np.isfinite(mu).all()
            or not np.isfinite(sigma).all()
        ):
            raise ValueError("Invalid ADM reference statistics")
        self.mu = torch.as_tensor(mu, dtype=torch.float64, device=device)
        self.cov = torch.as_tensor(sigma, dtype=torch.float64, device=device)
        self.cov = (self.cov + self.cov.T) / 2
        w, v = torch.linalg.eigh(self.cov)
        if float(w.min()) < -1e-7 * max(1.0, float(w.max())):
            raise ValueError("Reference covariance is not PSD")
        self.root = (v * w.clamp_min(0).sqrt()) @ v.T
        self.ref_trace = self.cov.trace()

    def __call__(self, x):
        t = self.t
        n = len(x)
        if n < 2:
            raise ValueError("FID needs at least 2 observations")
        mu = x.mean(0)
        z = x - mu
        cov = z.T @ z / (n - 1)
        m = self.root @ cov @ self.root
        eig = t.linalg.eigvalsh((m + m.T) / 2)
        if float(eig.min()) < -1e-7 * max(1.0, float(eig.max())):
            raise ValueError("Non-PSD covariance product")
        v = float((mu - self.mu).square().sum() + cov.trace() + self.ref_trace - 2 * eig.clamp_min(0).sqrt().sum())
        if not math.isfinite(v) or v < -1e-5:
            raise ValueError("Invalid FID")
        return max(0.0, v)


def collect(root):
    root = Path(root)
    p = read(root / "protocol.json")
    complete = read(root / "complete.json")
    ph = canonical_hash(p)
    expected = [f"features_{lo:07d}.npz" for lo in range(0, p["images"], p["chunk"])]
    if (
        not complete.get("complete")
        or complete.get("protocol_hash") != ph
        or complete.get("feature_files") != sorted(expected)
        or {v.name for v in root.glob("features_*.npz")} != set(expected)
    ):
        raise ValueError(f"Incomplete features: {root}")
    fs = []
    orders = []
    hashes = {}
    for lo, name in zip(range(0, p["images"], p["chunk"]), expected):
        f, o = check_chunk(root / name, p, lo)
        fs.append(f)
        orders.append(o)
        hashes[name] = digest(root / name)
    return p, np.concatenate(fs), np.concatenate(orders), hashes


def point_fid(root, ref, device):
    root = Path(root)
    p, x, _, hashes = collect(root)
    ident = dict(protocol_hash=canonical_hash(p), files=hashes, reference=digest(ref))
    if ident["reference"] != p["reference_stats_sha256"]:
        raise ValueError("Wrong reference statistics")
    dest = root / "point.json"
    if dest.exists():
        r = read(dest)
        if r["identity"] != ident:
            raise ValueError("Stale point FID")
        return r["fid"]
    fid = FID(ref, device)
    v = fid(fid.t.as_tensor(x, dtype=fid.t.float64, device=device))
    write(dest, dict(identity=ident, fid=v))
    return v


def draws_for(root, ref, device, resamples, seed):
    root = Path(root)
    p, x, oh, hashes = collect(root)
    ident = dict(
        protocol_hash=canonical_hash(p),
        files=hashes,
        reference=digest(ref),
        resamples=resamples,
        seed=seed,
        method="paired percentile, numpy SeedSequence([seed,draw])",
        stats_device=device,
    )
    if ident["reference"] != p["reference_stats_sha256"]:
        raise ValueError("Wrong reference statistics")
    dest = root / "bootstrap.npz"
    existing = []
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            if str(z["identity"]) != canonical_hash(ident):
                raise ValueError("Bootstrap protocol changed; use a new output directory")
            existing = z["draws"].tolist()
            point = float(z["point"])
            if len(existing) > resamples or not np.isfinite(existing).all() or not math.isfinite(point):
                raise ValueError("Invalid bootstrap checkpoint")
        if len(existing) == resamples:
            return p, oh, point, np.asarray(existing)
    fid = FID(ref, device)
    t = fid.t
    tensor = t.as_tensor(x, dtype=t.float64, device=device)
    del x
    point = fid(tensor)
    for i in range(len(existing), resamples):
        idx = np.random.default_rng(np.random.SeedSequence([seed, i])).integers(0, len(tensor), size=len(tensor))
        z = tensor[t.as_tensor(idx, device=device, dtype=t.long)]
        existing.append(fid(z))
        del z
        if (i + 1) % 10 == 0 or i + 1 == resamples:
            save_npz(dest, identity=np.array(canonical_hash(ident)), point=np.array(point), draws=np.asarray(existing))
            print("bootstrap", root.name, i + 1, "/", resamples, flush=True)
    return p, oh, point, np.asarray(existing)


def protocol_match(a, b, keys):
    for k in keys:
        if a.get(k) != b.get(k):
            raise ValueError(f"Protocol mismatch: {k}")


def verify_fid_pair(a, b, oa, ob):
    keys = [
        "gpu",
        "capability",
        "memory_bytes",
        "torch",
        "cuda",
        "git_commit",
        "repo_sha256",
        "experiment_sha256",
        "checkpoint",
        "tokenizer",
        "resolution",
        "cfg",
        "cfg_schedule",
        "temperature",
        "top_k",
        "top_p",
        "precision",
        "pixel_protocol",
        "seed",
        "batch",
        "images",
        "chunk",
        "fixed_orders_sha256",
        "reference_stats_sha256",
        "order_seed",
        "feature_extractor",
        "feature_weights_sha256",
        "image_id_rule",
        "torch_fidelity_version",
    ]
    protocol_match(a, b, keys)
    if (
        a["arm"]["reader"] != b["arm"]["reader"]
        or a["arm"]["tile"] != b["arm"]["tile"]
        or a["arm"]["order"] != b["arm"]["order"]
    ):
        raise ValueError("Mixed reader/tile/order policies in schedule comparison")
    if a["arm"]["order"] == "fixed" and not np.array_equal(oa, ob):
        raise ValueError("Fixed spatial order hashes differ")


def timing_stats(root, arms, resamples=10000, seed=37):
    root = Path(root)
    p = read(root / "timing_protocol.json")
    r = read(root / "timing.json")
    if not r.get("complete") or r.get("protocol_hash") != canonical_hash(p):
        raise ValueError("Timing incomplete or stale")
    if len(set(arms)) != len(arms):
        raise ValueError("Duplicate timing arm")
    B = p["blocks"]
    matrix = []
    refs = None
    for name in arms:
        if name in r["failures"] or not r["gates"].get(name, {}).get("passed"):
            raise ValueError(f"Failed timing/gate {name}")
        rows = sorted((x for x in r["rows"] if x["name"] == name), key=lambda x: x["block"])
        if [x["block"] for x in rows] != list(range(B)):
            raise ValueError(f"Missing or duplicate timing blocks {name}")
        ids = [(x["seed"], x["class_ids"]) for x in rows]
        if refs is None:
            refs = ids
        elif ids != refs:
            raise ValueError("Unmatched timing inputs")
        x = np.asarray([x["ms_image"] for x in rows])
        if not np.all(np.isfinite(x) & (x > 0)) or not np.isclose(np.median(x), r["medians"][name]):
            raise ValueError("Invalid timing median")
        matrix.append(x)
    if all(next(a for a in p["arms"] if a["name"] == name)["order"] == "fixed" for name in arms):
        orderlists = [
            [x["order_hashes"] for x in sorted((z for z in r["rows"] if z["name"] == name), key=lambda z: z["block"])]
            for name in arms
        ]
        if any(o != orderlists[0] for o in orderlists[1:]):
            raise ValueError("Fixed timing orders differ")
    mat = np.stack(matrix)
    rng = np.random.default_rng(seed)
    ix = rng.integers(B, size=(resamples, B))
    boot = np.median(mat[:, ix], axis=-1)
    points = {
        name: dict(ms_image=float(np.median(mat[i])), ms_ci=ci(boot[i]) if B >= 2 else None)
        for i, name in enumerate(arms)
    }
    contrasts = []
    for i, j in itertools.combinations(range(len(arms)), 2):
        contrasts.append(
            dict(
                reference=arms[i],
                alternative=arms[j],
                delta_ms_image=float(np.median(mat[j]) - np.median(mat[i])),
                delta_ms_ci=ci(boot[j] - boot[i]) if B >= 2 else None,
                median_paired_delta_ms_image=float(np.median(mat[j] - mat[i])),
                wins=int(np.sum(mat[j] < mat[i])),
                blocks=B,
            )
        )
    return p, points, contrasts


def analyze(root, fid_root, arms, ref, device, resamples, seed, pilot=False):
    if resamples < 2:
        raise ValueError("At least two resamples required")
    root = Path(root)
    fid_root = Path(fid_root)
    p, lat, lcontr = timing_stats(root, arms, 10000, seed + 1)
    points = []
    fdraw = []
    first = None
    o0 = None
    for name in arms:
        fp, oh, fid, draw = draws_for(fid_root / name, ref, device, resamples, seed)
        if fp["arm"]["name"] != name or fp["arm"] != next(a for a in p["arms"] if a["name"] == name):
            raise ValueError("FID arm not identical to measured timing arm")
        protocol_match(
            fp,
            p,
            [
                "gpu",
                "capability",
                "torch",
                "cuda",
                "git_commit",
                "repo_sha256",
                "experiment_sha256",
                "checkpoint",
                "tokenizer",
                "resolution",
                "cfg",
                "cfg_schedule",
                "temperature",
                "top_k",
                "top_p",
                "precision",
                "pixel_protocol",
                "batch",
                "fixed_orders_sha256",
            ],
        )
        if fp["images"] != 50000 and not pilot:
            raise ValueError("Non-50K quality run must be explicitly labeled pilot")
        if first is None:
            first = fp
            o0 = oh
        else:
            verify_fid_pair(first, fp, o0, oh)
        points.append(
            dict(name=name, groups=fp["arm"]["groups"], **lat[name], fid=fid, fid_ci=ci(draw), images=fp["images"])
        )
        fdraw.append(draw)
    contrasts = []
    for c, (i, j) in zip(lcontr, itertools.combinations(range(len(arms)), 2)):
        contrasts.append(dict(**c, delta_fid=points[j]["fid"] - points[i]["fid"], delta_fid_ci=ci(fdraw[j] - fdraw[i])))
    for x in points:
        x["pareto"] = not any(
            y["fid"] <= x["fid"]
            and y["ms_image"] <= x["ms_image"]
            and (y["fid"] < x["fid"] or y["ms_image"] < x["ms_image"])
            for y in points
        )
    result = dict(
        status="pilot" if pilot else "complete",
        resolution=p["resolution"],
        gpu=p["gpu"],
        cfg=p["cfg"],
        batch=p["batch"],
        resamples=resamples,
        points=points,
        contrasts=contrasts,
        notes="Paired image-ID percentile FID bootstrap; common seeds do not imply identical draws across schedules. Marginal, not simultaneous CIs. Absolute FID bootstrap may be biased. Timing contrasts are paired block resamples of median differences. Quality and latency same batch; different seeds. Lower is better for both. No equivalence claim from CI including zero.",
    )
    write(root / "analysis.json", result)
    save_npz(root / "paired_bootstrap_draws.npz", names=np.array(arms), fid=np.stack(fdraw))
    with (root / "points.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0]))
        w.writeheader()
        w.writerows(points)
    if contrasts:
        with (root / "contrasts.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(contrasts[0]))
            w.writeheader()
            w.writerows(contrasts)
    plot(root, result)
    return result


def plot(root, result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
    for i, r in enumerate(result["points"]):
        color = f"C{i % 10}"
        x, y = r["ms_image"], r["fid"]
        ax.scatter(x, y, color=color, marker="o" if r["pareto"] else "x", label=r["name"])
        ax.annotate(r["name"], (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
        if r["ms_ci"]:
            ax.hlines(y, *r["ms_ci"], color=color, alpha=0.6)
        ax.vlines(x, *r["fid_ci"], color=color, alpha=0.6)
    ax.set(
        xlabel="Median latency (ms/image)",
        ylabel="FID (lower is better)",
        title=f"{result['gpu']} · {result['resolution']}px · batch {result['batch']} · CFG {result['cfg']}"
        + (" · PILOT" if result["status"] == "pilot" else ""),
    )
    ax.grid(alpha=0.2)
    ax.margins(0.2)
    fig.savefig(root / "fid_latency.pdf")
    fig.savefig(root / "fid_latency.png", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timing-root", type=Path, required=True)
    ap.add_argument("--fid-root", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    analyze(a.timing_root, a.fid_root, a.arms, a.stats, a.device, a.resamples, a.seed, a.pilot)


if __name__ == "__main__":
    main()
