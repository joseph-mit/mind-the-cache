"""CPU-only schedule construction, accounting and deterministic LPD order generation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

U = (2, 4, 5, 7, 8, 10, 11, 12)
V = (14, 15, 16, 17, 18, 18, 19, 19)
REUSE = {"small_first": [1, 20, *U, 20, *V, 20], "large_first": [1, 20, *V, 20, *U, 20]}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text())


def bind(path, obj):
    path = Path(path)
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Protocol changed: {path}; use a new output directory")
    else:
        write(path, obj)


def groups_ok(g, n, cap=None):
    if not g or any(type(x) is not int or x <= 0 for x in g) or g[0] != 1 or sum(g) != n:
        raise ValueError("Schedule must contain positive integer groups, first group 1, and exactly N tokens")
    if cap is not None and max(c + q for _, c, q in shapes(g)) > cap:
        raise ValueError("Combined row cap exceeded")
    return list(g)


def shapes(g):
    past = 0
    c = 1
    for q in g:
        yield past, c, q
        past += c
        c = q


def counts(g):
    a = list(shapes(g))
    return dict(
        steps=len(g),
        tokens=sum(g),
        max_rows=max(c + q for _, c, q in a),
        over_64=[i + 1 for i, (p, c, q) in enumerate(a) if c + q > 64],
        visits=sum(p for p, c, q in a),
        allowed=sum(c * (p + c) + q * (p + c + q) for p, c, q in a),
        dense=sum((c + q) * (p + c + q) for p, c, q in a),
        committed=1 + sum(g) - g[-1],
    )


def load_groups(repo, res, steps):
    g = read(Path(repo) / "cache/group_sizes_lookup.json")[f"{res} resolution"][f"{steps} steps"]
    groups_ok(g, (res // 16) ** 2)
    if len(g) != steps:
        raise ValueError("Unexpected schedule length")
    return g


def tail32(original):
    groups_ok(original, 1024)
    if len(original) != 48 or sum(original[:32]) != 512:
        raise ValueError("Released 512 schedule has changed; cannot apply this intervention")
    g = original[:32] + [32] * 16
    groups_ok(g, 1024, 64)
    return g


def verify_reuse(repo):
    # Recreate cache/schedule.py's exact construction, fail if its source schedule changed.
    g = load_groups(repo, 256, 20)
    rem = g[1:]
    for _ in range(3):
        rem.remove(20)
    rem.sort()
    expected = {"small_first": [1, 20, *rem[:8], 20, *rem[8:], 20], "large_first": [1, 20, *rem[8:], 20, *rem[:8], 20]}
    if expected != REUSE:
        raise ValueError("Repository Figure 4b schedules changed")
    if [counts(REUSE[k])["visits"] for k in REUSE] != [1659, 2352] or any(
        counts(v)["allowed"] != 64969 or counts(v)["dense"] != 68426 for v in REUSE.values()
    ):
        raise ValueError("Figure 4b invariant mismatch")
    return {k: list(v) for k, v in REUSE.items()}


def load_orders(path, n, need):
    raw = read(path)
    if not isinstance(raw, list) or len(raw) < need:
        raise ValueError(f"{path}: need {need} orders")
    # Validate type before casting; never cycle orders or silently truncate a malformed row.
    for i, row in enumerate(raw[:need]):
        if (
            not isinstance(row, list)
            or len(row) != n
            or any(type(x) is not int for x in row)
            or sorted(row) != list(range(n))
        ):
            raise ValueError(f"{path}: invalid order {i}")
    return np.asarray(raw[:need], dtype=np.int32)


def row_tile(n):
    return max(16, 1 << (n - 1).bit_length())


@lru_cache(maxsize=4)
def geometry(grid):
    xy = np.array([(i, j) for i in range(grid) for j in range(grid)], dtype=np.int16)
    diff = xy[:, None, :] - xy[None, :, :]
    d2 = np.sum(diff.astype(np.int32) ** 2, axis=2).astype(np.int16)
    neighbors = []
    for i in range(grid * grid):
        neighbors.append([(int(j), 1.0 / math.sqrt(int(d2[i, j]))) for j in np.flatnonzero((d2[i] > 0) & (d2[i] <= 2))])
    return xy, d2, neighbors


def lpd_order(groups, grid, seed, repulsion, proximity=1.0):
    """Equivalent incremental implementation of benchmarks/extended/lpd_order.py.

    Same row-major enumeration, Python random tie shuffling, proximity rule,
    Chebyshev repulsion, and Euclidean farthest-point fallback. Seed both RNGs
    explicitly; compare to the upstream implementation in the preflight test.
    """
    n = grid * grid
    groups_ok(groups, n)
    xy, d2, neighbors = geometry(grid)
    rng = random.Random(int(seed))
    np_rng = np.random.RandomState(int(seed) % 2**32)
    used = np.zeros(n, dtype=bool)
    score = np.zeros(n, dtype=np.float64)
    out = []

    def commit(indices):
        for j in indices:
            if used[j]:
                raise ValueError("Duplicate selected position")
            used[j] = True
            out.append(int(j))
            for k, weight in neighbors[j]:
                score[k] += weight

    commit([rng.choice(list(range(n)))])
    for q in groups[1:]:
        candidates = np.flatnonzero(~used).tolist()
        rng.shuffle(candidates)
        candidates.sort(key=lambda j: score[j], reverse=True)
        c1 = [j for j in candidates if score[j] >= proximity]
        c2 = [j for j in candidates if score[j] < proximity]
        chosen = []
        filtered = []
        idx = 0
        while len(chosen) < q and idx < len(c1):
            j = c1[idx]
            idx += 1
            if any(
                abs(int(xy[j, 0]) - int(xy[k, 0])) <= repulsion and abs(int(xy[j, 1]) - int(xy[k, 1])) <= repulsion
                for k in chosen
            ):
                filtered.append(j)
            else:
                chosen.append(j)
        c2.extend(filtered)
        c2.extend(c1[idx:])
        # upstream extends step_filtered with unvisited c1 before appending to c2
        remaining = q - len(chosen)
        if remaining:
            if len(c2) <= remaining:
                chosen.extend(c2)
            else:
                a = np.asarray(c2, dtype=np.int32)
                picked = []
                minimum = d2[np.asarray(chosen, dtype=np.int32)[:, None], a].min(axis=0).copy() if chosen else None
                for _ in range(remaining):
                    j = int(np_rng.randint(len(a))) if minimum is None else int(np.argmax(minimum))
                    picked.append(j)
                    row = d2[int(a[j]), a]
                    minimum = row.copy() if minimum is None else np.minimum(minimum, row)
                    minimum[picked] = 0
                chosen.extend(a[picked].tolist())
        if len(chosen) != q:
            raise ValueError("Incomplete group")
        commit(chosen)
    if len(out) != n or not used.all():
        raise ValueError("Invalid generated order")
    return out


def order_task(args):
    g, grid, seed, rep = args
    return lpd_order(g, grid, seed, rep)


def uniform(n, s):
    q, r = divmod(n - 1, s - 1)
    return groups_ok([1] + [q] * (s - 1 - r) + [q + 1] * r, n, 64)


def pool(original, modified, seed, count=48, step_counts=(40, 48, 56, 64)):
    """Bounded randomized search space; random moves preserve token count/cap."""
    if count < 8:
        raise ValueError("Candidate pool must have >=8 schedules")
    rng = random.Random(seed)
    n = sum(original)
    entries = {"tail32": list(modified)}
    for s in step_counts:
        entries[f"uniform{s}"] = uniform(n, s)
    unique = {tuple(g) for g in entries.values()}
    attempts = 0
    while len(entries) < count and attempts < count * 100:
        attempts += 1
        g = list(rng.choice(list(entries.values())))
        for _ in range(rng.randint(5, 50)):
            a, b = rng.sample(range(1, len(g)), 2)
            amount = min(g[a] - 1, rng.randint(1, 4))
            if amount <= 0:
                continue
            h = g.copy()
            h[a] -= amount
            h[b] += amount
            if max(c + q for _, c, q in shapes(h)) <= 64:
                g = h
        if tuple(g) not in unique:
            unique.add(tuple(g))
            entries[f"candidate{len(entries):03d}"] = g
    if len(entries) != count:
        raise ValueError("Insufficient distinct feasible schedules")
    return entries


def calibration_shapes():
    # Actual total rows around power-of-two boundaries; cover context length and split.
    rows = [(0, 1, 1)]
    for p in (32, 256, 512, 768, 960):
        for n in (8, 16, 17, 24, 32, 33, 48, 64):
            if p + n <= 1025:
                rows.append((p, n // 2, n - n // 2))
    for p in (256, 768):
        for n in (16, 32, 64):
            for c in (n // 4, 3 * n // 4):
                rows.append((p, c, n - c))
    return sorted(set(rows))


def predicted(g, rows, tile, layers=24):
    # Interpolate only within the same power-of-two row-tile bucket. Inverse
    # distance across measured prefix/row/split anchors; no claim of exact costs.
    measurements = [r for r in rows if r["tile"] == tile and r.get("status") == "complete"]
    total = 0.0
    for p, c, q in shapes(g):
        n = c + q
        compatible = [r for r in measurements if row_tile(r["c"] + r["q"]) == row_tile(n)]
        if not compatible:
            raise ValueError(f"Unmeasured tile bucket {row_tile(n)}")

        def distance(r):
            return (
                ((r["past"] - p) / 256) ** 2
                + ((r["c"] + r["q"] - n) / 16) ** 2
                + ((r["c"] / (r["c"] + r["q"]) - c / n) / 0.25) ** 2
            )

        closest = sorted(compatible, key=distance)[:4]
        exact = [r for r in closest if distance(r) == 0]
        if exact:
            total += exact[0]["median_ms"]
        else:
            w = [1 / max(distance(r), 1e-9) for r in closest]
            total += sum(v * r["median_ms"] for v, r in zip(w, closest)) / sum(w)
    return layers * total


def choose_screen(entries, pred, seed, budgets=(0.9, 1.0, 1.1), per_budget=2):
    """Freeze cost-ranked shortlist + matched-size random control before generation."""
    baseline = pred["tail32"]
    heuristic = "uniform48" if "uniform48" in entries else next(k for k in entries if k.startswith("uniform"))
    ranked = sorted((k for k in entries if k not in ("tail32", heuristic)), key=lambda k: (pred[k], k))
    guided = []
    for ratio in budgets:
        options = [k for k in ranked if pred[k] <= baseline * ratio and k not in guided]
        if options:
            picks = [options[0]]
            if per_budget > 1 and len(options) > 1:
                picks.append(options[-1])
            picks.extend(k for k in options[1:-1] if k not in picks)
            guided.extend(picks[:per_budget])
    fallback = not guided
    if fallback:
        guided = ranked[:per_budget]  # measured budgets still enforced
    # Preserve equally sized disjoint comparison sets when the pool is small.
    guided = guided[: len(ranked) // 2]
    remaining = [k for k in ranked if k not in guided]
    random_control = random.Random(seed + 202).sample(remaining, min(len(guided), len(remaining)))
    # Include one simple equal-size schedule as a fixed heuristic, not search result.
    return {
        "cost_guided": guided,
        "random_control": random_control,
        "uniform_control": [heuristic],
        "fallback_no_predicted_feasible": fallback,
        "all": list(dict.fromkeys(["tail32", heuristic, *guided, *random_control])),
    }


def selection(screen, policies, budgets):
    """Freeze absolute budgets from screen baseline, never select on held-out data."""
    base = screen.get("tail32")
    if base is None:
        raise ValueError("Search baseline must pass timing and FID")
    policy_names = {
        "cost_guided": list(dict.fromkeys(["tail32", *policies["cost_guided"]])),
        "random_control": list(dict.fromkeys(["tail32", *policies["random_control"]])),
        "uniform_control": ["tail32", *policies["uniform_control"]],
        "all_screened": policies["all"],
    }
    decisions = []
    for ratio in budgets:
        limit = base["ms_image"] * ratio
        for policy, names in policy_names.items():
            eligible = [screen[k] for k in names if k in screen and screen[k]["ms_image"] <= limit]
            chosen = min(eligible, key=lambda x: (x["fid"], x["ms_image"], x["name"])) if eligible else None
            decisions.append(
                dict(
                    policy=policy,
                    ratio=ratio,
                    budget_ms_image=limit,
                    selected=chosen["name"] if chosen else None,
                    screen_fid=chosen["fid"] if chosen else None,
                    screen_ms_image=chosen["ms_image"] if chosen else None,
                )
            )
    selected = list(dict.fromkeys(["tail32", *[d["selected"] for d in decisions if d["selected"] is not None]]))
    return dict(
        decisions=decisions,
        selected=selected,
        notes="Selection uses only screening data. Confirm candidates on fresh seeds/orders; report each missed deadline without changing the selection.",
    )
