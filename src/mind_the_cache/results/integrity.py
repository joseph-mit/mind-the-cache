"""Check that the packaged measurements are complete, consistent and unmodified."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import Counter

from mind_the_cache.results.data import FILES, load_json, rows, text

EXPECTED_CELLS = {
    "source20": {"released", "HH-masked", "HN-masked", "NH-masked", "NN-masked", "HH-indexed"},
    "target32": {"released", "HH-masked", "HN-masked", "NH-masked", "NN-masked"},
    "confirm32": {"released", "HH-masked", "HN-masked", "NH-masked", "NN-masked"},
}
BLOCKS = 7


class IntegrityError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def positive(value, label):
    number = float(value)
    require(math.isfinite(number) and number > 0, f"{label}: expected a positive finite time, found {value!r}")
    return number


def check_manifest(files=None):
    manifest = json.loads(text("MANIFEST.json"))
    require(set(manifest) == set(FILES), "MANIFEST.json and the documented file list disagree")
    for name in files or manifest:
        entry = manifest[name]
        body = text(name).encode("utf-8")
        require(hashlib.sha256(body).hexdigest() == entry["sha256"], f"{name}: SHA-256 differs from MANIFEST.json")
        if name.endswith(".csv"):
            count = sum(1 for _ in csv.DictReader(io.StringIO(body.decode("utf-8"))))
            require(count == entry["rows"], f"{name}: {count} rows, MANIFEST.json says {entry['rows']}")
    return len(manifest)


def check_cache():
    table = rows("cache_requests.csv")
    keys = Counter((r["run"], int(r["block"]), r["cell"]) for r in table)
    duplicates = [k for k, n in keys.items() if n > 1]
    require(not duplicates, f"Duplicate cache observations: {duplicates[:3]}")
    for run, cells in EXPECTED_CELLS.items():
        for cell in cells:
            blocks = sorted(b for (r, b, c) in keys if r == run and c == cell)
            require(blocks == list(range(1, BLOCKS + 1)), f"{run}/{cell}: blocks {blocks}, expected 1..{BLOCKS}")
    for r in table:
        label = f"{r['run']}/{r['cell']}/block {r['block']}"
        total = positive(r["request_ms"], label)
        parts = positive(r["token_stage_ms"], label) + positive(r["decode_ms"], label)
        # Stage intervals are CUDA events inside the synchronized wall-clock interval.
        require(parts <= total * 1.02, f"{label}: stage intervals exceed the request time")
    parity = {(r["run"], r["cell"]): r for r in rows("cache_parity.csv")}
    for run, cells in EXPECTED_CELLS.items():
        for cell in cells:
            gate = parity.get((run, cell))
            require(gate is not None and gate["passed"] == "True", f"{run}/{cell}: no passing parity record")
    runs = load_json("cache_runs.json")
    for run, settings in runs.items():
        require(sum(settings["groups"]) == 256 and len(settings["groups"]) == settings["steps"],
                f"{run}: group sizes do not cover the 16x16 grid in {settings['steps']} steps")
        require(not settings["failures"], f"{run}: recorded failures {settings['failures']}")
    return len(table)


def check_readers():
    sweep = rows("reader_sweep.csv")
    keys = Counter((int(r["batch"]), int(r["block"]), r["implementation"]) for r in sweep)
    require(max(keys.values()) == 1, "Duplicate reader observations")
    batches = sorted({b for b, _, _ in keys})
    for batch in batches:
        for impl in ("contiguous", "query_buffer_triton", "fused_query"):
            blocks = sorted(k for b, k, i in keys if b == batch and i == impl)
            require(blocks == list(range(1, BLOCKS + 1)), f"Reader sweep batch {batch}/{impl}: blocks {blocks}")
    for r in sweep:
        positive(r["ms_per_image"], f"reader sweep {r['batch']}/{r['block']}")
    pair = rows("projection_pair.csv")
    require(Counter((r["batch"], r["implementation"]) for r in pair) ==
            Counter({(b, i): BLOCKS for b in ("16", "24", "32") for i in ("projection_separate", "projection_fused")}),
            "Projection pair must have seven blocks per batch and implementation")
    fresh = rows("fresh_processes.csv")
    per_process = Counter(r["process"] for r in fresh)
    require(len(per_process) == 5 and set(per_process.values()) == {5}, "Expected five processes of five readers")
    return len(sweep) + len(pair) + len(fresh)


def check_search():
    from mind_the_cache.search.winners import FROZEN

    runs = rows("search_runs.csv")
    require(len(runs) == 18 and Counter(r["policy"] for r in runs) == Counter(
        {p: 3 for p in ("manual", "single", "joint_guided", "joint_blind", "unrelated", "whole")}),
        "Expected six policies with three replicates each")
    for r in runs:
        require(float(r["gpu_budget_s"]) == 180 and 0 < float(r["spent_gpu_s"]) <= 180,
                f"{r['policy']}/{r['replicate']}: GPU time outside the 180 s budget")
        positive(r["best_correct_ms"], f"{r['policy']}/{r['replicate']}")
    winners = {int(r["seed"]): r["winner_sha256"] for r in runs if r["policy"] == "whole"}
    require(winners == {seed: FROZEN[seed] for seed in (41, 42, 43)},
            "Whole-program winner digests differ from the frozen programs")
    held = rows("search_heldout.csv")
    require(len(held) == 36 and all(r["outcome"] == "passed" for r in held), "Expected 36 passing held-out records")
    return len(runs) + len(held)


def check_all() -> dict:
    """Run every check; returns the number of rows or files checked per group."""
    from mind_the_cache.search.winners import verify_frozen

    return dict(files=check_manifest(), cache_rows=check_cache(), reader_rows=check_readers(),
                search_rows=check_search(), frozen_programs=len(verify_frozen()))
