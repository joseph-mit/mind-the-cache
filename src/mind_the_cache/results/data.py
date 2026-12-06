"""Read the packaged measurement files."""
from __future__ import annotations

import csv
import io
import json
from importlib import resources

FILES = {
    "cache_requests.csv": "End-to-end request times (sampler plus VQ decode), ms, one H20, batch 1",
    "cache_parity.csv": "Parity gate of each cache cell against released LPD",
    "cache_runs.json": "Settings and software of the three cache runs",
    "layout_pairs.csv": "Median request time per layout cell for eight matched schedule pairs, ms",
    "fresh_processes.csv": "Five fresh processes, unprofiled requests at batch 1, ms per image",
    "reader_sweep.csv": "Three readers of one range-written cache, ms per image, batches 1 to 64",
    "projection_pair.csv": "Controlled projection pair, ms per image, batches 16, 24 and 32",
    "reader_transfer_batch24.csv": "Direct versus fused reading at batch 24 on other GPUs and generators",
    "search_runs.csv": "Search outcomes: six policies, three replicates, 180 GPU seconds each",
    "search_heldout.csv": "Frozen search choices on held-out 20- and 32-step workloads, ms per image",
    "environments.json": "Hardware and software of the reader sweep, cache study and quality run",
}


def path(name: str):
    return resources.files("mind_the_cache.results").joinpath("data", name)


def text(name: str) -> str:
    return path(name).read_text(encoding="utf-8")


def rows(name: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text(name))))


def load_json(name: str):
    return json.loads(text(name))
