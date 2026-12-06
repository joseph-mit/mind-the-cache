"""Recorded demo traces: one class, seed and order, generated once per cache implementation.

Each run has its own clock. Its step times are CUDA-event intervals from the start of the
request to the end of each step's prediction, and ``decode_end_ms`` closes the request
after VQ decoding. Playback aligns the runs at time zero; it never mixes their clocks.
"""
from __future__ import annotations

import base64
import binascii
import json
from importlib import resources
from pathlib import Path

SCHEMA = "mind-the-cache.demo-trace.v1"


def class_names() -> list[str]:
    """ImageNet-1k class names indexed by class ID (the category list shipped with torchvision)."""
    text = resources.files("mind_the_cache.demo").joinpath("imagenet_classes.json").read_text()
    return json.loads(text)


def resolve_class(value) -> tuple[int, str]:
    """Return ``(id, name)`` for an integer ID or an exact class name; reject anything else."""
    names = class_names()
    text = str(value).strip()
    if text.isdigit():
        index = int(text)
        if 0 <= index < len(names):
            return index, names[index]
        raise ValueError(f"Class ID {index} is outside 0..{len(names) - 1}")
    matches = [i for i, name in enumerate(names) if name.lower() == text.lower()]
    if len(matches) != 1:
        raise ValueError(f"Unknown ImageNet class {text!r}; use an ID from 0 to {len(names) - 1} or an exact name")
    return matches[0], names[matches[0]]


def _increasing(values) -> bool:
    return all(isinstance(v, (int, float)) and v >= 0 for v in values) and all(
        a <= b for a, b in zip(values, values[1:]))


def validate(trace: dict) -> dict:
    """Check a trace's structure and internal consistency; returns it unchanged."""
    if trace.get("schema") != SCHEMA:
        raise ValueError(f"Expected schema {SCHEMA}")
    groups = trace["groups"]
    if sum(groups) != len(trace["order"]) or sorted(trace["order"]) != list(range(len(trace["order"]))):
        raise ValueError("The order must be a permutation of the token grid covered by the groups")
    class_id, class_name = resolve_class(trace["class_id"])
    if class_name != trace["class_name"]:
        raise ValueError("class_name does not match class_id")
    if not trace["runs"]:
        raise ValueError("A trace needs at least one run")
    seen = set()
    for run in trace["runs"]:
        name = run["implementation"]
        if name in seen:
            raise ValueError(f"Duplicate run for {name}")
        seen.add(name)
        steps = run["step_end_ms"]
        if len(steps) != len(groups) or not _increasing([*steps, run["decode_end_ms"]]):
            raise ValueError(f"{name}: step times must be one nondecreasing value per step, then decode")
        try:
            png = base64.b64decode(run["image_png_base64"], validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError(f"{name}: image is not valid base64") from error
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"{name}: image is not a PNG")
    for pair, same in trace.get("token_agreement", {}).items():
        left, _, right = pair.partition("|")
        if left not in seen or right not in seen or not isinstance(same, bool):
            raise ValueError(f"Token agreement entry {pair!r} does not name two recorded runs")
    return trace


def load(path) -> dict:
    return validate(json.loads(Path(path).read_text()))


def summary(trace: dict) -> list[dict]:
    """Per-run completion times and the fastest run, computed from the recorded timestamps."""
    rows = [dict(implementation=r["implementation"], label=r.get("label", r["implementation"]),
                 completion_ms=r["decode_end_ms"], tokens_ms=r["step_end_ms"][-1]) for r in trace["runs"]]
    fastest = min(rows, key=lambda row: row["completion_ms"])
    for row in rows:
        row["fastest"] = row is fastest
    return rows
