"""Compare sampled tokens and 8-bit pixels for eager execution and step replay.

Each worker draws its own samples. Order IDs, class labels and random seeds
identify the inputs. Only the digests of its outputs cross process boundaries.
"""

import hashlib
import json
import re

from mind_the_cache.benchmarks.extended.pareto import decoded_to_uint8

MODES = ("ordinary_normal", "step_graph")
MAX_PAIRS = 50_000


def request(index, seed):
    # A stride coprime to 1,000 visits every ImageNet class once per cycle.
    return dict(order=index, label=(337 * index + 13) % 1000, seed=seed + 100_000 + index)


def collect(sampler, decode, orders, count, seed, device="cuda"):
    """Run in the worker's inference and autocast contexts, after all timing."""
    import torch

    if not 1 <= count <= min(MAX_PAIRS, len(orders)):
        raise ValueError("Each requested pair needs its own order")
    rows = []
    for i in range(count):
        case = request(i, seed)
        order = orders[i]
        if len(order) != 256 or any(type(x) is not int for x in order) or sorted(order) != list(range(256)):
            raise ValueError(f"Invalid spatial order {i}")
        labels = torch.tensor([case["label"]], device=device)
        positions = torch.tensor([order], device=device)
        torch.manual_seed(case["seed"])
        # CUDA Graphs write the next result to the same storage.
        ids = sampler(labels, positions).clone()
        if ids.shape != (1, 256) or ids.dtype != torch.long or not ((ids >= 0) & (ids < 16384)).all():
            raise ValueError(f"Invalid sampled tokens for order {i}")
        image = decode(ids)
        if image.shape != (1, 3, 256, 256) or not torch.isfinite(image).all():
            raise ValueError(f"Invalid decoded image for order {i}")
        rgb = decoded_to_uint8(image).cpu().numpy()
        tokens = ids.cpu().numpy().astype("<u2")
        rows.append(
            dict(
                **case,
                token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
                rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            )
        )
    return rows


def compare(eager, replay, count):
    """Refuse mismatched inputs and report output disagreements separately."""
    if not 1 <= count <= MAX_PAIRS:
        raise ValueError("Invalid pair count")
    for mode, record in zip(MODES, (eager, replay)):
        if (
            record["status"] != "complete"
            or record["mode"] != mode
            or record["batch"] != 1
            or record["autocast_cache_enabled"] != (mode == "ordinary_normal")
            or len(record["samples"]) != count
        ):
            raise ValueError(f"Incomplete or incorrect run for {mode}")
    for key in ("gpu", "torch", "cuda", "assets", "source_sha256", "cfg", "steps", "groups", "seed"):
        if not eager[key] or eager[key] != replay[key]:
            raise ValueError(f"Mismatched or missing {key}")
    differences = {"token": [], "rgb": []}
    for i, (a, b) in enumerate(zip(eager["samples"], replay["samples"])):
        for key, value in request(i, eager["seed"]).items():
            if a[key] != value or b[key] != value:
                raise ValueError(f"Invalid {key} for pair {i}")
        for kind, indices in differences.items():
            key = f"{kind}_sha256"
            if not all(re.fullmatch("[0-9a-f]{64}", row[key]) for row in (a, b)):
                raise ValueError(f"Invalid {key} for pair {i}")
            if a[key] != b[key]:
                indices.append(i)
    return dict(
        pairs=count,
        token_matches=count - len(differences["token"]),
        rgb_matches=count - len(differences["rgb"]),
        different_orders=differences,
        passed=not any(differences.values()),
    )


def summarize(out, count):
    records = [json.loads((out / f"{mode}.json").read_text()) for mode in MODES]
    result = compare(*records, count)
    path = out / "comparison.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Identical token sequences in {result['token_matches']}/{count} pairs. "
        f"Identical 8-bit images in {result['rgb_matches']}/{count} pairs."
    )
    if not result["passed"]:
        raise SystemExit(f"Output mismatch. See {path} for the affected order IDs.")
