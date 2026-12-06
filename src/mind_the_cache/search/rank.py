"""Rank native layout/reader pairs from training probes before running target generations."""
import argparse
import json
from pathlib import Path
import random
import math
from mind_the_cache.cache.layouts import CELLS, NATIVE
from mind_the_cache.cache.schedule import load_groups, steps


def cost(anchor, cell, target, use_reuse):
    # W prices the writer and temporary staging. R times one complete reader call.
    # The finite difference changes only the size of the older live prefix.
    record = anchor["cells"][cell]
    full, short = record["full"], record["short"]
    delta_prefix = anchor["past"] - record["short_past"]
    marginal = (full["read_us"] - short["read_us"]) / delta_prefix if delta_prefix else 0.
    older = target.past - anchor["past"] if use_reuse else 0
    return full["write_only_us"] + max(0., full["read_us"] + marginal * older)


LAYOUTS = tuple(cell for cell in CELLS if cell.endswith("-masked"))
FAMILIES = {"native": NATIVE, "masked-layouts": LAYOUTS}


def rank(probes, groups, seed=41, family="native"):
    candidates = FAMILIES[family]
    if not probes.get("complete"):
        raise ValueError("An interrupted probe cannot rank candidates")
    estimates = {p: dict.fromkeys(candidates, 0.) for p in ("joint", "no_reuse", "additive")}
    interactions = []
    anchors = probes["anchors"]
    if not anchors or len({a["step"] for a in anchors}) != len(anchors):
        raise ValueError("Need nonempty, uniquely numbered calibration anchors")
    required = CELLS if family == "native" else LAYOUTS
    for anchor in anchors:
        if not set(required) <= set(anchor["cells"]):
            raise ValueError(f"Anchor {anchor['step']} lacks measurements for the {family} family")
        for cell in required:
            record = anchor["cells"][cell]
            if not 0 <= record["short_past"] <= anchor["past"]:
                raise ValueError(f"Invalid shortened prefix at {anchor['step']} / {cell}")
            for value in (record["full"]["write_only_us"], record["full"]["read_us"], record["short"]["read_us"]):
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Nonfinite or negative probe at {anchor['step']} / {cell}")
    for t in steps(groups):
        # Match row geometry. In a tie, use the earlier training anchor. Using only
        # row counts here keeps target history out of the no-reuse control.
        a = min(anchors, key=lambda x: (abs(x["queries"] - t.queries) + abs(x["added"] - t.added),
                                        x["step"]))
        stage_contrasts = {}
        for cell in candidates:
            measured = cost(a, cell, t, True)
            additive = measured
            if cell.startswith("NN"):
                op = cell[3:]
                additive = cost(a, "NH-"+op, t, True) + cost(a, "HN-"+op, t, True) - cost(a, "HH-"+op, t, True)
                stage_contrasts[op] = additive - measured
            estimates["joint"][cell] += measured
            estimates["no_reuse"][cell] += cost(a, cell, t, False)
            estimates["additive"][cell] += additive
        interactions.append(stage_contrasts)
    result = {k: sorted(v, key=v.get) for k, v in estimates.items()}
    random_order = list(candidates)
    random.Random(seed).shuffle(random_order)
    result["random"] = random_order
    outside = [i + 1 for i, s in enumerate(steps(groups)) if s.past > max(a["past"] for a in anchors)]
    return dict(order=result, candidate_family=family, predicted_layer_microseconds=estimates,
                predicted_interaction_us_per_stage=interactions,
                target_steps_beyond_calibrated_prefix=outside,
                limitations="Four row-geometry anchors cannot identify abrupt backend or shape regimes. Negative predictions in the additive ablation are algebraic contrasts, not measured latencies.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("probes", type=Path)
    ap.add_argument("--family", choices=FAMILIES, default="native")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--out", type=Path, required=True)
    opt = ap.parse_args(argv)
    data = json.loads(opt.probes.read_text())
    target = load_groups(data["resolution"], opt.steps)
    result = rank(data, target, opt.seed, opt.family)
    result.update(source_steps=data["source_steps"], target_steps=opt.steps,
                  seed=opt.seed, resolution=data["resolution"], output_batch=data["output_batch"],
                  diagnostic_wall_s=data["diagnostic_wall_s"], gpu=data["gpu"])
    opt.out.write_text(json.dumps(result, indent=2))
