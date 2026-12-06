"""Summarize model replay times and the cost of selecting a cache implementation."""
import argparse
from pathlib import Path
import statistics

from mind_the_cache.cache.accounting import account
from mind_the_cache.benchmarks.probe import contrasts
from mind_the_cache.records import file_digest, read, write
from mind_the_cache.cache.layouts import CELLS, NATIVE
from mind_the_cache.cache.schedule import load_groups
from mind_the_cache.search.transfer import candidate_cost, paired_difference


def summarize(source, target, probes, ranking, score, replay):
    table = []
    for cell in source["candidates"]:
        table.append(dict(cell=cell, source20_ms=source["median_full_ms"].get(cell),
                          target32_ms=target["median_full_ms"].get(cell),
                          target32_mad_ms=target["dispersion"].get(cell, {}).get("mad_block_ms")))
    contrasts_by_schedule = {}
    for label, data in (("source20", source), ("target32", target)):
        raw = {(r["cell"], r["block"]): r["full_wall_ms"] for r in data["timings"]}
        contrasts_by_schedule[label] = {}
        for kind in ("masked", "two"):
            block_rows = [contrasts({layout: 1000 * raw[layout + "-" + kind, i]
                                     for layout in ("HH", "NH", "HN", "NN")})
                          for i in range(data["specification"]["blocks"])]
            contrasts_by_schedule[label][kind] = dict(
                contrast_of_medians=contrasts({layout: 1000 * data["median_full_ms"][layout + "-" + kind]
                                               for layout in ("HH", "NH", "HN", "NN")}),
                raw_paired_block_contrasts_us=block_rows,
                median_paired_interaction_us=statistics.median(r["interaction_us"] for r in block_rows),
                median_paired_native_saving_us=statistics.median(r["native_saving_us"] for r in block_rows))
    fits = [(a["step"], c, shape, data[shape]) for a in probes["anchors"] for c, data in a["cells"].items()
            for shape in (("full", "short") if a["past"] else ("full",))]
    cfg = source["identity"]["config"]
    dimensions = dict(output_batch=cfg["output_batch"], branches=2, heads=cfg["heads"],
                      dim=cfg["width"] // cfg["heads"], layers=cfg["layers"], element_bytes=4)
    cpu_memory = account(load_groups(256, 32), **dimensions)
    setup = [r["setup_s"] for r in target["timings"] if r["cell"] == "HH-masked-table"]
    gates = [v for c in replay["cases"] for request in c["requests"] for v in request["candidates"].values()]
    candidate_gates = [v for c in replay["cases"] for request in c["requests"]
                       for name, v in request["candidates"].items() if name != "released"]
    return dict(latency_table=table, replay_contrasts=contrasts_by_schedule,
                parity_maxima=dict(logits=max(g["max_logit_abs"] for g in gates),
                                   cache=max(g["max_cache_abs"] for g in gates),
                                   dense_logits=max(r["dense_logit_max_abs"] for c in replay["cases"] for r in c["requests"])),
                parity_work=dict(model_cases=len(replay["cases"]), distinct_requests=sum(len(c["requests"]) for c in replay["cases"]),
                                 implementations=len(replay["cases"][0]["requests"][0]["candidates"]),
                                 total_step_executions=sum(g["steps"] * g["requests"] for g in gates),
                                 total_cache_tensor_observations=sum(g["cache_tensors_per_request"] * g["requests"] for g in gates),
                                 total_cache_tensor_comparisons=sum(g["cache_tensors_per_request"] * g["requests"] for g in candidate_gates)),
                target_native_trial_cost_s={c: candidate_cost(target, c) for c in NATIVE},
                target_all_native_cost_s=target["setup_wall_s"] + sum(candidate_cost(target, c) for c in NATIVE),
                target_direct_all_with_released_cost_s=target["setup_wall_s"] + sum(candidate_cost(target, c) for c in (*NATIVE, "released")),
                source_total_wall_s=source["total_wall_s"], probes_total_wall_s=probes["diagnostic_wall_s"],
                target_total_wall_s=target["total_wall_s"], cold_calibration_s=ranking["cold_calibration_s"],
                selection=score["selection"], fastest_native_ms=score["fastest_native_ms"],
                regret_percent=100 * score["selection"]["joint"]["regret_ms"] / score["fastest_native_ms"],
                lookup=dict(table_bytes=256 * 3 * cfg["width"] * 4,
                            nominal_lpd_l_bf16_bytes=256 * 3 * 1024 * 2,
                            installation_setup_s=setup, median_installation_setup_s=statistics.median(setup),
                            setup_scope="table projection plus method installation, outside warmed replay timing",
                            target_paired_difference=paired_difference(target, "HH-masked-table", "HH-masked")),
                probe_diagnostics=dict(fits=len(fits),
                    nonlinear=[dict(step=s, cell=c, shape=k) for s, c, k, d in fits if d["nonlinear"]],
                    negative_write_intercepts=[dict(step=s, cell=c, shape=k, write_us=d["write_us"])
                                               for s, c, k, d in fits if d["write_us"] < 0],
                    max_residual_us=max(d["max_residual_us"] for s, c, k, d in fits),
                    interpretation="A negative fitted write intercept is not a physical write time. Treat extrapolated or noisy crossings as descriptive; ranking uses the measured r=0 write, not this intercept."),
                cpu_cache_capacity_bytes={c: cpu_memory["stages"][0]["cells"][c]["allocated_kv_bytes"] for c in CELLS})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "probes", "ranking", "score", "replay", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    names = ("source", "target", "probes", "ranking", "score", "replay")
    result = summarize(*(read(getattr(args, n)) for n in names))
    result["inputs_sha256"] = {n: file_digest(getattr(args, n)) for n in names}
    write(args.out, result, exclusive=True)
