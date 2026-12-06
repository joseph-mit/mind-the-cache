"""Independent correctness and adapter diagnostics; never inputs to target selection."""

import argparse
from dataclasses import replace
from pathlib import Path
import random
import statistics
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.cpu.experiment import prepared_probe, time_call
from mind_the_cache.benchmarks.replay import Config, Replay, make_model
from mind_the_cache.records import digest, read, write
from mind_the_cache.benchmarks.cpu.timing import REDUCTIONS, STATIC, identity, trace_sequence
from mind_the_cache.cache.schedule import matched_schedules
from mind_the_cache.cache.schedule import load_groups, steps




def request_parity(folder):
    """Keep one installation across independent A/B/A orders, tokens and batch rows."""
    cases = [
        (256, load_groups(256, 20), 4.8),
        (256, load_groups(256, 32), 4.8),
        (64, [3, 1, 4, 8], 1.0),
    ]
    records = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for resolution, groups, cfg in cases:
            # Version counters for the lookup are created outside inference mode.
            with torch.inference_mode(False):
                config = replace(Config(), resolution=resolution, cfg=cfg)
                model = make_model(config)
            replays = [Replay(model, config, groups, request_id=i) for i in (0, 1, 0)]
            reference, baseline = trace_sequence(replays, dict(cell="released"))
            specifications = {
                **STATIC,
                **REDUCTIONS,
                "combined": dict(
                    cell="HH-masked", first_mode="shared_attention", last_queries=True
                ),
            }
            specifications.update(
                {
                    "mixed_"
                    + layout: dict(
                        cell=layout + layout + "-masked",
                        reader_plan=["masked"] * (len(groups) // 2)
                        + ["two"] * (len(groups) - len(groups) // 2),
                    )
                    for layout in "HN"
                }
            )
            gates = {"reference": baseline}
            for name, specification in specifications.items():
                _, gates[name] = trace_sequence(replays, specification, reference)
            records.append(
                dict(
                    identity=identity(model, config),
                    groups=groups,
                    request_ids=[0, 1, 0],
                    order_hashes=[digest(r.orders.tolist()) for r in replays],
                    input_hashes=[
                        digest(dict(orders=r.orders.tolist(), tokens=r.tokens.tolist()))
                        for r in replays
                    ],
                    independently_permuted_batch_rows=all(
                        not torch.equal(r.orders[0], r.orders[1]) for r in replays
                    ),
                    gates=gates,
                )
            )
            del reference, replays, model
    write(folder / "request_parity.json", dict(complete=True, cases=records), exclusive=True)


def conversions(folder, config, protocol):
    """Measure only committed K/V conversion; full replay already includes these copies."""
    out = folder / "conversion_probes.json"
    if out.exists():
        raise ValueError("Preserve existing conversion evidence")
    start = time.perf_counter()
    jobs = [
        (name, index, step, cell)
        for name, groups in matched_schedules().items()
        for index, step in enumerate(steps(groups))
        for cell in ("HN-masked", "NH-masked")
    ]
    rng = random.Random(protocol["seed"])
    rows = []
    functions = {}
    setup = []
    torch.set_num_threads(config.threads)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for name, index, step, cell in jobs:
            tick = time.perf_counter()
            append, adapt = prepared_probe(config, step, cell, 257)
            append(0)
            adapt()
            functions[name, index, cell] = adapt
            setup.append(
                dict(scenario=name, step=index + 1, cell=cell, wall_s=time.perf_counter() - tick)
            )
        for block in range(protocol["probe_blocks"]):
            rng.shuffle(jobs)
            for order, (name, index, step, cell) in enumerate(jobs):
                tick = time.perf_counter()
                value = time_call(functions[name, index, cell], protocol["probe_repetitions"])
                rows.append(
                    dict(
                        block=block,
                        order=order,
                        scenario=name,
                        step=index + 1,
                        cell=cell,
                        past=step.past,
                        committed_rows=step.added,
                        us=value,
                        wall_s=time.perf_counter() - tick,
                    )
                )
            write(out, dict(complete=False, rows=rows, setup=setup))
    totals = {}
    for name in matched_schedules():
        totals[name] = {}
        for cell in ("HN-masked", "NH-masked"):
            blocks = [
                sum(
                    r["us"]
                    for r in rows
                    if r["scenario"] == name and r["cell"] == cell and r["block"] == b
                )
                for b in range(protocol["probe_blocks"])
            ]
            totals[name][cell] = dict(
                per_layer_block_us=blocks, median_per_layer_us=statistics.median(blocks)
            )
    write(
        out,
        dict(
            complete=True,
            rows=rows,
            setup=setup,
            totals=totals,
            total_wall_s=time.perf_counter() - start,
            scope="Adapter-only committed K/V copy; identical for both readers; does not add to full-replay time",
            retained_prepared_cache_pairs=len(functions),
            prepared_cache_bytes=len(functions)
            * 4
            * config.output_batch
            * (1 + (config.cfg != 1))
            * 257
            * config.width
            * 4,
        ),
    )


def reduction_accounting(folder, config):
    records = {}
    for count in (20, 32):
        rows = []
        batch = config.output_batch
        for i, step in enumerate(steps(load_groups(256, count))):
            n = step.added + step.queries
            shared = n - int(i == 0)
            rows.append(
                dict(
                    step=i + 1,
                    context_rows=step.added,
                    query_rows=step.queries,
                    ordinary_projected_rows=2 * batch * n,
                    sharing_projected_rows=batch * shared + (2 * batch if i == 0 else 0),
                    projected_rows_avoided=batch * shared,
                    duplicate_assembly_rows=2 * batch * shared,
                    duplicate_assembly_write_bytes=2 * batch * shared * 3 * config.width * 4,
                    first_step_second_assembly_write_bytes=(
                        2 * batch * n * 3 * config.width * 4 if i == 0 else 0
                    ),
                    shared_score_tensor_bytes=batch * config.heads * shared * (step.end - 1) * 4,
                    last_output_projection_mlp_rows_avoided=2 * batch * step.added,
                )
            )
        records[str(count)] = dict(
            per_step=rows,
            max_shared_score_tensor_bytes=max(r["shared_score_tensor_bytes"] for r in rows),
        )
    write(
        folder / "reduction_accounting.json",
        dict(
            config=config.__dict__,
            schedules=records,
            scope="Logical projection and tensor-write counts; assembly includes both materialized branches. Softmax has additional temporary tensors. K/V remain duplicated.",
        ),
        exclusive=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = read(args.evidence / "protocol.json")
    config = Config(**protocol["config"])
    request_parity(args.evidence)
    conversions(args.evidence, config, protocol)
    reduction_accounting(args.evidence, config)
