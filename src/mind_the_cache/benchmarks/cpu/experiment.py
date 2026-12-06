"""Separate source/target commands for a predeclared fixed-token CPU timing study."""
import argparse
from dataclasses import asdict
import importlib.metadata
from pathlib import Path
import platform
import random
import statistics
import time
import traceback

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.replay import ATOL, RTOL, Config, PACKAGE, Replay, check_candidate, make_model, weight_digest
from mind_the_cache.cache.harness import TABLE_CELL, install
from mind_the_cache.benchmarks.probe import break_even, contrasts, fit_line
from mind_the_cache.records import digest, file_digest, read, write
from mind_the_cache.cache.layouts import Cache, CELLS, read_attention, unpack
from mind_the_cache.cache.schedule import Step, load_groups, steps

NAMES = ("released", *CELLS, TABLE_CELL)


def protocol():
    return dict(schema="lpd.cpu.protocol.v1", config=asdict(Config()), source_steps=20, target_steps=32,
                backend="SDPBackend.MATH", dtype="float32", timer="time.perf_counter_ns",
                blocks=9, repetitions=3, warmups_per_trial=1, initial_warmups=2,
                probe_blocks=5, probe_repetitions=16, read_counts=[0, 1, 2, 4, 8],
                anchor_steps=[1, 7, 14, 20], atol=ATOL, rtol=RTOL,
                tie_rule=dict(relative=0.03, absolute_ms=0.10, paired_significance=0.05,
                              description="Resolution ties: within max(3% of fastest median, 0.10 ms). A resolved advantage also needs a two-sided exact paired sign-test p<=0.05 over block medians."),
                scope="complete fixed-token CPU replay: embedding, cache allocation/reset, blocks, head and CFG; excludes sampling, VQ decoding, I/O, model load and reusable geometry preparation",
                candidates=list(NAMES), random_seed=41)


def identity(config, model, specification):
    source_paths = ["model/lpd.py", "model/block.py", "attention/registry.py", "model/mask.py",
                    "cache/group_sizes_lookup.json", "benchmarks/replay.py", "benchmarks/cpu/experiment.py",
                    "cache/harness.py", "cache/reductions.py", "cache/schedule.py", "cache/layouts.py",
                    "benchmarks/probe.py"]
    return dict(config=asdict(config), weights_sha256=weight_digest(model),
                backend=specification["backend"], dtype="float32", device="cpu",
                platform=platform.platform(), processor=platform.processor(),
                python=platform.python_version(),
                torch_threads=dict(intra_op=torch.get_num_threads(), inter_op=torch.get_num_interop_threads()),
                versions={n: importlib.metadata.version(n) for n in ("torch", "torchvision", "timm", "numpy")},
                implementation_sha256=digest({p: file_digest(PACKAGE / p) for p in source_paths}),
                protocol_sha256=digest(specification), model_parameters=sum(p.numel() for p in model.parameters()))


def time_call(function, repetitions):
    start = time.perf_counter_ns()
    for _ in range(repetitions):
        function()
    return (time.perf_counter_ns() - start) / (1000 * repetitions)


def prepared_probe(config, step, cell, capacity):
    writer, reader, kind = unpack(cell)
    batch = config.output_batch * (1 + (config.cfg != 1.0))
    dim = config.width // config.heads
    generator = torch.Generator().manual_seed(config.seed + step.added * 101 + step.queries)
    cache = Cache(torch.empty, batch, config.heads, capacity, dim, writer, reader)
    for value in cache.read:
        value.copy_(torch.randn(value.shape, generator=generator))
    source = torch.randn((batch, step.added + step.queries, 3, config.heads, dim), generator=generator)
    q, k, v = source.permute(2, 0, 3, 1, 4).unbind(0)
    mask = torch.zeros((step.added + step.queries, step.end))
    mask[:step.added, step.live:] = -torch.inf
    def run(count):
        cache.append(step, k, v)
        keys, values = cache.visible(step)
        for _ in range(count):
            read_attention(torch.nn.functional.scaled_dot_product_attention, torch.cat,
                           kind, q, keys, values, step, mask)
    return run, lambda: cache.adapt(step)


def measure_probes(config, specification, run_identity, out):
    groups = load_groups(config.resolution, specification["source_steps"])
    plan = steps(groups)
    result = dict(schema="lpd.cpu.probes.v1", identity=run_identity, complete=False, anchors=[],
                  source_steps=len(groups), resolution=config.resolution, output_batch=config.output_batch,
                  seed=config.seed, scope="one layer, projected FP32 QKV, fixed shapes; logical old prefix restored by deterministic preparation",
                  specification=specification)
    begin = time.perf_counter()
    rng = random.Random(config.seed)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for number in specification["anchor_steps"]:
            step = plan[number - 1]
            anchor = dict(step=number, past=step.past, added=step.added, queries=step.queries, cells={})
            shapes = {"full": step, "short": Step(step.past // 2, step.added, step.queries)}
            if step.past == 0:
                shapes.pop("short")
            functions, costs = {}, {}
            for cell in CELLS:
                for shape, geometry in shapes.items():
                    start = time.perf_counter()
                    functions[cell, shape] = prepared_probe(config, geometry, cell, 1 + sum(groups))
                    costs[cell, shape] = time.perf_counter() - start
            counts = specification["read_counts"]
            jobs = [(cell, shape, count) for cell, shape in functions for count in counts]
            raw = {key: [] for key in jobs}
            adapter = {key: [] for key in functions}
            for cell, shape, count in jobs:
                start = time.perf_counter()
                functions[cell, shape][0](count)
                costs[cell, shape] += time.perf_counter() - start
            for block in range(specification["probe_blocks"]):
                rng.shuffle(jobs)
                for cell, shape, count in jobs:
                    function = functions[cell, shape][0]
                    start = time.perf_counter()
                    raw[cell, shape, count].append(time_call(lambda: function(count), specification["probe_repetitions"]))
                    costs[cell, shape] += time.perf_counter() - start
                for (cell, shape), (_, adapt) in functions.items():
                    if cell[0] != cell[1]:
                        start = time.perf_counter()
                        adapter[cell, shape].append(time_call(adapt, specification["probe_repetitions"]))
                        costs[cell, shape] += time.perf_counter() - start
            for cell in CELLS:
                record = dict(short_past=step.past // 2)
                for shape in shapes:
                    start = time.perf_counter()
                    observations = {str(count): raw[cell, shape, count] for count in counts}
                    estimate = fit_line(counts, [statistics.median(observations[str(r)]) for r in counts])
                    estimate.update(observations_us=observations,
                                    write_only_us=statistics.median(observations["0"]),
                                    one_write_one_read_us=statistics.median(observations["1"]),
                                    adapter_observations_us=adapter[cell, shape],
                                    adapter_only_us=statistics.median(adapter[cell, shape]) if adapter[cell, shape] else 0.0)
                    costs[cell, shape] += time.perf_counter() - start
                    estimate["evidence_wall_s"] = costs[cell, shape]
                    record[shape] = estimate
                if "short" not in record:
                    record["short"] = record["full"]
                anchor["cells"][cell] = record
            anchor["contrasts"] = {kind: contrasts({layout: anchor["cells"][layout + "-" + kind]["full"]["one_write_one_read_us"]
                                                     for layout in ("HH", "NH", "HN", "NN")}) for kind in ("masked", "two")}
            anchor["break_even"] = {kind: break_even(anchor["cells"]["HH-" + kind]["full"],
                                                     anchor["cells"]["NN-" + kind]["full"]) for kind in ("masked", "two")}
            result["anchors"].append(anchor)
            write(out, result)
    result.update(complete=True, diagnostic_wall_s=time.perf_counter() - begin)
    attributed = sum(a["cells"][c][s]["evidence_wall_s"] for a in result["anchors"]
                     for c in CELLS for s in (("full", "short") if a["past"] else ("full",)))
    result["shared_overhead_wall_s"] = max(0.0, result["diagnostic_wall_s"] - attributed)
    write(out, result)
    return result


def measure_replay(config, specification, count, out, expected_identity=None, ranking_digest=None):
    begin = time.perf_counter()
    model = make_model(config)
    run_identity = identity(config, model, specification)
    if expected_identity is not None and expected_identity != run_identity:
        raise ValueError("Held-out target identity differs from the frozen source model/software/protocol")
    replay = Replay(model, config, load_groups(config.resolution, count))
    result = dict(schema="lpd.cpu.timings.v1", identity=run_identity, specification=specification,
                  steps=count, complete=False, candidates=list(NAMES), parity={}, timings=[], failures={},
                  failed_trial_wall_s={}, parity_wall_s={}, setup_wall_s=time.perf_counter() - begin,
                  ranking_sha256=ranking_digest,
                  input_sha256=digest(dict(orders=replay.orders.tolist(), tokens=replay.tokens.tolist(), labels=replay.labels.tolist())))
    rng = random.Random(config.seed)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        reference = None
        for cell in NAMES:
            start = time.perf_counter()
            try:
                data, gate = check_candidate(replay, cell, reference)
                if cell == "released":
                    reference = data
                result["parity"][cell] = gate
            except (AssertionError, ValueError, RuntimeError) as exc:
                result["parity"][cell] = dict(passed=False, error=str(exc), traceback=traceback.format_exc())
                if cell == "released":
                    write(out, result)
                    raise
            result["parity_wall_s"][cell] = time.perf_counter() - start
            write(out, result)
        del reference, data
        eligible = [c for c in NAMES if result["parity"][c]["passed"]]
        result["initial_warmup_wall_s"] = {}
        for cell in eligible:
            start = time.perf_counter()
            with install(torch, model, replay.plan, replay.masks, cell, orders=replay.orders):
                for _ in range(specification["initial_warmups"]):
                    replay.run()
            result["initial_warmup_wall_s"][cell] = time.perf_counter() - start
        for block in range(specification["blocks"]):
            order = eligible.copy()
            rng.shuffle(order)
            for position, cell in enumerate(order):
                if cell in result["failures"]:
                    continue
                trial_start = time.perf_counter()
                try:
                    setup = time.perf_counter()
                    with install(torch, model, replay.plan, replay.masks, cell, orders=replay.orders):
                        setup_s = time.perf_counter() - setup
                        for _ in range(specification["warmups_per_trial"]):
                            replay.run()
                        raw_ms = [time_call(replay.run, 1) / 1000 for _ in range(specification["repetitions"])]
                    result["timings"].append(dict(cell=cell, block=block, order=position,
                                                  observations_ms=raw_ms, full_wall_ms=statistics.median(raw_ms),
                                                  trial_wall_s=time.perf_counter() - trial_start, setup_s=setup_s))
                except (AssertionError, ValueError, RuntimeError) as exc:
                    result["failures"][cell] = dict(error=str(exc), traceback=traceback.format_exc())
                    result["failed_trial_wall_s"][cell] = time.perf_counter() - trial_start
                write(out, result)
    result["median_full_ms"] = {}
    result["dispersion"] = {}
    for cell in eligible:
        rows = [r["full_wall_ms"] for r in result["timings"] if r["cell"] == cell]
        if len(rows) == specification["blocks"] and cell not in result["failures"]:
            median = statistics.median(rows)
            result["median_full_ms"][cell] = median
            result["dispersion"][cell] = dict(min_block_ms=min(rows), max_block_ms=max(rows),
                                              mad_block_ms=statistics.median(abs(r - median) for r in rows))
    result.update(complete=True, total_wall_s=time.perf_counter() - begin)
    write(out, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("protocol")
    create.add_argument("--out", type=Path, required=True)
    for name in ("source", "target"):
        command = sub.add_parser(name)
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--probes" if name == "source" else "--ranking", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "protocol":
        write(args.out, protocol(), exclusive=True)
        return
    if args.out.exists() or (args.command == "source" and args.probes.exists()):
        parser.error("Use a new output path to preserve prior evidence")
    specification = read(args.protocol)
    config = Config(**specification["config"])
    if args.command == "source":
        result = measure_replay(config, specification, specification["source_steps"], args.out)
        measure_probes(config, specification, result["identity"], args.probes)
    else:
        ranking = read(args.ranking)
        if ranking.get("schema") != "lpd.cpu.ranking.v1":
            parser.error("Need a frozen source-only CPU ranking")
        result = measure_replay(config, specification, specification["target_steps"], args.out,
                                ranking["identity"], file_digest(args.ranking))
    print(result["median_full_ms"])
