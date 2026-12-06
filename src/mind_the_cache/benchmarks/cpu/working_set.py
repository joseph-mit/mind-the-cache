"""Bounded CPU working-set probes and separate affected-block instrumentation."""

from contextlib import ExitStack
import random
import statistics
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.replay import Replay, compare, make_model
from mind_the_cache.cache.harness import override
from mind_the_cache.records import write
from mind_the_cache.benchmarks.cpu.timing import installed
from mind_the_cache.cache.layouts import Cache
from mind_the_cache.cache.schedule import load_groups, steps


def instrument(config, out):
    model = make_model(config)
    r = Replay(model, config, load_groups(256, 20))
    rows = []
    indices = sorted({0, config.layers - 1})
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), installed(r, dict(cell="HH-masked")):
        r.run()
        for repeat in range(5):
            tick = time.perf_counter_ns()
            r.run()
            plain = (time.perf_counter_ns() - tick) / 1e6
            elapsed = {i: 0 for i in indices}
            with ExitStack() as stack:
                for i in indices:

                    def timed(original, index):
                        def call(*args, **kwargs):
                            begin = time.perf_counter_ns()
                            result = original(*args, **kwargs)
                            elapsed[index] += time.perf_counter_ns() - begin
                            return result

                        return call

                    override(
                        stack,
                        model.blocks[i],
                        "forward_inference",
                        timed(model.blocks[i].forward_inference, i),
                    )
                tick = time.perf_counter_ns()
                r.run()
                total = (time.perf_counter_ns() - tick) / 1e6
            p = sum(elapsed.values()) / (total * 1e6)
            rows.append(
                dict(
                    repeat=repeat,
                    plain_ms=plain,
                    instrumented_ms=total,
                    block_ms={str(i): v / 1e6 for i, v in elapsed.items()},
                    fraction=p,
                    ideal_full_removal_speedup=1 / (1 - p),
                )
            )
    result = dict(
        scope="separate instrumented ordinary fixed-token replay; full affected blocks, not only removed operations",
        layers=config.layers,
        steps=20,
        rows=rows,
        median_fraction=statistics.median(r["fraction"] for r in rows),
        median_instrumentation_delta_ms=statistics.median(
            r["instrumented_ms"] - r["plain_ms"] for r in rows
        ),
    )
    write(out, result)
    return result


def working_set(config, protocol, out):
    torch.set_num_threads(config.threads)
    step = steps(load_groups(256, 20))[6]
    capacity = 257
    batch = config.output_batch * (1 + (config.cfg != 1))
    limit = 128 * 1024**2
    jobs = [
        (heads, dim, past, layout, pool)
        for heads, dim in ((4, 16), (16, 64))
        for past in (0, capacity - step.added - step.queries)
        for layout in "HN"
        for pool in (1, 4)
    ]
    rng = random.Random(protocol["seed"])
    rows = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for block in range(5):
            rng.shuffle(jobs)
            for position, (heads, dim, past, layout, pool_size) in enumerate(jobs):
                start = time.perf_counter()
                n = step.added + step.queries
                end = past + n
                cache_bytes = pool_size * 2 * batch * heads * capacity * dim * 4
                canonical_bytes = 2 * batch * heads * capacity * dim * 4
                q_bytes = batch * heads * n * dim * 4
                explicit_bytes = cache_bytes + canonical_bytes + 2 * q_bytes + n * end * 4
                assert explicit_bytes < limit
                generator = torch.Generator().manual_seed(config.seed)
                q = torch.randn((batch, heads, n, dim), generator=generator)
                k = torch.randn((batch, heads, capacity, dim), generator=generator)
                v = torch.randn((batch, heads, capacity, dim), generator=generator)
                mask = torch.zeros(n, end)
                mask[: step.added, past + step.added :] = -torch.inf
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q, k[:, :, :end], v[:, :, :end], mask
                )
                caches = []
                for _ in range(pool_size):
                    cache = Cache(torch.empty, batch, heads, capacity, dim, layout, layout)
                    cache.read[0].copy_(k)
                    cache.read[1].copy_(v)
                    caches.append(cache)
                del k, v
                index = 0

                def run():
                    nonlocal index
                    cache = caches[index]
                    index = (index + 1) % pool_size
                    return torch.nn.functional.scaled_dot_product_attention(
                        q, cache.read[0][:, :, :end], cache.read[1][:, :, :end], mask
                    )

                error = 0.0
                for _ in range(pool_size):
                    error = max(error, compare(run(), expected, "working set"))
                setup = time.perf_counter() - start
                samples = []
                for _ in range(3):
                    tick = time.perf_counter_ns()
                    for _ in range(16):
                        run()
                    samples.append((time.perf_counter_ns() - tick) / 16000)
                rows.append(
                    dict(
                        block=block,
                        order=position,
                        heads=heads,
                        dim=dim,
                        past=past,
                        added=step.added,
                        queries=step.queries,
                        layout=layout,
                        pool_size=pool_size,
                        cache_bytes=cache_bytes,
                        explicit_preparation_tensor_bytes=explicit_bytes,
                        setup_s=setup,
                        samples_us=samples,
                        median_us=statistics.median(samples),
                        max_parity_error=error,
                        resource_s=time.perf_counter() - start,
                    )
                )
                caches = cache = q = expected = mask = None  # release this shape before the next
                write(out, dict(complete=False, rows=rows))
    result = dict(
        complete=True,
        scope="one-layer masked FP32 math SDPA read; no projection or cache write in timed calls",
        output_batch=config.output_batch,
        internal_batch=batch,
        capacity=capacity,
        blocks=5,
        repetitions=16,
        raw_batches=3,
        memory_limit_bytes=limit,
        memory_scope="Limit covers explicit prepared tensors, not Python, PyTorch allocator or SDPA workspaces",
        rotation="round-robin independently allocated caches with identical values; no physical miss counters",
        rows=rows,
    )
    write(out, result)
    return result
