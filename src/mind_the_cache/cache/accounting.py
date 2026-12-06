"""Linear-time schedule arithmetic and logical K/V payload accounting (not DRAM traffic)."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from mind_the_cache.cache.layouts import CELLS, unpack

from mind_the_cache.cache.schedule import load_groups, schedule_summary, steps


def account(groups, output_batch=1, branches=2, heads=16, dim=64, layers=24, element_bytes=2):
    dimensions = dict(output_batch=output_batch, guidance_branches=branches, heads=heads,
                      head_dim=dim, layers=layers, bytes_per_element=element_bytes)
    if any(type(n) is not int or n < 1 for n in dimensions.values()):
        raise ValueError("All byte-accounting dimensions must be positive integers")
    # Pair counts below are per head/layer/branch. Byte counts cover K and V, all
    # requested output images, guidance branches, heads and layers.
    pair_row_bytes = 2 * output_batch * branches * heads * dim * layers * element_bytes
    capacity = 1 + sum(groups)
    rows = []
    for i, step in enumerate(steps(groups)):
        context_pairs = step.added * step.live
        query_pairs = step.queries * step.end
        cells = {}
        for cell in CELLS:
            writer, reader, _ = unpack(cell)
            mismatch = writer != reader
            cells[cell] = dict(
                allocated_kv_bytes=capacity * pair_row_bytes * (1 + mismatch),
                reader_live_kv_bytes=step.end * pair_row_bytes,
                reader_permanent_kv_bytes=step.live * pair_row_bytes,
                retained_writer_permanent_bytes=step.live * pair_row_bytes if mismatch else 0,
                permanent_write_payload_bytes=step.added * pair_row_bytes,
                temporary_write_payload_bytes=step.queries * pair_row_bytes,
                conversion_payload_bytes=step.added * pair_row_bytes if mismatch else 0)
        rows.append(dict(step=i + 1, **asdict(step), live=step.live, end=step.end,
                         context_allowed_pairs=context_pairs, query_allowed_pairs=query_pairs,
                         allowed_pairs=context_pairs + query_pairs, cells=cells))
    summary = schedule_summary(groups)
    summary.update(allowed_pairs=sum(r["allowed_pairs"] for r in rows),
                   context_allowed_pairs=sum(r["context_allowed_pairs"] for r in rows),
                   query_allowed_pairs=sum(r["query_allowed_pairs"] for r in rows))
    totals = {cell: {field: sum(r["cells"][cell][field] for r in rows)
                     for field in ("permanent_write_payload_bytes", "temporary_write_payload_bytes",
                                   "conversion_payload_bytes")} for cell in CELLS}
    return dict(dimensions=dimensions, capacity_rows=capacity, kv_pair_bytes_per_row=pair_row_bytes,
                pair_units="per head, layer and guidance branch; one output image",
                byte_units="bytes (K/V pair over all stated dimensions); payload, not physical traffic",
                conversion_note="Payload counts one copied K/V pair; a logical read plus write is twice that payload.",
                summary=summary, totals=totals, stages=rows)


def verify_enumeration():
    cases = ([1], [3, 1, 4, 2], [1, 5, 2], [2, 2, 2])
    output = []
    for groups in cases:
        for step in steps(groups):
            allowed = sum(key < step.live or query >= step.added
                          for query in range(step.added + step.queries) for key in range(step.end))
            expected = step.added * step.live + step.queries * step.end
            if allowed != expected:
                raise AssertionError((groups, step, allowed, expected))
        output.append(dict(groups=groups, passed=True))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookup", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = dict(enumeration=verify_enumeration(), schedules={})
    for resolution, count in ((256, 20), (256, 32), (512, 48)):
        result["schedules"][f"{resolution}px_{count}steps"] = account(load_groups(resolution, count, args.lookup))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({key: value["summary"] for key, value in result["schedules"].items()})
