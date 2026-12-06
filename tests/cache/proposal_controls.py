"""Deterministic proposal-order fixtures with matched, explicitly constructed costs."""
import argparse
from pathlib import Path

from mind_the_cache.search.proposals import evaluate_proposals
from mind_the_cache.records import write


def run():
    choices = {
        "base": ("H", "H", [], 10.0, True),
        "writer": ("N", "H", ["cache_writer"], 13.0, True),
        "reader": ("H", "N", ["cache_reader"], 13.0, True),
        "paired": ("N", "N", ["cache_writer", "cache_reader"], 8.0, True),
        "unrelated_single": ("H", "H", ["host_log_format"], 10.0, True),
        "unrelated_pair": ("H", "H", ["host_log_format", "metadata_encoding"], 10.0, True),
        "incorrect": ("N", "N", ["skip_context_visibility"], 1.0, False),
    }
    proposals = {name: dict(id=name, description="Constructed edit-order fixture", writer=w, reader=r,
                           attention="masked", edits=edits, proposal_cost_s=.05, cost_kind="constructed")
                 for name, (w, r, edits, latency, passed) in choices.items()}
    orders = {
        "independent": ["base", "writer", "reader", "paired", "unrelated_single", "unrelated_pair", "incorrect"],
        "paired": ["base", "paired", "writer", "reader", "unrelated_single", "unrelated_pair", "incorrect"],
        "unrelated_group": ["base", "unrelated_pair", "unrelated_single", "writer", "reader", "paired", "incorrect"],
    }
    def evaluate(proposal, cell):
        *_, latency, passed = choices[proposal["id"]]
        return dict(passed=passed, observations_ms=[latency, latency, latency], resource_wall_s=.2)
    return dict(evidence_type="constructed deterministic replay; no code edits, model calls, or hardware timings",
                definition="Identical proposal pool, 0.05 s proposal cost and 0.20 s trial cost per item. Unrelated grouping has two metadata edits with no cache effect. Only the order changes.",
                proposals=list(proposals.values()), raw_latencies_ms={n: v[3] for n, v in choices.items()},
                budget_results={str(b): {name: evaluate_proposals([proposals[n] for n in order], evaluate, b)
                                         for name, order in orders.items()} for b in (.75, 1.25, 2.0)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, run())


if __name__ == "__main__":
    main()
