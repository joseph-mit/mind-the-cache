"""Four-anchor constructed counterexamples; no values in this file are hardware timings."""
import argparse
import itertools
from pathlib import Path
import random

from mind_the_cache.benchmarks.probe import break_even, contrasts, fit_line
from mind_the_cache.search.rank import rank
from mind_the_cache.records import write
from mind_the_cache.cache.layouts import CELLS, NATIVE
from mind_the_cache.cache.schedule import Step, load_groups, steps


def components(case, cell, step, target=False):
    writer, reader, kind = cell[0], cell[1], cell[3:]
    adapter = 3.0 if writer != reader else 0.0
    method = 0.0 if kind == "masked" else 2.0
    if case in ("adapter_only", "ties"):
        return 2.0 + (adapter if case == "adapter_only" else 0.0), 8.0
    if case in ("stable", "noise"):
        return 2.0 + adapter, 3.0 + method + (1.0 if reader == "H" else 0.0) + .02 * step.past
    if case == "reuse_change":
        return 1.0 + adapter + (.35 * step.added if writer == "N" else 0.0), 1.0 + method + (.09 if reader == "H" else .04) * step.past
    if case == "abrupt_regime":
        penalty = 8.0 if reader == "N" and step.queries <= 12 else 0.0
        return 1.0 + adapter, 2.0 + method + (.04 if reader == "H" else .01) * step.past + penalty
    if case == "heldout_reversal":
        # An unobserved target-only regime cannot be inferred from source evidence.
        return 2.0 + adapter, 3.0 + method + (6.0 if reader == ("N" if target else "H") else 0.0)
    raise ValueError(case)


def fixture(case):
    anchors = []
    source = steps(load_groups(256, 20))
    rng = random.Random(41)
    for i in (0, 6, 13, 19):
        step = source[i]
        short = Step(step.past // 2, step.added, step.queries)
        anchor = dict(step=i + 1, past=step.past, added=step.added, queries=step.queries, cells={})
        for cell in CELLS:
            w, r = components(case, cell, step)
            _, shortened = components(case, cell, short)
            if case == "noise":
                r += rng.uniform(-1.0, 1.0)
                shortened += rng.uniform(-1.0, 1.0)
            anchor["cells"][cell] = dict(full=dict(write_only_us=w, read_us=r),
                                          short=dict(read_us=shortened), short_past=short.past)
        anchors.append(anchor)
    return dict(complete=True, anchors=anchors)


def run():
    result = dict(evidence_type="constructed costs in microseconds; not measurements", cases={})
    source = load_groups(256, 20)
    target = load_groups(256, 32)
    for case in ("stable", "reuse_change", "adapter_only", "ties", "noise", "abrupt_regime", "heldout_reversal"):
        probes = fixture(case)
        source_rank = rank(probes, source)
        frozen = rank(probes, target)
        source_truth = {c: sum(sum(components(case, c, s)) for s in steps(source)) for c in NATIVE}
        # This oracle is evaluated only after the source-only ranking above.
        target_truth = {c: sum(sum(components(case, c, s, True)) for s in steps(target)) for c in NATIVE}
        best = min(target_truth.values())
        measured_winner = min(source_truth, key=source_truth.get)
        policies = {**frozen["order"], "measured_source": sorted(NATIVE, key=source_truth.get),
                    "direct_all": sorted(NATIVE, key=target_truth.get)}
        result["cases"][case] = dict(anchors=[1, 7, 14, 20], probes=probes,
             source_truth_us=source_truth, target_truth_us=target_truth,
             source_predicted_winner=source_rank["order"]["joint"][0], measured_source_winner=measured_winner,
             frozen_ranking=frozen, selection={p: dict(first=order[0], regret_us=target_truth[order[0]] - best)
                                                for p, order in policies.items()},
             all_24_random_first_regrets_us=[target_truth[order[0]] - best for order in itertools.permutations(NATIVE)])
    result["outside_prefix"] = rank(fixture("stable"), [1] * 300)
    base = fit_line([0, 1, 2, 4, 8], [2, 5, 8, 14, 26])
    result["fixed_shape_controls"] = {}
    for name, times in (("only_reads_improve", [2, 4, 6, 10, 18]),
                        ("slower_write_pays_after_two", [4, 6, 8, 12, 20]),
                        ("no_crossing", [4, 8, 12, 20, 36])):
        alternative = fit_line([0, 1, 2, 4, 8], times)
        result["fixed_shape_controls"][name] = dict(raw_us=times, baseline=base, alternative=alternative,
                                                     break_even=break_even(base, alternative))
    result["adapter_contrast"] = contrasts(dict(HH=10, NH=13, HN=13, NN=10))
    assert result["cases"]["heldout_reversal"]["selection"]["joint"]["regret_us"] > 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    write(args.out, result)
    print({k: v["selection"]["joint"] for k, v in result["cases"].items()})


if __name__ == "__main__":
    main()
