"""Keep the sampling timer, full requests and fixed-schedule checks separate."""

from itertools import product
from statistics import median

import numpy as np
import pytest

from mind_the_cache.results import comparisons, studies
from mind_the_cache.results.integrity import IntegrityError


def test_layout_interval_matches_direct_enumeration():
    rounds = [5, -2, 7, 1, 2]
    medians = [median(sample) for sample in product(rounds, repeat=len(rounds))]
    assert comparisons.median_interval(rounds) == pytest.approx(np.percentile(medians, [2.5, 97.5]))
    costs = comparisons.layout_cost()
    assert [round(c["penalty_ms"], 2) for c in costs.values()] == [7.03, 11.62]
    assert [c["wins"] for c in costs.values()] == [6, 7]
    for c in costs.values():
        assert c["interval"][0] > 0
        assert c["order_interval"][0] < 0 < c["order_interval"][1]


def test_sampling_speedups_are_within_batch():
    study = studies.document("variants")
    results = comparisons.sampling_times(study)
    assert len(results) == 18
    assert [round(r["speedup"], 2) for r in results if r["method"] == "Program search"] == [1.61, 1.18]
    trial = study["latency"]["ranged_writes"]["64"]
    trial["speedup_mean"] = study["latency"]["baseline"]["1"]["mean_ms"] / trial["mean_ms"]
    with pytest.raises(IntegrityError, match="reference"):
        comparisons.sampling_times(study)


def test_writer_matrix_uses_one_reference_per_reader():
    rows = studies.table("writer_matrix")
    results = comparisons.writer_comparisons(rows)
    assert len(results) == 12
    assert all(r["range_ms"] < min(r["direct_query_ms"], r["indexed_ms"]) for r in results)
    with pytest.raises(IntegrityError, match="repeated"):
        comparisons.writer_comparisons(rows + rows[:1])


@pytest.mark.parametrize("column", ["tokens_cache", "features_released"])
def test_verification_checks_every_chunk(column):
    protocol = studies.document("step_pairs")["protocol"]
    hashes = studies.table("step_digests")
    assert comparisons.check_chunks(protocol, hashes) == 200000
    with pytest.raises(IntegrityError, match="Missing"):
        comparisons.check_chunks(protocol, hashes[:-1])
    hashes[-1][column] = "0" * 64
    with pytest.raises(IntegrityError, match="Mismatch"):
        comparisons.check_chunks(protocol, hashes)


def test_step_pairs_recompute_timing_intervals():
    stats = studies.document("step_pairs")
    times = studies.table("step_blocks")
    hashes = studies.table("step_digests")
    result = comparisons.step_evidence(stats, times[::-1], hashes)
    assert len(result["step_pairs"]) == 28
    changes = result["step_contrasts"]
    assert [round(r["delta_fid"], 4) for r in changes] == [-0.1993, 0.0121, -0.0157]
    assert changes[0]["delta_fid_ci"][1] < 0
    assert all(lo < 0 < hi for lo, hi in (r["delta_fid_ci"] for r in changes[1:]))
    stats["contrasts"][-1]["delta_ms_ci"][0] += 1
    with pytest.raises(IntegrityError, match="Timing contrast"):
        comparisons.step_evidence(stats, times, hashes)


def test_confirmation_cannot_reselect_the_schedule():
    study = studies.document("search512")
    result = comparisons.schedule_search(study)
    assert (result["correct"], result["pairs"], result["correct_different_steps"]) == (43, 45, 35)
    assert len(result["decisions"]) == 12
    strict = [r["selected"] for r in result["decisions"] if r["ratio"] == 0.9]
    assert strict == ["uniform40", None, None, "uniform40"]
    study["confirmation"][0]["fid"] = 0
    changed = comparisons.schedule_search(study)
    assert [r["selected"] for r in result["decisions"]] == [r["selected"] for r in changed["decisions"]]
    study["confirmation"][0]["ms_image"] = 800
    with pytest.raises(IntegrityError, match="frozen budget"):
        comparisons.schedule_search(study)
