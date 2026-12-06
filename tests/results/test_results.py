"""The offline results: headline values, exact intervals and rejection of damaged data."""
import csv
import io
import json
import socket
import subprocess
import sys

import pytest

from mind_the_cache.results import analysis, data, integrity


@pytest.fixture(scope="module")
def result():
    return analysis.analyze()


def by_question(comparisons, words):
    return next(c for c in comparisons if words in c.question)


def test_cache_headline_values(result):
    full = by_question(result["cache"], "Complete image")
    ranges = by_question(result["cache"], "index lists")
    longer = by_question(result["cache"], "Longer schedule")
    assert (round(full.baseline_value, 2), round(full.candidate_value, 2)) == (242.49, 162.27)
    assert round(100 * full.reduction, 1) == 33.1
    assert round(ranges.baseline_value, 2) == 194.31 and round(100 * ranges.reduction, 1) == 16.5
    assert ranges.detail["blocks_won"] == "7/7"
    assert [round(100 * x, 1) for x in ranges.detail["interval_95"]] == [10.7, 21.4]
    assert (round(longer.baseline_value, 2), round(longer.candidate_value, 2)) == (372.13, 247.97)
    assert round(100 * longer.reduction, 1) == 33.4
    assert round(100 * result["fresh_processes"].detail["median_within_process_reduction"], 1) == 8.6


def test_reuse_counts(result):
    reuse = result["reuse"]
    assert reuse["small_first"]["earlier_row_visits"] == 1659
    assert reuse["large_first"]["earlier_row_visits"] == 2352
    for name in ("small_first", "large_first"):
        assert (reuse[name]["allowed_pairs"], reuse[name]["dense_entries"]) == (64969, 68426)
    assert round(100 * reuse["increase"], 1) == 41.8


def test_reader_values(result):
    readers = by_question(result["readers"], "same range-written cache")
    assert (round(readers.baseline_value, 2), round(readers.candidate_value, 2)) == (199.10, 189.56)
    assert readers.detail["fused_fastest"] == "6/7"
    low, high = readers.detail["interval_95"]
    assert low < 0 < high
    assert readers.detail["library_fastest_batches_16_to_64"] == "42/42"
    projection = by_question(result["readers"], "projection")
    assert (round(projection.baseline_value, 2), round(projection.candidate_value, 2)) == (16.37, 17.90)
    assert round(-100 * projection.reduction, 1) == 9.3


def test_search_values(result):
    whole = by_question(result["search"], "whole sampler")
    assert (round(whole.baseline_value, 2), round(whole.candidate_value, 2)) == (158.98, 143.83)
    assert round(100 * whole.reduction, 1) == 9.5
    held = [c for c in result["search"] if "held-out" in c.question]
    assert [(round(c.baseline_value, 2), round(c.candidate_value, 2)) for c in held] == [(42.95, 39.51),
                                                                                        (65.89, 59.22)]
    detail = result["search_detail"]
    assert (detail["break_even_images_elapsed"], detail["break_even_images_gpu_only"]) == (7471, 1408)
    assert detail["whole_ranked_first"] == "6/6" and detail["heldout_records_passed"] == "36/36"


def test_transfer_and_quality(result):
    h20, a100 = result["transfer"]
    assert round(-100 * h20.reduction, 1) == 7.2 and round(100 * a100.reduction, 1) == 18.0
    quality = result["quality"]
    assert quality["fid"]["baseline"] == quality["fid"]["contiguous"]
    assert round(quality["fid"]["baseline"], 4) == 2.3664 and quality["all_feature_rows_identical"]


def test_interval_is_exact_over_all_ordered_draws():
    low, high = analysis.block_interval([10.0, 12.0, 11.0], [9.0, 9.5, 10.5])
    assert low <= 1 - 10.0 / 11.0 <= high
    with pytest.raises(ValueError):
        analysis.block_interval([1.0], [1.0])


def test_integrity_passes_on_the_packaged_data():
    counts = integrity.check_all()
    assert counts["cache_rows"] == 112 and counts["frozen_programs"] == 4


def replace_file(monkeypatch, name, body):
    original = data.text

    def text(requested):
        return body if requested == name else original(requested)

    monkeypatch.setattr(data, "text", text)
    monkeypatch.setattr(integrity, "text", text)


def edited_csv(name, change):
    table = list(csv.DictReader(io.StringIO(data.text(name))))
    table = change(table)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return out.getvalue()


@pytest.mark.parametrize("change,message", [
    (lambda t: t + [dict(t[0])], "Duplicate"),
    (lambda t: [r for r in t if not (r["run"] == "source20" and r["cell"] == "HH-indexed" and r["block"] == "3")],
     "blocks"),
    (lambda t: [dict(r, request_ms="-1") if i == 0 else r for i, r in enumerate(t)], "positive"),
    (lambda t: [dict(r, request_ms=str(float(r["request_ms"]) / 1000)) if i == 0 else r for i, r in enumerate(t)],
     "stage intervals"),
])
def test_damaged_cache_records_are_rejected(monkeypatch, change, message):
    replace_file(monkeypatch, "cache_requests.csv", edited_csv("cache_requests.csv", change))
    with pytest.raises(integrity.IntegrityError, match=message):
        integrity.check_cache()


def test_failed_parity_and_changed_files_are_rejected(monkeypatch):
    body = edited_csv("cache_parity.csv", lambda t: [dict(r, passed="False") if r["cell"] == "HH-masked" else r
                                                     for r in t])
    replace_file(monkeypatch, "cache_parity.csv", body)
    with pytest.raises(integrity.IntegrityError, match="parity"):
        integrity.check_cache()
    with pytest.raises(integrity.IntegrityError, match="SHA-256"):
        integrity.check_manifest(["cache_parity.csv"])


def test_missing_search_candidate_is_rejected(monkeypatch):
    body = edited_csv("search_runs.csv", lambda t: [r for r in t if r["policy"] != "unrelated" or r["seed"] != "43"])
    replace_file(monkeypatch, "search_runs.csv", body)
    with pytest.raises(integrity.IntegrityError, match="six policies"):
        integrity.check_search()


def test_offline_commands_work_without_network_or_assets(tmp_path):
    script = (
        "import socket\n"
        "def refuse(*a, **k): raise OSError('network disabled for this test')\n"
        "socket.socket.connect = refuse\n"
        "socket.create_connection = refuse\n"
        "import sys\n"
        "from mind_the_cache.cli import main\n"
        "assert main(['results']) == 0 and main(['verify-results']) == 0\n"
        "assert 'torch' not in sys.modules\n"
    )
    env = {"MIND_THE_CACHE_HOME": str(tmp_path / "empty"), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert completed.returncode == 0, completed.stderr
    assert "33.1% less" in completed.stdout and "complete and unmodified" in completed.stdout


def test_json_output_is_machine_readable(capsys):
    from mind_the_cache.cli import main

    assert main(["results", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert round(100 * parsed["cache"][0]["reduction"], 1) == 33.1
    assert socket  # imported for the subprocess test above
