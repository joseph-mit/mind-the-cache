"""Check the released data, statistical units, and GPU command plans on a CPU."""

import json
from pathlib import Path

import pytest

from mind_the_cache.benchmarks.extended import launch
from mind_the_cache.results import experiments, studies
from mind_the_cache.results.integrity import IntegrityError


@pytest.fixture(scope="module")
def results():
    return studies.analyze()


def test_changes_are_detected(tmp_path, monkeypatch):
    manifest = studies.document("SHA256")
    (tmp_path / "SHA256.json").write_text(json.dumps({"execution.csv": manifest["execution.csv"]}))
    (tmp_path / "execution.csv").write_text("edited")
    monkeypatch.setattr(studies, "DATA", tmp_path)
    with pytest.raises(IntegrityError, match="execution.csv"):
        studies.verify()


@pytest.mark.parametrize(
    "blocks", [[], [(0, 1)], [(0, 1), (0, 2)], [(1, 1), (2, 2)], [(1, 1), (0, 0)], [(0, -1), (1, 2)]]
)
def test_pairing_rejects_invalid_cells(blocks):
    rows = [dict(method="A", block=i, ms=t) for i, t in blocks]
    with pytest.raises(IntegrityError):
        studies.paired(rows, "method", ["A"], "ms", 2)


def test_campaign_resampling_and_setup(results):
    pairs = results["execution"]["contrasts"]
    total, replay = pairs["ordinary_normal/step_graph"], pairs["prepared/step_graph"]
    assert round(total["speedup"], 2) == 3.81
    assert [round(v, 2) for v in total["speedup_ci"]] == [3.73, 3.99]
    assert [round(f(total["leave_one_out"]), 2) for f in (min, max)] == [3.79, 3.83]
    assert round(replay["saving_ms"], 2) == 92.62
    assert (total["break_even"], replay["break_even"]) == (4, 6)
    assert replay["faster_with_setup"]["6"] == 4
    assert replay["faster_with_setup"]["8"] == 6
    assert results["profiles"]["prepared"]["gaps_10us"] == 7615
    assert results["profiles"]["step_graph"]["gaps_10us"] == 3


def test_schedule_identity_and_received_context(results):
    pair = results["schedules"]["reuse"]
    a, b = pair["arms"]
    for arm in (a, b):
        sizes = arm["groups"]
        m = 1 + sum(sizes)
        assert m * m - m * sizes[-1] + sum(g * g for g in sizes) == arm["allowed"] == 64969
        assert arm["dense"] == 68426
    assert b["visits"] - a["visits"] == 693
    assert pair["changed"] == 213
    assert pair["gained"] == pair["lost"] == 645
    assert pair["prior_pairs"] == 30738
    assert round(pair["delta_fid"], 4) == 0.4027
    assert [round(x, 2) for x in results["layout_effect"]["ci"]] == [-2.70, 2.99]


def test_transfer_and_search(results):
    assert {k: v["fused_wins"] for k, v in results["randar"].items()} == {"16": 72, "24": 72}
    assert round(results["key_error"]["factor"]) == 108
    assert [round(results["search"][k], 2) for k in ("enumeration_ms", "equal_time_ms", "final_ms")] == [
        158.98,
        144.28,
        143.83,
    ]
    assert len(results["native_models"]) == 48
    assert "46,656" in studies.report(results)
    json.dumps(results, allow_nan=False)


def test_randar_memory_uses_the_quality_run(results):
    for size, released, alternative, reduction in [("16", 6868, 5309, 22.7), ("24", 9714, 7374, 24.1)]:
        group = results["randar"][size]
        assert round(group["peak_mib"]["released"]) == released
        for reader in ("direct", "fused", "selective_fused"):
            assert round(group["peak_mib"][reader]) == alternative
            assert round(100 * group["memory_reduction"][reader], 1) == reduction
    assert "| 24 | Fused | 23.21 | 7,374 | 24.1% |" in studies.report(results)


def test_rotations_match_records():
    plan = launch.execution_plan()
    for campaign, order in enumerate(plan["campaign_orders"]):
        rows = [r for r in studies.table("execution") if int(r["campaign"]) == campaign]
        assert order == [r["mode"] for r in sorted(rows, key=lambda r: int(r["position"]))]
    assert launch.execution_plan(pilot=True)["campaigns"] == 1


@pytest.fixture
def commands(monkeypatch):
    calls = []

    def record(command, log=None, **env):
        calls.append((list(map(str, command)), env))

    monkeypatch.setattr(launch, "invoke", record)
    return calls


def test_graph_process_isolation(commands, tmp_path):
    launch.graphs(tmp_path, dict(checkpoint="weights", tokenizer="decoder", orders="groups"), "H20", False, True)
    timed = [(cmd, env) for cmd, env in commands if "--campaign" in cmd]
    assert len(timed) == 36
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        assert len({env[key] for _, env in timed}) == 36
    assert sum(cmd[:2] == ["nsys", "profile"] for cmd, _ in commands) == 6
    assert sum(cmd[:2] == ["nsys", "export"] for cmd, _ in commands) == 6


def test_reader_gates_precede_timing(commands, tmp_path):
    launch.readers(tmp_path, dict(checkpoint="weights", tokenizer="decoder"))
    assert [int(cmd[cmd.index("--replay-batch") + 1]) for cmd, _ in commands[:7]] == [1, 16, 24, 32, 40, 48, 64]
    timing = commands[7][0]
    assert "full" in timing
    assert Path(timing[timing.index("--replay-dir") + 1]) == tmp_path


@pytest.mark.parametrize("quality", [False, True])
def test_schedule_inputs_and_guidance(commands, tmp_path, quality):
    source = tmp_path / "orders.json"
    source.write_text("[]")
    assets = dict(checkpoint="weights", tokenizer="decoder", orders=source, orders_32=source)
    if quality:
        assets["fid_stats"] = "stats"
    launch.steps(tmp_path, assets, "H20")
    launch.regroup(tmp_path, assets, "H20")
    assert [cmd[cmd.index("--cfg") + 1] for cmd, _ in commands if "timing" in cmd] == ["4.8", "5.4"]
    assert sum("fid" in cmd for cmd, _ in commands) == int(quality)
    assert ("--timing-only" in commands[-1][0]) != quality


def test_search_feedback_and_paired_savings(results):
    ref = results["refinement"]
    assert ref["counts"] == {
        "blind": [[10, 20], [7, 20], [9, 20], [16, 40]],
        "correctness": [[8, 18], [19, 20], [19, 20], [38, 40]],
        "feedback": [[9, 20], [20, 20], [20, 20], [40, 40]],
    }
    assert ref["chosen"] == {"decode": 21, "start": 8, "off": 1}
    assert [ref["totals"][k] for k in ("api_completed", "input_tokens", "output_tokens")] == [60, 137926, 41176]
    assert len(ref["rows"]) == 8
    references = studies.table("refinement")
    for actual, reference in zip(ref["rows"], references, strict=True):
        assert actual["method"] == reference["method"]
        for key in ("selection_ms", "fresh_ms", "paired_gain_ms", "batch4_20_ms", "batch4_32_ms"):
            rounded = "" if actual[key] is None else f"{actual[key]:.2f}"
            assert rounded == reference[key]
    best_time = min(ref["rows"], key=lambda r: r["fresh_ms"])
    best_gain = max(ref["rows"], key=lambda r: r["paired_gain_ms"])
    assert best_time["method"] == "GPT-6.1 Sol, no feedback"
    assert round(best_time["fresh_ms"], 2) == 142.40
    assert best_gain["method"] == "Conventional tuning"
    assert round(best_gain["paired_gain_ms"], 2) == 1.63


def test_break_even_and_headline_tables(results):
    assert [r["requests"] for r in experiments.payback(results)] == [4, 2110, 1408, 7471, 14200, 58000]
    contrasts = experiments.highlights(results)
    assert len(contrasts) == 9
    assert [row[4] for row in contrasts[:3]] == ["-16.5%", "-33.1%", "-73.7%"]


def test_packing_reverses_at_the_tile_boundary(results):
    batch = {r["total_rows"]: r for r in results["tiles"] if r["batch"] == 24}
    assert [round(batch[n]["paired_saving_pct"], 1) for n in (32, 33, 40)] == [14.8, -14.9, -15.9]
    assert sum(r["faster_blocks"] for r in results["tiles"] if r["total_rows"] > 32) == 1
    records = studies.document("tile_blocks")
    records[0]["gate"]["committed_context_kv_exact"] = False
    with pytest.raises(IntegrityError, match="parity"):
        experiments.projection(records)


def test_grid_checks_tokens_and_raw_pixels_independently():
    import hashlib

    import numpy as np
    from mind_the_cache.benchmarks.extended.grid import compare

    ids = np.zeros((16, 256), dtype=np.int64)
    rgb = np.zeros((16, 256, 256, 3), dtype=np.uint8)
    assert compare((ids, rgb), (ids, rgb)) == hashlib.sha256(rgb.tobytes()).hexdigest()
    for i in range(2):
        candidate = (ids.copy(), rgb.copy())
        candidate[i][5].flat[0] = 1
        with pytest.raises(ValueError, match=r"indices \[5\]"):
            compare((ids, rgb), candidate)


def test_readme_graphics_are_reproducible(results, tmp_path):
    from xml.etree import ElementTree

    pytest.importorskip("matplotlib")
    from mind_the_cache.results import web

    web.build(results, tmp_path)
    expected = {"overview", "replay", "regroup", "batches", "boundary", "transfer", "feedback", "cpu", "gpu", "layouts", "deadline"}
    assert {p.stem for p in tmp_path.glob("*.svg")} == expected
    for path in tmp_path.glob("*.svg"):
        svg = ElementTree.parse(path)
        assert svg.findtext("{http://www.w3.org/2000/svg}title")
        assert svg.findtext("{http://www.w3.org/2000/svg}desc")


def test_all_paper_figures_are_drawn_from_installed_records(tmp_path, monkeypatch):
    import sys

    pytest.importorskip("matplotlib")
    from mind_the_cache.results import figures

    monkeypatch.setattr(sys, "argv", ["figures", "--out", str(tmp_path), "--formats", "pdf"])
    figures.main()
    names = {
        "cache_write",
        "overview",
        "paths",
        "matched_schedules",
        "replay",
        "regroup",
        "step_budget",
        "reader_batch",
        "figure6_golden_retriever",
        "randar_saved_key",
        "program_edits",
        "reader_transfer",
    }
    assert {p.stem for p in tmp_path.glob("*.pdf")} == names
    assert {p.stem for p in (tmp_path / "panels").glob("*.pdf")} == {"feedback", "tile_boundary", "cache_visits"}
    for name in names:
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF-")


def test_photo_panels_follow_the_released_prediction_order():
    pytest.importorskip("matplotlib")
    import numpy as np
    from mind_the_cache.results.figures import photographs

    strip = photographs().astype(float)

    # Compare patch interiors with the final panel. JPEG compression changes
    # a few pixels near boundaries and the panels have 16-pixel gutters.
    def patches(start):
        panel = strip[:, start : start + 384]
        return panel.reshape(16, 24, 16, 24, 3).transpose(0, 2, 1, 3, 4)[:, :, 4:-4, 4:-4]

    full = patches(1200)
    order = studies.document("illustration")
    rank = np.argsort(order["spatial_order"]).reshape(16, 16)
    for i, step in enumerate((12, 15, 17, 20)):
        distance = np.abs(patches(i * 400) - full).mean(axis=(2, 3, 4))
        np.testing.assert_array_equal(distance < 8, rank < sum(order["group_sizes"][:step]))


def test_spatial_disagreements_agree_with_saved_token_counts():
    from io import BytesIO

    import numpy as np

    with np.load(BytesIO(studies.DATA.joinpath("paired_outputs.npz").read_bytes()), allow_pickle=False) as samples:
        assert samples["rgb"].shape == (4, 342, 342, 3)
        assert samples["changed"].shape == (4, 16, 16)
        assert samples["changed"].sum((1, 2)).tolist() == [0, 29, 9, 71]
    table = studies.table("paired_sample_agreement")
    assert len(table) == len({(r["class"], r["seed"], r["reader"]) for r in table}) == 9


def test_tuning_cost_counts_requests_instead_of_images(results):
    tune = results["a100"]
    assert tune["savings_ms"]["H20 rule"] == pytest.approx(36.51)
    assert tune["batch24_fraction"] == pytest.approx(101.67 / 146.04)
    assert tune["approximate_requests"] == {"H20 rule": 14200, "PyTorch": 58000}
    report = studies.report(results)
    assert "| H20 rule | 36.51 ms | 14,200 |" in report
    assert "| PyTorch | 8.96 ms | 58,000 |" in report


def test_tuning_cost_rejects_duplicate_workload(monkeypatch):
    rows = studies.table("a100_reader_selection")
    monkeypatch.setattr(studies, "table", lambda _: rows[:-1] + rows[:1])
    with pytest.raises(IntegrityError, match="duplicate A100"):
        studies.tuning_cost()


def test_tuning_cost_rejects_a_different_mix(monkeypatch):
    record = studies.document("a100_tuning")
    record["requests_per_batch_size"]["1"] = 2
    monkeypatch.setattr(studies, "document", lambda _: record)
    with pytest.raises(IntegrityError, match="one request per size"):
        studies.tuning_cost()


def test_regrouping_labels_fit_with_bundled_matplotlib_font(results):
    mpl = pytest.importorskip("matplotlib")
    from mind_the_cache.results import figures

    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]}):
        plate = figures.regroup(results)
        try:
            plate.fig.set_dpi(216)
            plate.fig.canvas.draw()
            labels = [t.get_window_extent() for t in plate.ax.texts if "visible patches" in t.get_text()]
            assert len(labels) == 2
            assert 0 <= labels[0].x0 < labels[0].x1 < labels[1].x0
            assert labels[1].x1 < 178 * plate.fig.dpi / 72
        finally:
            figures.plt.close(plate.fig)
