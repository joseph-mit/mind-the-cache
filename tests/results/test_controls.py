"""Check the derivative tables independently of the plotting code."""

import csv
from collections import defaultdict
import json
from statistics import median

import pytest

from mind_the_cache.results import analysis, report, studies
from mind_the_cache.results.integrity import IntegrityError


@pytest.fixture(scope="module")
def data():
    return studies.analyze()


def test_report_keeps_the_experiments_separate(data, tmp_path):
    full = analysis.analyze()
    # Both schedules compare released LPD with the range writer. Select by run, regardless of row order.
    groups = {k: [r.as_dict() for r in reversed(full[k])] for k in ("cache", "readers", "search", "transfer")}
    groups["quality"] = full["quality"]
    (tmp_path / "results.json").write_text(json.dumps(groups))
    (tmp_path / "studies.json").write_text(json.dumps(data))
    (tmp_path / "studies.md").write_text(studies.report(data), encoding="utf8")
    report.write(tmp_path)
    with (tmp_path / "controls.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["experiment"], round(float(r["before_ms"]), 2), round(float(r["after_ms"]), 2)) for r in rows] == [
        ("Cache", 242.49, 162.27),
        ("Addressing", 194.31, 162.27),
        ("Execution", 223.37, 58.66),
        ("Step count", 216.98, 154.45),
        ("Attention", 199.10, 189.56),
    ]
    text = (tmp_path / "results.md").read_text(encoding="utf8")
    assert "54%–58%" in text and "58.83 ms" in text
    assert text.endswith(studies.report(data))


def test_replay_share_from_independent_process_medians(data):
    runs = defaultdict(list)
    for row in studies.table("requests"):
        runs[int(row["campaign"]), row["mode"]].append(float(row["wall_ms"]))
    stages = data["execution"]["stages"]
    assert len(stages) == 6
    for i, r in enumerate(stages):
        e, p, s = (median(runs[i, k]) for k in ("ordinary_normal", "prepared", "step_graph"))
        assert r["campaign"] == i
        assert r["preparation_saved_ms"] == pytest.approx(e - p)
        assert r["replay_saved_ms"] == pytest.approx(p - s)
        assert r["replay_share"] == pytest.approx((p - s) / (e - s))
        assert 0.535 < r["replay_share"] < 0.585


def test_setup_and_latency_stay_in_the_same_campaign(data):
    e = data["execution"]
    for n, best in [(1, "ordinary_normal"), (4, "prepared"), (8, "step_graph")]:
        costs = e["request_costs"][str(n)]
        assert costs[best]["lowest_estimate"] and all(costs[best]["lowest_in_campaign"])
        for name, row in costs.items():
            mode = e["modes"][name]
            assert row["campaign_ms"] == pytest.approx(
                [t * n + s for t, s in zip(mode["campaign_ms"], mode["campaign_setup_ms"])]
            )
    assert sum(e["request_costs"]["6"]["step_graph"]["lowest_in_campaign"]) == 4
    assert sum(e["request_costs"]["4"]["step_graph"]["lowest_in_campaign"]) == 0
    with pytest.raises(ValueError):
        studies.request_costs(e["modes"], 0)


@pytest.mark.parametrize("field, message", [("seed", "seed"), ("position", "position")])
def test_reference_rejects_mispairing(monkeypatch, field, message):
    tables = {k: studies.table(k) for k in ("requests", "execution")}
    if field == "seed":
        tables["requests"][0]["seed"] = "42"
    else:
        # Swapping positions within one mode preserves its own rotation but breaks two campaigns.
        a, b = [r for r in tables["execution"] if r["mode"] == "prepared"][:2]
        a["position"], b["position"] = b["position"], a["position"]
    monkeypatch.setattr(studies, "table", tables.__getitem__)
    with pytest.raises(IntegrityError, match=message):
        studies.execution()
