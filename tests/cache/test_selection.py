"""Prediction ranges, portable production validation, one-switch plans and cost units."""

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mind_the_cache.benchmarks.replay import Config
from mind_the_cache.benchmarks.probe import fit_line
from mind_the_cache.benchmarks.cpu.timing import protocol
from mind_the_cache.benchmarks.cpu.selection import (
    calibrate,
    choose_medians,
    deployment_cost,
    deployment_crossing,
    interpolate,
    predictions,
    slots,
    switch_plan,
)
from mind_the_cache.cache.layouts import CELLS, NATIVE
from mind_the_cache.cache.schedule import load_groups, steps
from mind_the_cache.search.transfer import freeze, same_fit
from mind_the_cache.search.rank import rank


def portable_fixture():
    p = dict(
        blocks=1,
        repetitions=1,
        source_steps=20,
        target_steps=32,
        anchor_steps=[1, 7, 14, 20],
        read_counts=[0, 1],
        probe_blocks=1,
        random_seed=41,
    )
    names = ["released", *CELLS]
    source = dict(
        schema="lpd.cpu.timings.v1",
        complete=True,
        identity={"config": {"resolution": 256}},
        steps=20,
        specification=p,
        setup_wall_s=0.1,
        input_sha256="fixed-input",
        parity={c: {"passed": True} for c in names},
        parity_wall_s=dict.fromkeys(names, 0.1),
        initial_warmup_wall_s=dict.fromkeys(names, 0.1),
        failed_trial_wall_s={},
        failures={},
        median_full_ms=dict.fromkeys(names, 1.0),
        timings=[
            dict(
                cell=c,
                block=0,
                observations_ms=[1.0],
                full_wall_ms=1.0,
                trial_wall_s=0.1,
                setup_s=0.01,
            )
            for c in names
        ],
    )
    probes = dict(
        complete=True,
        identity=source["identity"],
        source_steps=20,
        shared_overhead_wall_s=0.01,
        anchors=[],
    )
    for i, s in enumerate(steps(load_groups(256, 20))):
        if i + 1 not in p["anchor_steps"]:
            continue
        a = dict(step=i + 1, past=s.past, added=s.added, queries=s.queries, cells={})
        for j, c in enumerate(CELLS):
            r = dict(short_past=s.past // 2)
            for shape, h in (("full", s.past), ("short", s.past // 2)):
                raw = {"0": [1.0], "1": [3.0 + j + 0.01 * h]}
                fit = fit_line([0, 1], [raw["0"][0], raw["1"][0]])
                fit.update(observations_us=raw, write_only_us=1.0, evidence_wall_s=0.01)
                r[shape] = fit
            a["cells"][c] = r
        probes["anchors"].append(a)
    return probes, source


class SelectionTests(unittest.TestCase):
    def test_preparation_failure_is_preserved_and_cannot_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "mind_the_cache.benchmarks.cpu.selection.prepared_probe",
                side_effect=RuntimeError("constructed setup failure"),
            ):
                result = calibrate(Config(), protocol(), "bracket", Path(directory) / "failed.json")
            self.assertFalse(result["complete"])
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["error"], "constructed setup failure")
            self.assertGreater(result["total_wall_s"], 0)
            self.assertEqual(len(result["setup_events"]), 1)
            with self.assertRaises(ValueError):
                predictions(result, [1])

    def test_four_anchor_estimates_and_ranking_match(self):
        previous, source = portable_fixture()
        converted = dict(
            complete=True,
            kind="original",
            slots=slots("original"),
            cells=dict.fromkeys(NATIVE),
            fits={},
        )
        for slot in converted["slots"]:
            anchor = next(a for a in previous["anchors"] if a["step"] == slot["source_step"])
            converted["fits"][slot["id"]] = {c: anchor["cells"][c][slot["tag"]] for c in NATIVE}
        for count in (20, 32):
            groups = load_groups(256, count)
            expected = rank(previous, groups)
            for no_prefix, key in ((False, "joint"), (True, "no_reuse")):
                actual = predictions(converted, groups, no_prefix=no_prefix)
                self.assertEqual(actual["order"], expected["order"][key])
                # Python versions can sum the same per-step costs a few ulps apart.
                for cell in NATIVE:
                    self.assertTrue(same_fit(actual["total_layer_us"][cell],
                                             expected["predicted_layer_microseconds"][key][cell]))

    def test_one_ulp_through_actual_freeze_preserves_order_and_hashes(self):
        probes, source = portable_fixture()
        original = freeze(probes, source, "raw-exact", "source-exact")
        full = probes["anchors"][1]["cells"]["HH-masked"]["full"]
        full["read_us"] = math.nextafter(full["read_us"], math.inf)
        changed = freeze(probes, source, "raw-exact", "source-exact")
        self.assertEqual(original["order"], changed["order"])
        self.assertEqual(changed["probes_sha256"], "raw-exact")
        self.assertGreater(changed["refit_validation"]["max_difference_us"], 0)
        full["read_us"] += 0.01
        with self.assertRaisesRegex(ValueError, "fit differs"):
            freeze(probes, source, "raw-exact", "source-exact")

    def test_bad_raw_inputs_and_nonfinite_production_freeze(self):
        for mutate in (
            lambda p: p["anchors"][0]["cells"]["HH-masked"]["full"].update(read_us=float("nan")),
            lambda p: p["anchors"][0]["cells"]["HH-masked"]["full"]["observations_us"].pop("1"),
            lambda p: p.update(identity={"different": True}),
        ):
            probes, source = portable_fixture()
            mutate(probes)
            with self.assertRaises(ValueError):
                freeze(probes, source, "a", "b")

    def test_seven_slots_and_piecewise_prefix(self):
        self.assertEqual(len(slots("original")), 7)
        self.assertEqual(len(slots("bracket")), 7)
        for row in slots("bracket"):
            self.assertLessEqual(row["past"] + row["added"] + row["queries"], 257)
        self.assertEqual(interpolate([(0, 0), (5, 10), (10, 12)], 7), 10.8)
        self.assertEqual(interpolate([(0, 0), (5, 10)], 6), 12)

    def test_timeout_cannot_rank_but_keeps_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            result = calibrate(
                Config(), protocol(), "bracket", Path(directory) / "partial.json", cap_s=0
            )
            self.assertFalse(result["complete"])
            self.assertEqual(result["status"], "timeout")
            self.assertGreater(result["total_wall_s"], 0)
            with self.assertRaises(ValueError):
                predictions(result, [1])

    def test_switch_search_matches_brute_force_and_static_tie(self):
        costs = [
            {"HH-masked": 1.0, "HH-two": 5.0, "NN-masked": 8.0, "NN-two": 9.0},
            {"HH-masked": 1.0, "HH-two": 5.0, "NN-masked": 8.0, "NN-two": 9.0},
            {"HH-masked": 10.0, "HH-two": 1.0, "NN-masked": 8.0, "NN-two": 9.0},
            {"HH-masked": 10.0, "HH-two": 1.0, "NN-masked": 8.0, "NN-two": 9.0},
        ]
        prediction = dict(
            per_step=[dict(us={c: v * 1000 for c, v in row.items()}) for row in costs],
            outside_steps=[],
            total_layer_us={c: sum(r[c] * 1000 for r in costs) for c in NATIVE},
        )
        plan = switch_plan(prediction, [1] * 4, "HH-masked", 1.0, 1)
        brute = min(
            sum(costs[i][layout + layout + "-" + (a if i < split else b)] for i in range(4)) * 1000
            for layout in "HN"
            for a in ("masked", "two")
            for b in ("masked", "two")
            for split in range(5)
        )
        self.assertEqual(plan["predicted_layer_us"], brute)
        self.assertEqual(plan["split"], 2)
        for row in prediction["per_step"]:
            row["us"] = dict.fromkeys(NATIVE, 1000.0)
        prediction["total_layer_us"] = dict.fromkeys(NATIVE, 4000.0)
        self.assertTrue(switch_plan(prediction, [1] * 4, "HH-masked", 1.0, 1)["static"])
        prediction["outside_steps"] = [4]
        self.assertEqual(
            switch_plan(prediction, [1] * 4, "NN-two", 1.0, 1)["fallback"], "unsupported_prefix"
        )

    def test_selection_ties_and_deployment_units(self):
        self.assertEqual(choose_medians({"HH-masked": 10.2, "NN-masked": 10.0}), "HH-masked")
        self.assertEqual(deployment_cost(2.0, 5.0, 1000), 7.0)
        self.assertEqual(deployment_crossing(2.0, 5.0, 0.0, 10.0)["requests"], 400.0)
        self.assertEqual(deployment_crossing(2.0, 10.0, 0.0, 5.0)["status"], "never_repays")
        self.assertEqual(deployment_crossing(0.0, 5.0, 2.0, 10.0)["status"], "dominates")
        self.assertEqual(
            deployment_crossing(2.0, 5.0, 0.0, 10.0, False)["status"], "latency_uncertain"
        )
        self.assertEqual(deployment_crossing(2.0, 5.0, 0.0, 5.0)["status"], "never_repays")


if __name__ == "__main__":
    unittest.main()
