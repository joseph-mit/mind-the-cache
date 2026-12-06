"""Malformed evidence and negative policy controls, independent of hardware timing."""
import unittest

from policy_controls import fixture, run
from mind_the_cache.search.rank import rank
from mind_the_cache.search.score import score
from mind_the_cache.cache.layouts import NATIVE
from mind_the_cache.cache.schedule import load_groups
from mind_the_cache.search.transfer import evaluate, validate_timing


def timing_fixture():
    names = ("released", *NATIVE)
    times = dict(zip(names, (12., 10., 9., 11., 8.)))
    return dict(schema="lpd.cpu.timings.v1", complete=True, setup_wall_s=.1, steps=32,
                identity={"test": "constructed"}, input_sha256="input", ranking_sha256="ranking",
                specification=dict(blocks=3, repetitions=2,
                    tie_rule=dict(relative=.03, absolute_ms=.1, paired_significance=.05)),
                parity={c: dict(passed=True) for c in names}, parity_wall_s=dict.fromkeys(names, .1),
                initial_warmup_wall_s=dict.fromkeys(names, .1), failed_trial_wall_s={}, failures={},
                timings=[dict(cell=c, block=i, observations_ms=[t, t], full_wall_ms=t,
                              trial_wall_s=.1, setup_s=.01) for c, t in times.items() for i in range(3)],
                median_full_ms=times)


def ranking_fixture():
    policies = ("joint", "no_reuse", "additive", "random", "measured_source", "direct_all")
    return dict(identity={"test": "constructed"}, target_steps=32, source_input_sha256="input",
                order={p: list(NATIVE) for p in policies}, cold_calibration_s=dict.fromkeys(policies, .2))


class TransferTests(unittest.TestCase):
    def test_four_anchor_counterexamples_and_ties(self):
        result = run()
        self.assertEqual(result["cases"]["ties"]["selection"]["joint"]["regret_us"], 0)
        self.assertEqual(result["cases"]["heldout_reversal"]["selection"]["joint"]["regret_us"], 192)
        self.assertTrue(result["outside_prefix"]["target_steps_beyond_calibrated_prefix"])
        for case in result["cases"].values():
            self.assertEqual(len(case["probes"]["anchors"]), 4)
            self.assertEqual(len(case["all_24_random_first_regrets_us"]), 24)

    def test_missing_nonfinite_and_duplicate_probes(self):
        source = fixture("stable")
        source["anchors"][0]["cells"].pop("NN-two")
        with self.assertRaises(ValueError):
            rank(source, load_groups(256, 32))
        source = fixture("stable")
        source["anchors"][0]["cells"]["HH-masked"]["full"]["read_us"] = float("nan")
        with self.assertRaises(ValueError):
            rank(source, load_groups(256, 32))
        source = fixture("stable")
        source["anchors"].append(source["anchors"][0])
        with self.assertRaises(ValueError):
            rank(source, load_groups(256, 32))

    def test_timing_requires_raw_consistent_complete_correct_evidence(self):
        validate_timing(timing_fixture())
        for mutate in (lambda t: t["parity"].pop("NN-two"),
                       lambda t: t["parity"]["NN-two"].update(passed=False),
                       lambda t: t["median_full_ms"].update({"NN-two": 0.1}),
                       lambda t: t["timings"].pop(),
                       lambda t: t["timings"][0].update(trial_wall_s=float("inf"))):
            target = timing_fixture()
            mutate(target)
            with self.assertRaises((ValueError, KeyError)):
                validate_timing(target)

    def test_digest_and_compatibility(self):
        ranking, timing = ranking_fixture(), timing_fixture()
        result = evaluate(ranking, timing, "ranking", [1, 4])
        self.assertEqual(result["fastest_correct_native"], "NN-two")
        self.assertEqual(result["budgets"][0]["cold"]["all_random_permutations"]["count"], 24)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            evaluate(ranking, timing, "changed-ranking", [1])
        timing["identity"] = {"test": "different"}
        with self.assertRaisesRegex(ValueError, "mismatch"):
            evaluate(ranking, timing, "ranking", [1])

    def test_failed_trial_cost_and_stale_latency_cannot_win(self):
        timing = timing_fixture()
        timing["failures"]["NN-two"] = "injected failure"
        timing["failed_trial_wall_s"]["NN-two"] = 1.0
        result = score(["NN-two", "NN-masked", "HH-two", "HH-masked"], timing, 2.5, 0)
        self.assertNotEqual(result["best_cell"], "NN-two")
        failure = next(r for r in result["trace"] if r.get("cell") == "NN-two")
        self.assertIsNone(failure["correct_full_ms"])
        self.assertGreaterEqual(failure["finished_at_s"], 2.5)

    def test_cold_calibration_precedes_target_trials(self):
        result = score(list(NATIVE), timing_fixture(), 1, 0, initial_cost=2)
        self.assertIsNone(result["best_cell"])
        self.assertEqual(len(result["trace"]), 1)


if __name__ == "__main__":
    unittest.main()
