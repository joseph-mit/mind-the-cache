"""Resource-budget and failure gates with explicitly constructed proposal costs."""
import unittest

from mind_the_cache.search.proposals import evaluate_proposals


def proposal(identifier, writer="H", reader="H"):
    return dict(id=identifier, description="Constructed test proposal", writer=writer, reader=reader, attention="masked")


class ProposalTests(unittest.TestCase):
    def test_failed_candidate_and_expired_trial_cannot_replace_incumbent(self):
        items = [proposal("base"), proposal("wrong"), proposal("late")]
        def evaluate(row, cell):
            return dict(passed=row["id"] != "wrong", resource_wall_s=1.0,
                        observations_ms=[10.0 if row["id"] == "base" else 1.0])
        result = evaluate_proposals(items, evaluate, 2.5)
        self.assertEqual(result["best_id"], "base")
        self.assertEqual(result["events"][1]["status"], "failed_correctness")
        self.assertFalse(result["events"][2]["within_budget"])

    def test_charge_proposal_cost_before_trial(self):
        item = {**proposal("expensive"), "proposal_cost_s": 5.0}
        def unreachable(*args):
            self.fail("The evaluation budget was already exhausted")
        result = evaluate_proposals([item], unreachable, 4.0)
        self.assertIsNone(result["best_id"])
        self.assertEqual(result["spent_s"], 5.0)

    def test_invalid_and_duplicate_proposals_preserve_incumbent(self):
        def evaluate(row, cell):
            return dict(passed=True, resource_wall_s=.1, observations_ms=[2.0])
        result = evaluate_proposals([proposal("ok"), proposal("bad", "X"), proposal("ok")], evaluate, 10)
        self.assertEqual(result["best_id"], "ok")
        self.assertEqual([r["status"] for r in result["events"]], ["passed", "failed", "failed"])

    def test_nonfinite_candidate_rejected(self):
        result = evaluate_proposals([proposal("nan")], lambda *args: dict(passed=True, resource_wall_s=.1,
                                                                        observations_ms=[float("nan")]), 10)
        self.assertIsNone(result["best_id"])
        self.assertEqual(result["events"][0]["status"], "failed")

    def test_constructed_groupings_use_the_same_pool_and_budget(self):
        from proposal_controls import run
        result = run()
        complete = result["budget_results"]["2.0"]
        pools = [{row["id"] for row in experiment["events"]} for experiment in complete.values()]
        self.assertTrue(all(pool == pools[0] for pool in pools))
        self.assertTrue(all(experiment["best_id"] == "paired" for experiment in complete.values()))
        limited = result["budget_results"]["0.75"]
        self.assertEqual(limited["paired"]["best_id"], "paired")
        self.assertEqual(limited["independent"]["best_id"], "base")


if __name__ == "__main__":
    unittest.main()
