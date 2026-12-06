"""Policy tests with planted costs. These values are never used as timing evidence."""
import unittest
from mind_the_cache.benchmarks.probe import fit_line
from mind_the_cache.search.rank import rank
from mind_the_cache.search.score import score
from mind_the_cache.cache.layouts import CELLS
from mind_the_cache.cache.schedule import load_groups, steps


def planted():
    result = {"complete":True,"anchors":[]}
    for i,s in enumerate(steps(load_groups(256,20))):
        anchor = dict(step=i+1, past=s.past, added=s.added, queries=s.queries, cells={})
        for cell in CELLS:
            # The N writing layout costs more to fill. Its native reader is cheaper per prefix row.
            w = 1. + (0.35 * s.added if cell[0] == "N" else 0.)
            if cell[0] != cell[1]:
                w += 4.
            slope = 0.04 if cell[1] == "N" else 0.09
            intercept = 1. if cell[3:] == "masked" else 3.
            half = s.past // 2
            anchor["cells"][cell] = dict(full=dict(read_us=intercept+slope*s.past,write_only_us=w),
                                         short=dict(read_us=intercept+slope*half),short_past=half)
        result["anchors"].append(anchor)
    return result


class TestPolicy(unittest.TestCase):
    def test_fixed_shape_slope(self):
        line = fit_line([0,1,2,4,8],[3,5,7,11,19])
        self.assertAlmostEqual(line["read_us"],2.)
        self.assertAlmostEqual(line["write_us"],3.)

    def test_reuse_changes_winner(self):
        data = planted()
        self.assertEqual(rank(data,load_groups(256,20))["order"]["joint"][0],"HH-masked")
        self.assertEqual(rank(data,load_groups(256,32))["order"]["joint"][0],"NN-masked")

    def test_adapter_interaction(self):
        data = planted()
        stage = rank(data,load_groups(256,20))["predicted_interaction_us_per_stage"][0]
        self.assertAlmostEqual(stage["masked"],8.)

    def test_budget_and_failed_trials(self):
        bench = dict(parity_wall_s={"released":1.,"HH-masked":1.,"NN-masked":2.,"HH-two":1.},
                     failed_trial_wall_s={"NN-masked":1.}, timings=[],
                     median_full_ms={"released":9.,"HH-masked":8.,"HH-two":6.})
        order = ["NN-masked","HH-two","HH-masked"]
        short = score(order,bench,6.,1.)
        self.assertEqual(short["best_cell"],"HH-masked")
        self.assertEqual(score(order,bench,7.,1.)["best_cell"],"HH-two")
        self.assertIsNone(score(order,bench,0.5,0.)["best_cell"])

    def test_interrupted_probe(self):
        with self.assertRaises(ValueError):
            rank({"complete":False}, [1])


if __name__ == "__main__":
    unittest.main()
