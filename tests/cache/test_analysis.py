"""Regression checks for pairing, imputation and named sampler variants."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.cpu.analysis import reductions
from mind_the_cache.benchmarks.replay import Config, Replay, make_model
from mind_the_cache.cache.harness import MODEL_VARIANTS, variant_options
from mind_the_cache.benchmarks.cpu.selection import predictions, slots
from mind_the_cache.cache.layouts import CELLS
from mind_the_cache.cache.schedule import load_groups
from mind_the_cache.benchmarks.cpu.timing import trace_sequence


class AnalysisTests(unittest.TestCase):
    def test_composition_uses_selected_first_block(self):
        # A projection winner and an attention winner imply different interactions.
        medians = dict.fromkeys(
            ("ordinary", "HH-masked", "NN-masked", "lookup", "dispatch_H", "dispatch_N",
             "mixed_H", "mixed_N"), 10.0)
        medians.update(projection=6, shared_attention=9, combined=5, first=6, last=8)
        def record(path):
            if path.stem == "composition_freeze":
                return {"first": "projection"}
            if path.stem.startswith("instrument"):
                return {"median_fraction": 0.1}
            scenario = "32" if path.stem == "development32" else "20"
            return dict(medians_ms={scenario: medians}, protocol={"blocks": 1},
                        total_wall_s=1, rows=[
                            dict(cell=c, block=0, median_ms=v, scenario=scenario, resource_s=0.1)
                            for c, v in medians.items()
                        ])
        with tempfile.TemporaryDirectory() as directory, patch("mind_the_cache.benchmarks.cpu.analysis.read", side_effect=record):
            result = reductions(Path(directory))
        self.assertEqual(result["development32"]["composition_interaction_ms"]["median"], 1)

    def test_imputation_holds_shared_observations_fixed(self):
        shape_slots = slots("bracket")
        costs = {"HH": 4, "HN": 7, "NH": 8, "NN": 3}
        fits = {s["id"]: {c: {"read_us": costs[c[:2]], "write_only_us": 1}
                          for c in CELLS} for s in shape_slots}
        evidence = dict(kind="bracket", complete=True, slots=shape_slots, cells=CELLS, fits=fits)
        groups = load_groups(256, 24)
        measured = predictions(evidence, groups)
        imputed = predictions(evidence, groups, additive=True)
        for reader in ("masked", "two"):
            self.assertEqual(measured["total_layer_us"]["HH-" + reader],
                             imputed["total_layer_us"]["HH-" + reader])
            self.assertEqual(measured["total_layer_us"]["NN-" + reader], 4 * len(groups))
            self.assertEqual(imputed["total_layer_us"]["NN-" + reader], 12 * len(groups))

    def test_sampler_variants_match_reference_on_cpu(self):
        config = Config(resolution=64, width=16, heads=2)
        replay = Replay(make_model(config), config, [3, 1, 4, 8])
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            reference, _ = trace_sequence([replay], dict(cell="released"))
            for name in MODEL_VARIANTS:
                with self.subTest(name=name):
                    _, check = trace_sequence([replay], variant_options(name), reference)
                    self.assertTrue(check["passed"])
        self.assertEqual(variant_options("NN-two"), {"cell": "NN-two"})


if __name__ == "__main__":
    unittest.main()
