"""Protocol invariants and attribution controls; synthetic inputs are not performance data."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mind_the_cache.cache.harness import variant_options
from mind_the_cache.assets import REQUIRED, resolve
from mind_the_cache.benchmarks.cache_study import (COMMON, CONTROL, by_block, estimate, make_policies,
                       matched_result, paired_orders, target_scores)
from mind_the_cache.search.rank import LAYOUTS, rank
from mind_the_cache.records import write
from mind_the_cache.cache.schedule import load_groups, matched_schedules, run_groups, steps
from policy_controls import fixture


def record(values, blocks=1):
    return dict(complete=True, failures={}, parity={k: {"passed": True} for k in values},
                parity_wall_s={k: 0.25 for k in values}, failed_trial_wall_s={},
                timings=[dict(block=i, cell=k, full_wall_ms=v, trial_wall_s=1.0)
                         for i in range(blocks) for k, v in values.items()],
                median_full_ms=values)


class H20Tests(unittest.TestCase):
    def test_matched_schedule_invariants(self):
        orders = matched_schedules()
        small, large = [estimate(orders[k]) for k in ("small_first", "large_first")]
        for name in ("image_tokens", "context_entries", "allowed_pairs", "dense_entries"):
            self.assertEqual(small[name], large[name])
        self.assertEqual((small["allowed_pairs"], large["dense_entries"]), (64969, 68426))
        self.assertEqual([small["later_context_visits"], large["later_context_visits"]], [1659, 2352])
        hist = [Counter((s.added, s.queries) for s in steps(g)) for g in orders.values()]
        self.assertEqual(hist[0], hist[1])
        with self.assertRaises(ValueError):
            run_groups(256, 32, None, "small_first")
        design = Counter(paired_orders(8, 41))
        self.assertEqual(sorted(design.values()), [4, 4])

    def test_parity_or_missing_blocks_prevent_primary_estimate(self):
        values = dict(zip(COMMON, (120, 100, 104, 105, 99)))
        run = record(values)
        other = record(dict(values, **{"NN-masked": 97}))
        pair = dict(small_first=run, large_first=other)
        self.assertEqual(matched_result([pair])["median_change_in_native_saving_ms"], 2)
        other["parity"]["NN-masked"]["passed"] = False
        self.assertIsNone(matched_result([pair])["median_change_in_native_saving_ms"])
        self.assertIsNone(by_block(run, COMMON, 2))
        duplicate = deepcopy(run)
        duplicate["timings"].append(run["timings"][0])
        self.assertIsNone(by_block(duplicate, COMMON, 1))

    def test_rank_only_measured_masked_family(self):
        ranking = rank(fixture("adapter_only"), load_groups(256, 32), family="masked-layouts")
        for order in ranking["order"].values():
            self.assertCountEqual(order, LAYOUTS)
        self.assertEqual(ranking["order"]["joint"][:2], ["HH-masked", "NN-masked"])

    def test_search_charges_source_and_uses_independent_confirmation(self):
        source = record(dict(zip(COMMON, (15, 12, 10, 13, 11))))
        choices = make_policies(source, {}, 1, 41, 10)
        self.assertEqual(choices["carry_existing_source"]["order"][0], "HN-masked")
        self.assertEqual(choices["carry_new_source"]["diagnostic_s"], 6.25)
        confirmed = record(dict(zip(COMMON, (18, 16, 14, 11, 12))))
        result = target_scores(choices, source, confirmed, [100], 1)["100"]["enumerate"]
        self.assertEqual((result["best_cell"], result["confirmation_ms"]), ("HN-masked", 14))
        confirmed["parity"]["HN-masked"]["passed"] = False
        self.assertIsNone(target_scores(choices, source, confirmed, [100], 1)["100"]["enumerate"]["confirmation_ms"])

    def test_manifest_paths_and_writer_reader_controls(self):
        with TemporaryDirectory() as directory:
            d = Path(directory)
            (d / "asset").touch()
            write(d / "assets.json", dict.fromkeys(REQUIRED, "asset"))
            self.assertTrue(all(p == d / "asset" for p in resolve(d / "assets.json").values()))
            write(d / "assets.json", dict.fromkeys(REQUIRED[:-1], "asset"))
            with self.assertRaisesRegex(KeyError, "orders_32"):
                resolve(d / "assets.json")
        self.assertEqual(variant_options("HH-indexed"), dict(cell="HH-masked", indexed_write=True))
        for name in CONTROL[2:]:
            self.assertTrue(variant_options(name)["unified_reader"])

    def test_indexed_control_matches_model_cache_and_logits(self):
        from dataclasses import replace
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from mind_the_cache.benchmarks.replay import Config, Replay, make_model
        from mind_the_cache.benchmarks.cpu.timing import trace_sequence
        cfg = replace(Config(), resolution=64, width=16, heads=2, layers=2)
        model = make_model(cfg)
        replay = Replay(model, cfg, [3, 1, 4, 8])
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            reference, _ = trace_sequence([replay, replay], dict(cell="HH-masked"))
            _, gate = trace_sequence([replay, replay], variant_options("HH-indexed"), reference)
            self.assertTrue(gate["passed"])
            from mind_the_cache.cache.harness import install
            with self.assertRaisesRegex(ValueError, "CUDA and Triton"):
                with install(torch, model, replay.plan, replay.masks, **variant_options("NN-unified-fixed")):
                    self.fail("A fallback must not be labeled a fixed-tile measurement")
