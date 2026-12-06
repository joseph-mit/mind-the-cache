"""Check inference reductions across requests and at attention-mask boundaries."""

from dataclasses import replace
import math
import unittest

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.benchmarks.replay import Config, PACKAGE, Replay, make_model
from mind_the_cache.cache.harness import install
from mind_the_cache.search.proposals import evaluate_proposals
from mind_the_cache.cache.reductions import merge_class_attention, project_shared
from mind_the_cache.benchmarks.cpu.timing import REDUCTIONS, schedule_details, trace_sequence
from mind_the_cache.cache.schedule import matched_schedules
from mind_the_cache.cache.schedule import load_groups, steps
from mind_the_cache.search.transfer import same_fit


class ReductionTests(unittest.TestCase):
    def test_inference_contract_and_invalid_switch_plan(self):
        config = replace(Config(), resolution=64, width=16, heads=2)
        model = make_model(config)
        replay = Replay(model, config, [3, 1, 4, 8])
        model.train()
        with self.assertRaisesRegex(ValueError, "evaluation-mode"):
            with install(torch, model, replay.plan, replay.masks, "HH-masked", last_queries=True):
                pass
        model.eval()
        with self.assertRaisesRegex(ValueError, "at most once"):
            with install(
                torch,
                model,
                replay.plan,
                replay.masks,
                "HH-masked",
                reader_plan=["masked", "two", "masked", "two"],
            ):
                pass

    def test_a_b_a_all_reductions_and_switches(self):
        for cfg in (1.0, 4.8):
            config = replace(Config(), resolution=64, width=16, heads=2, cfg=cfg)
            model = make_model(config)
            a = Replay(model, config, [3, 1, 4, 8], 0)
            b = Replay(model, config, [3, 1, 4, 8], 1)
            specs = {
                **REDUCTIONS,
                "combined": dict(cell="HH-masked", first_mode="projection", last_queries=True),
            }
            for split in (0, 1, 2, 3, 4):
                specs[f"switch{split}"] = dict(
                    cell="NN-masked", reader_plan=["masked"] * split + ["two"] * (4 - split)
                )
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                reference, _ = trace_sequence([a, b, a], dict(cell="released"))
                for name, spec in specs.items():
                    with self.subTest(cfg=cfg, candidate=name):
                        _, gate = trace_sequence([a, b, a], spec, reference)
                        self.assertTrue(gate["passed"])

    def test_singleton_and_one_layer_combination(self):
        config = replace(Config(), resolution=16, width=16, heads=2, layers=1)
        model = make_model(config)
        r = Replay(model, config, [1])
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            ref, _ = trace_sequence([r], dict(cell="released"))
            for mode in ("projection", "shared_attention", "lookup"):
                _, gate = trace_sequence(
                    [r], dict(cell="HH-masked", first_mode=mode, last_queries=True), ref
                )
                self.assertTrue(gate["passed"])

    def test_shared_projection_invariant_and_negative_history_order(self):
        config = replace(Config(), resolution=64, width=16, heads=2)
        model = make_model(config)
        replay = Replay(model, config, [3, 1, 4, 8])
        captured = []
        hook = model.blocks[0].attn.qkv.register_forward_hook(
            lambda m, args, out: captured.append((args[0].clone(), out.clone()))
        )
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            with install(torch, model, replay.plan, replay.masks, "released"):
                replay.run()
            hook.remove()
            self.assertFalse(torch.equal(captured[0][1][:2, :1], captured[0][1][2:, :1]))
            for i, ((x, qkv), step) in enumerate(zip(captured, replay.plan)):
                start = int(i == 0)
                self.assertTrue(torch.equal(qkv[:2, start:], qkv[2:, start:]))
                torch.testing.assert_close(
                    project_shared(model.blocks[0].attn, x, step, 2, verify=True), qkv
                )
                different = x.clone()
                different[2:, start, 0] += 0.25
                with self.assertRaisesRegex(ValueError, "histories/orders"):
                    project_shared(model.blocks[0].attn, different, step, 2, verify=True)
            reordered = captured[0][0].clone()
            reordered[2:, 1:] = reordered[2:, 1:].flip(1)
            with self.assertRaisesRegex(ValueError, "histories/orders"):
                project_shared(model.blocks[0].attn, reordered, replay.plan[0], 2, verify=True)

    def test_merge_empty_masked_and_branch_class_poison(self):
        q = torch.ones(2, 1, 2, 4)
        k = torch.zeros(2, 1, 1, 4)
        v = torch.zeros(2, 1, 1, 4)
        v[1] = 7
        for length in (0, 3):
            shared = torch.ones(1, 1, length, 4)
            mask = torch.full((2, length), -torch.inf)
            result = merge_class_attention(q, k, v, shared, shared, mask)
            self.assertTrue(torch.isfinite(result).all())
            torch.testing.assert_close(result[0], torch.zeros_like(result[0]))
            torch.testing.assert_close(result[1], torch.full_like(result[1], 7))

    def test_unbound_lookup_and_sampler_request_binding(self):
        config = replace(Config(), resolution=64, width=16, heads=2)
        model = make_model(config)
        replay = Replay(model, config, [3, 1, 4, 8])
        with torch.inference_mode(), install(
            torch, model, replay.plan, replay.masks, "HH-masked-table"
        ):
            with self.assertRaisesRegex(ValueError, "Bind"):
                model.enable_kv_cache(4, 16, device="cpu")
        # A sampler-facing adapter retains the public signature and reads its actual orders.
        seen = []

        def sample_tokens(bsz, cfg=1.0, orders=None, **kwargs):
            model.enable_kv_cache(bsz * (1 + (cfg != 1)), 16, device="cpu")
            seen.append(orders.clone())

        model.sample_tokens = sample_tokens
        with torch.inference_mode(), install(
            torch, model, replay.plan, replay.masks, "HH-masked-table"
        ):
            model.sample_tokens(2, cfg=4.8, orders=replay.orders)
            model.sample_tokens(2, cfg=4.8, orders=replay.orders.flip(1))
        self.assertFalse(torch.equal(*seen))

    def test_switch_keeps_storage(self):
        config = replace(Config(), resolution=64, width=16, heads=2)
        model = make_model(config)
        r = Replay(model, config, [3, 1, 4, 8])
        pointers = {}

        def observe(layer, i, s, k, v):
            pointers.setdefault(layer, []).append(k.untyped_storage().data_ptr())

        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            with install(
                torch,
                model,
                r.plan,
                r.masks,
                "NN-masked",
                observer=observe,
                observe_all=True,
                reader_plan=["two", "masked", "masked", "masked"],
            ):
                r.run()
        self.assertTrue(all(len(set(p)) == 1 for p in pointers.values()))


class MeasurementContractTests(unittest.TestCase):
    def test_portable_fit_and_material_change(self):
        self.assertTrue(same_fit(30.0, math.nextafter(30.0, math.inf)))
        self.assertFalse(same_fit(30.0, 30.001))
        self.assertFalse(same_fit(30.0, float("nan")))
        self.assertFalse(same_fit(float("inf"), float("inf")))

    def test_truthy_correctness_and_failed_cost(self):
        proposal = dict(id="wrong", description="test", writer="H", reader="H", attention="masked")
        for passed in ("false", 1, None):
            result = evaluate_proposals(
                [proposal],
                lambda *args: dict(passed=passed, observations_ms=[0.001], resource_wall_s=0.5),
                1.0,
            )
            self.assertIsNone(result["best_id"])
            self.assertGreaterEqual(result["spent_s"], 0.5)

    def test_shared_schedules_and_24(self):
        full = PACKAGE / "cache/group_sizes_lookup.json"
        for n in (20, 32):
            self.assertEqual(load_groups(256, n), load_groups(256, n, full))
        self.assertEqual(sum(load_groups(256, 24)), 256)
        schedules = matched_schedules()
        a, b = [schedule_details(g) for g in schedules.values()]
        for item in (a, b):
            self.assertEqual(item["closed_form_allowed"], 64969)
            self.assertEqual(item["dense_rectangles"], 68426)
        self.assertEqual(
            [a["summary"]["later_context_visits"], b["summary"]["later_context_visits"]],
            [1659, 2352],
        )
        for key in ("ordered_pair_histogram", "totals", "capacity_rows"):
            self.assertEqual(a[key], b[key])
        for groups in ([1], [3, 1, 4, 2], [4, 2, 1]):
            count = sum(
                sum(
                    k < s.live or q >= s.added
                    for q in range(s.added + s.queries)
                    for k in range(s.end)
                )
                for s in steps(groups)
            )
            self.assertEqual(count, schedule_details(groups)["closed_form_allowed"])


if __name__ == "__main__":
    unittest.main()
