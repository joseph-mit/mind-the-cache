"""Integration regressions for the real fork; synthetic weights, CPU math SDPA."""
from dataclasses import replace
import unittest

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from mind_the_cache.cache.accounting import account, verify_enumeration
from mind_the_cache.benchmarks.replay import Config, Replay, compare, make_model
from mind_the_cache.cache.harness import TABLE_CELL, candidate_attention, install
from mind_the_cache.benchmarks.probe import break_even, contrasts, fit_line
from mind_the_cache.cache.layouts import CELLS, Cache
from mind_the_cache.cache.schedule import load_groups, steps


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(Config(), resolution=64, width=16, heads=2, layers=2)
        self.model = make_model(self.config)
        self.replay = Replay(self.model, self.config, [3, 1, 4, 8])

    def interface(self):
        attn = self.model.blocks[0].attn
        return candidate_attention(torch, attn, self.replay.plan, self.replay.masks, "HN-two", None)

    def test_host_cache_start_metadata(self):
        enable, _, forward = self.interface()
        enable(1, 17, "cpu", torch.float32)
        x = torch.randn(1, 4, 16)
        pos = torch.arange(4)
        with self.assertRaisesRegex(ValueError, "cache_start"):
            forward(x, pos, None, 1, 3, cache_start=1)
        with torch.inference_mode():
            output = forward(x, pos, None, 1, 3, cache_start=0)
        self.assertEqual(output.shape, x.shape)

    def test_counts_checked_individually_and_legacy_call(self):
        enable, _, forward = self.interface()
        enable(4, 17, "cpu", torch.float32)
        x, pos = torch.randn(4, 4, 16), torch.arange(4)
        with self.assertRaisesRegex(ValueError, "num_new_ctx"):
            forward(x, pos, None, 3, 1)  # Same total, wrong permanent/query boundary.
        with self.assertRaisesRegex(ValueError, "num_query_tokens"):
            forward(x, pos, None, 1, 2)
        with self.assertRaisesRegex(ValueError, "num_new_ctx"):
            forward(x, pos, None, 2, None)
        with self.assertRaisesRegex(ValueError, "positions"):
            forward(x, torch.tensor([1, 2, 3, 4]), None)
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            self.assertEqual(forward(x, pos, None).shape, x.shape)

    def test_cache_lifecycle_and_capacity(self):
        enable, disable, forward = self.interface()
        with self.assertRaisesRegex(ValueError, "capacity"):
            enable(4, 10, "cpu", torch.float32)
        with self.assertRaisesRegex(RuntimeError, "Enable"):
            forward(torch.zeros(4, 4, 16), torch.arange(4), None)
        enable(4, 17, "cpu", torch.float32)
        with self.assertRaisesRegex(RuntimeError, "0 of 4"):
            disable()

    def test_new_tokens_after_cache_reset(self):
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            with install(torch, self.model, self.replay.plan, self.replay.masks, "released"):
                self.replay.ordered_tokens = (self.replay.ordered_tokens + 7) % self.config.vocab
                reference = self.replay.run(collect=True)
            for cell in CELLS:
                with install(torch, self.model, self.replay.plan, self.replay.masks, cell):
                    self.replay.ordered_tokens = (self.replay.ordered_tokens - 7) % self.config.vocab
                    self.replay.run()
                    self.replay.ordered_tokens = (self.replay.ordered_tokens + 7) % self.config.vocab
                    outputs = self.replay.run(collect=True)
                    for a, b in zip(outputs, reference):
                        compare(a, b, cell)

    def test_lookup_invalidation_and_method_restoration(self):
        attention = self.model.blocks[0].attn
        before = set(vars(attention))
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            with install(torch, self.model, self.replay.plan, self.replay.masks, TABLE_CELL,
                         orders=self.replay.orders):
                self.replay.run()
                attention.qkv.weight.add_(0.01)
                with self.assertRaisesRegex(ValueError, "stale"):
                    self.replay.run()
        self.assertEqual(set(vars(attention)) - before, set())
        self.assertNotIn("forward_inference", vars(attention))

    def test_exception_restores_methods(self):
        attention = self.model.blocks[0].attn
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with install(torch, self.model, self.replay.plan, self.replay.masks, "NN-masked"):
                raise RuntimeError("injected")
        self.assertNotIn("forward_inference", vars(attention))

    def test_lookup_invalidation_after_dtype_or_grid_change(self):
        for change in ("dtype", "grid"):
            model = make_model(self.config)
            replay = Replay(model, self.config, [3, 1, 4, 8])
            with torch.inference_mode():
                with install(torch, model, replay.plan, replay.masks, TABLE_CELL, orders=replay.orders):
                    if change == "dtype":
                        model.double()
                    else:
                        model.pos_embed = torch.nn.Parameter(model.pos_embed[:, :-1].clone())
                    with self.assertRaisesRegex(ValueError, "stale"):
                        model.blocks[0].attn.enable_kv_cache(4, 17, "cpu", torch.float32)

    def test_gpu_parity_observer_on_cpu_model_path(self):
        import mind_the_cache.model.lpd as module
        from mind_the_cache.cache.harness import parity
        def generate():
            for logits in self.replay.run(collect=True):
                # Exercise the sampler interception after a frozen-token replay.
                module.sample(logits[:self.config.output_batch].reshape(-1, 1, self.config.vocab))
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            reference, gate = parity(torch, module, self.model, self.replay.plan, self.replay.masks,
                                      self.replay.orders, generate, "released", self.config.output_batch,
                                      logit_atol=2e-5, cache_atol=2e-5, rtol=2e-5)
            self.assertTrue(gate["passed"])
            for cell in CELLS:
                _, gate = parity(torch, module, self.model, self.replay.plan, self.replay.masks,
                                 self.replay.orders, generate, cell, self.config.output_batch, reference,
                                 logit_atol=2e-5, cache_atol=2e-5, rtol=2e-5)
                self.assertTrue(gate["passed"])

    def test_dense_guard_and_real_baseline_mask(self):
        from mind_the_cache.attention.registry import baseline_attn
        q = torch.zeros(1, 1, 2, 1)
        v = torch.tensor([[[[0.0], [2.0]]]])
        mask = torch.tensor([[True, False], [True, True]])
        with sdpa_kernel(SDPBackend.MATH):
            self.assertEqual(baseline_attn(q, q, v, mask)[0, 0, 0, 0], 0.0)
            self.assertEqual(baseline_attn(q, q, v)[0, 0, 0, 0], 1.0)
        self.model.blocks[0].attn.fused_attn = False
        with self.assertRaisesRegex(RuntimeError, "ignores the mask"):
            self.replay.dense()


class AccountingTests(unittest.TestCase):
    def test_official_counts_and_small_enumeration(self):
        self.assertTrue(all(row["passed"] for row in verify_enumeration()))
        for count, committed, visits, pairs in ((20, 237, 1510, 64969), (32, 245, 2690, 65455)):
            result = account(load_groups(256, count))
            summary = result["summary"]
            self.assertEqual((summary["context_entries"], summary["later_context_visits"], summary["allowed_pairs"]),
                             (committed, visits, pairs))
            self.assertEqual(result["totals"]["HN-masked"]["conversion_payload_bytes"],
                             committed * result["kv_pair_bytes_per_row"])

    def test_only_new_rows_converted_and_native_aliases(self):
        for cell in CELLS:
            cache = Cache(lambda shape: torch.full(shape, float("nan")), 1, 2, 11, 3, cell[0], cell[1])
            self.assertEqual(cache.read is cache.write, cell[0] == cell[1])
            for step in steps([3, 1, 4, 2]):
                past = cache.read[0][:, :, :step.past].clone()
                source = torch.randn(1, 2, step.added + step.queries, 3)
                cache.append(step, source, source)
                torch.testing.assert_close(cache.read[0][:, :, :step.past], past)
                torch.testing.assert_close(cache.read[0][:, :, step.past:step.end], source)


class ContrastTests(unittest.TestCase):
    def test_adapter_interaction_is_not_native_saving(self):
        self.assertEqual(contrasts(dict(HH=10, NH=13, HN=13, NN=10)),
                         dict(interaction_us=6, native_saving_us=0))

    def test_break_even_signs_and_extrapolation(self):
        base = dict(write_us=2, read_us=3)
        self.assertEqual(break_even(base, base)["status"], "tied")
        self.assertEqual(break_even(base, dict(write_us=4, read_us=3))["status"], "never_wins")
        self.assertEqual(break_even(base, dict(write_us=1, read_us=4))["threshold_reads"], 1)
        self.assertEqual(break_even(base, dict(write_us=4, read_us=2))["threshold_reads"], 2)
        self.assertTrue(break_even(base, dict(write_us=20, read_us=2))["extrapolated"])

    def test_nonlinearity_and_nonfinite_rejection(self):
        self.assertTrue(fit_line([0, 1, 2, 4, 8], [1, 2, 3, 20, 21])["nonlinear"])
        with self.assertRaises(ValueError):
            fit_line([0, 1], [1, float("nan")])


if __name__ == "__main__":
    unittest.main()
